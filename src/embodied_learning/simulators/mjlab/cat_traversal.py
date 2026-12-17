"""Native mjlab assembly for the source G1Cat task.

Robot model/contact geometry remain mjlab assets; source-name mappings are explicit.
"""

import hashlib
from dataclasses import asdict, replace

import numpy as np
import torch
from mjlab.actuator import BuiltinMotorActuatorCfg
from mjlab.entity import EntityCfg
from mjlab.envs import ManagerBasedRlEnv
from mjlab.envs.mdp.events import push_by_setting_velocity
from mjlab.managers.event_manager import EventTermCfg
from mjlab.managers.observation_manager import (
    ObservationGroupCfg,
    ObservationTermCfg,
)
from mjlab.managers.reward_manager import RewardTermCfg
from mjlab.managers.termination_manager import TerminationTermCfg
from mjlab.rl import RslRlVecEnvWrapper
from mjlab.sensor import ContactMatch, ContactSensorCfg
from mjlab.tasks.velocity.config.g1.env_cfgs import unitree_g1_flat_env_cfg
from mjlab.utils.lab_api.math import matrix_from_quat

from embodied_learning.robots.g1 import (
    CAT_ACTION_NAMES,
    CAT_DEFAULT_JOINTS,
    CAT_JOINT_NAMES,
    CAT_LEG_BODIES,
    CAT_OBS_NAMES,
    G1_ADDED_SITES,
    G1_BODY_SCHEMA,
)
from embodied_learning.simulators.mjlab.cat_control import CatActionCfg
from embodied_learning.simulators.mjlab.field_traversal import (
    _box_spec,
    _reset_field,
)
from embodied_learning.tasks.cat_reward import CatRewardInputs
from embodied_learning.tasks.cat_traversal import (
    UNITREE_G1_BRIDGE,
    UNITREE_PUSH_VELOCITY_RANGE,
    CatTaskState,
)


def native_model_identity(model) -> str:
    """Hash compiled numeric robot/scene assets, independent of data or device."""
    digest = hashlib.sha256()
    for name in sorted(dir(model)):
        value = getattr(model, name)
        if isinstance(value, np.ndarray):
            digest.update(name.encode())
            digest.update(str(value.dtype).encode())
            digest.update(str(value.shape).encode())
            digest.update(np.ascontiguousarray(value).tobytes())
        elif name == "names" and isinstance(value, bytes):
            digest.update(value)
    # MjOption is a separate object: solver/integrator/tolerances are not
    # included among MjModel's numeric arrays above.
    for name in sorted(dir(model.opt)):
        value = getattr(model.opt, name)
        if isinstance(value, np.ndarray):
            digest.update(name.encode())
            digest.update(str(value.dtype).encode())
            digest.update(np.ascontiguousarray(value).tobytes())
        elif isinstance(value, (int, float)):
            digest.update(f"opt.{name}={value!r}".encode())
    return digest.hexdigest()


def check_physics_buffers(overflow, nefc, *, njmax):
    """Reject GPU allocation overflow before corrupted transitions reach PPO."""
    if ((overflow != 0) | (nefc > njmax)).any():
        required = int(nefc.max().item())
        masks = torch.unique(overflow).cpu().tolist()
        raise RuntimeError(
            f"MuJoCo Warp physics buffer overflow: njmax={njmax}, "
            f"observed constraints={required}, overflow masks={masks}. "
            "Stop training and inspect dynamics, contact demand "
            "and buffer allocation; "
            "do not resume from a checkpoint trained on overflowing physics."
        )


def build_cat_cfg(
    *,
    num_envs: int,
    seed: int,
    random_pd: bool = True,
    random_rfi: bool = True,
    rfi_amplitude_multiplier: float = 1.0,
):
    cfg = unitree_g1_flat_env_cfg()
    cfg.scene.num_envs = num_envs
    cfg.sim.nconmax = 128
    cfg.sim.njmax = 300
    cfg.seed = seed
    cfg.sim.mujoco.timestep = 0.002
    cfg.decimation = 10
    cfg.episode_length_s = 20.0
    robot = cfg.scene.entities["robot"]
    cfg.scene.entities["robot"] = replace(
        robot,
        articulation=replace(
            robot.articulation,
            # Keep native passive dynamics when replacing position servos.
            # Explicit source PD supplies torques, but still needs rotor inertia.
            actuators=tuple(
                BuiltinMotorActuatorCfg(
                    target_names_expr=a.target_names_expr,
                    effort_limit=139.0,
                    armature=a.armature,
                    frictionloss=a.frictionloss,
                    viscous_damping=a.viscous_damping,
                )
                for a in robot.articulation.actuators
            ),
            soft_joint_pos_limit_factor=0.95,
        ),
        init_state=replace(
            robot.init_state,
            joint_pos=dict(zip(CAT_JOINT_NAMES, CAT_DEFAULT_JOINTS, strict=True)),
            joint_vel={".*": 0.0},
            pos=(0.0, 0.0, 0.8),
        ),
    )
    original = robot.spec_fn

    def spec_fn():
        spec = original()
        for name, (body, pos) in G1_ADDED_SITES.items():
            spec.body(body).add_site(name=name, pos=pos, size=(0.01, 0, 0))
        return spec

    cfg.scene.entities["robot"] = replace(
        cfg.scene.entities["robot"], spec_fn=spec_fn
    )
    cfg.actions = {
        "joint_pos": CatActionCfg(
            entity_name="robot",
            random_pd=random_pd,
            random_rfi=random_rfi,
            rfi_amplitude_multiplier=rfi_amplitude_multiplier,
        )
    }
    return cfg


def rpy(rotation):
    # Signed atan2 roll/pitch/yaw, equivalent to jaxlie SO3.as_rpy_radians.
    return torch.stack(
        (
            torch.atan2(rotation[:, 2, 1], rotation[:, 2, 2]),
            torch.atan2(
                -rotation[:, 2, 0],
                torch.sqrt(rotation[:, 2, 1].square() + rotation[:, 2, 2].square()),
            ),
            torch.atan2(rotation[:, 1, 0], rotation[:, 0, 0]),
        ),
        1,
    )


def _read_body_envelope(env, state):
    """Read full compiled geom poses and query the known-scene research cover."""
    from embodied_learning.simulators.mjlab.cat_geometry import BoxEnvelopeQuery

    envelope = env.cat_collision_envelope
    positions = env.sim.data.geom_xpos
    rotations = env.sim.data.geom_xmat.reshape(*positions.shape[:2], 3, 3)
    centers = envelope.world_centers(
        positions, rotations, env.scene.env_origins.to(positions)
    )
    query = getattr(env, "cat_collision_query", None)
    if query is None:
        # Supports standalone native-payload readers; real envs cache at startup.
        query = env.cat_collision_query = BoxEnvelopeQuery(
            state.manifest, envelope, dtype=positions.dtype
        )
    return query.sample(centers, state.scene_ids)


def read_cat_reward_inputs(env, state):
    robot = env.scene["robot"]
    data = robot.data
    c = env.cat_controller
    site = [robot.site_names.index(name) for name in G1_BODY_SCHEMA]
    positions = data.site_pose_w[:, site, :3] - env.scene.env_origins[:, None]
    site_rotation = matrix_from_quat(data.site_pose_w[:, site, 3:7])
    root_rotation = matrix_from_quat(data.root_link_quat_w)
    pelvis = site_rotation[:, 1]
    torso = site_rotation[:, 2]
    yaw = torch.atan2(pelvis[:, 1, 0], pelvis[:, 0, 0])
    cs = torch.cos(yaw)
    sn = torch.sin(yaw)
    nav = torch.zeros_like(pelvis)
    nav[:, 0, 0] = cs
    nav[:, 1, 0] = sn
    nav[:, 0, 1] = -sn
    nav[:, 1, 1] = cs
    nav[:, 2, 2] = 1
    native_body_vel = data.body_link_vel_w
    torso_id = robot.body_names.index("torso_link")
    torso_ang = (
        nav.transpose(-1, -2) @ native_body_vel[:, torso_id, 3:, None]
    ).squeeze(-1)
    root_vel = data.site_vel_w[:, site[1], :3]
    gyro = (pelvis.transpose(-1, -2) @ data.root_link_vel_w[:, 3:, None]).squeeze(-1)
    gravity = (
        pelvis.transpose(-1, -2)
        @ positions.new_tensor([0.0, 0.0, -1.0]).expand(len(positions), 3)[..., None]
    ).squeeze(-1)
    feet = torch.stack(
        [
            env.scene[n].data.found.flatten(1).any(1)
            for n in ("cat_left_ground", "cat_right_ground")
        ],
        1,
    ).to(positions)
    self_contact = torch.stack(
        [
            env.scene[n].data.found.flatten(1).any(1)
            for n in ("cat_feet_self", "cat_left_foot_shin", "cat_right_foot_shin")
        ],
        1,
    ).any(1)
    physical = torch.zeros(len(positions), device=env.device, dtype=torch.bool)
    for n in env.cat_obstacle_contacts:
        physical |= env.scene[n].data.found.flatten(1).any(1)
    capture = getattr(env, "cat_substep_contacts", None)
    if capture is not None:
        physical |= capture.obstacle
        self_contact |= capture.prohibited & ~capture.obstacle
    legs = [robot.body_names.index(n) for n in CAT_LEG_BODIES]
    global_root = robot.indexing.root_body_id
    com = env.sim.data.subtree_com[:, global_root] - env.scene.env_origins
    q = data.joint_pos[:, c.indices]
    v = data.joint_vel[:, c.indices]
    zeros = torch.zeros_like(positions)
    x = CatRewardInputs(
        pelvis_rpy=rpy(nav.transpose(-1, -2) @ pelvis),
        torso_rpy=rpy(nav.transpose(-1, -2) @ torso),
        head_pos=positions[:, 0],
        cmd_vel=zeros[:, 0],
        root_vel=root_vel,
        torso_ang_vel=torso_ang,
        leg_rotation=matrix_from_quat(data.body_link_pose_w[:, legs, 3:]),
        foot_pos=positions[:, 3:5],
        foot_vel=data.site_vel_w[:, site[3:5], :3],
        hands_pos=positions[:, 5:7],
        pelvis_subtree_com=com,
        feet_contact=feet,
        gait_mask=state.gait.gait_mask,
        move_flag=state.gait.last_command[:, 0],
        foot_height=state.foot_height,
        joint_pos=q,
        joint_vel=v,
        previous_vel=state.previous_vel,
        torques=data.qfrc_actuator[:, c.indices],
        actions=c.actions,
        last_actions=c.last_actions,
        last_last_actions=c.last_last_actions,
        gf=zeros,
        bf=zeros,
        sdf=zeros[:, :, 0],
        navigation_rotation=nav,
        body_velocities=zeros,
    )
    payload = dict(
        reward_inputs=x,
        body_positions=positions,
        root_position=data.root_link_pos_w - env.scene.env_origins,
        root_rotation=root_rotation,
        gyro=gyro,
        gravity=gravity,
        up_z=pelvis[:, 2, 2],
        self_contact=self_contact,
        physical_collision=physical,
        root_local_vel=(pelvis.transpose(-1, -2) @ root_vel[..., None]).squeeze(-1),
        invalid=(
            ~torch.isfinite(q).all(-1)
            | ~torch.isfinite(v).all(-1)
            | ~torch.isfinite(data.root_link_vel_w).all(-1)
        ),
    )
    if env.cat_collision_envelope is not None:
        payload["body_envelope"] = _read_body_envelope(env, state)
    if state.traversal_safety is not None:
        envelope = env.cat_foot_envelope
        pos = env.sim.data.geom_xpos
        centers = envelope.world_centers(
            pos,
            env.sim.data.geom_xmat.reshape(*pos.shape[:2], 3, 3),
            env.scene.env_origins.to(pos),
        )
        mask = (envelope.groups == 3) | (envelope.groups == 4)
        payload["foot_cover"] = (
            centers[:, mask],
            envelope.radii[mask],
            envelope.groups[mask] - 3,
        )
    if getattr(env, "cat_dynamic", None) is not None:
        payload["dynamic"], payload["joint_geometry"] = env.cat_dynamic.payload(
            payload["root_position"],
            nav,
        )
    return payload


def _refresh(env):
    state = env.cat_state
    if state._key != (env.common_step_counter, state.generation):
        env.sim.forward()
        check_physics_buffers(
            env.sim.data.overflow,
            env.sim.data.nefc,
            njmax=env.sim.wp_data.njmax,
        )
        if env.cat_sensor_config is not None:
            from embodied_learning.simulators.mjlab.cat_online import (
                refresh_online_fields,
            )

            refresh_online_fields(env)
        else:
            env.sim.sense()
        state.refresh(
            read_cat_reward_inputs(env, state),
            env.cat_controller,
            env.episode_length_buf,
            env.common_step_counter,
        )


def _source_obs(env, group):
    _refresh(env)
    return env.cat_state.observations()[group]


def _source_reward(env):
    _refresh(env)
    # Native RewardManager multiplies this rate by dt, yielding the source total.
    return env.cat_state.reward() / env.step_dt


def _source_done(env, name):
    _refresh(env)
    return env.cat_state.outcomes()[name]


def _apply_author_initialization(env, env_ids):
    """Write source reset samples only to selected native worlds."""
    from embodied_learning.tasks.cat_initialization import (
        sample_author_initial_state,
    )

    robot = env.scene["robot"]
    controller = env.cat_controller
    roots = robot.data.default_root_state[env_ids].clone()
    # Derived xpos/xquat are stale until forward() during a reset. Read the
    # authoritative qpos just written by _reset_field, including scene offsets.
    roots[:, :7] = env.sim.data.qpos[env_ids][:, robot.indexing.free_joint_q_adr]
    roots[:, 2] = env.scene.env_origins[env_ids, 2] + 0.8
    roots, source_joints, _ = sample_author_initial_state(
        roots, controller.default, controller.lower, controller.upper
    )
    native_joints = torch.empty_like(source_joints)
    native_joints[:, controller.indices] = source_joints
    robot.write_root_state_to_sim(roots, env_ids=env_ids)
    robot.write_joint_state_to_sim(
        native_joints, torch.zeros_like(native_joints), env_ids=env_ids
    )


def _source_reset(env, env_ids):
    if env_ids is None:
        env_ids = torch.arange(env.num_envs, device=env.device)
    _reset_field(env, env_ids)
    state = env.cat_state
    if (
        getattr(state, "training_initialization", "fixed_v1") == "author_random_v1"
        and state.execution_profile == "source_train"
    ):
        _apply_author_initialization(env, env_ids)
    phase_pushes = getattr(env, "cat_phase_pushes", None)
    if phase_pushes is not None and phase_pushes.near_goal_starts:
        slots = phase_pushes.near_goal_reset_slots(env_ids)
        if len(slots):
            robot = env.scene["robot"]
            roots = robot.data.default_root_state[slots].clone()
            roots[:, :3] = state.goals[slots] + env.scene.env_origins[slots]
            roots[:, 3:7] = roots.new_tensor([1.0, 0.0, 0.0, 0.0])
            roots[:, 7:] = 0
            robot.write_root_state_to_sim(roots, env_ids=slots)
    obstacle_pushes = getattr(env, "cat_obstacle_pushes", None)
    if obstacle_pushes is not None:
        obstacle_pushes.reset(env_ids)
    state.reset(env_ids)
    if getattr(env, "cat_dynamic", None) is not None:
        env.cat_dynamic.reset(env_ids)
    if env.cat_sensor_config is not None:
        env.cat_state.bank.reset(env_ids, env.cat_state.scene_ids)
        if env.cat_sensor_schedule is not None:
            env.cat_sensor_schedule.reset(env_ids)


def make_cat_env(
    manifest,
    bank,
    *,
    scene_ids,
    num_envs,
    device,
    seed,
    options,
    online_sensor=None,
    aux_sensor=None,
    foot_contact_force=None,
    risk_guidance=None,
    task_profile="cat_source_v1",
    recovery_options=None,
    execution_profile="source_train",
    rfi_amplitude_multiplier=1.0,
    phase_pushes=None,
    obstacle_phase_push=None,
    training_rfi_multiplier=None,
    training_disturbance_profile=None,
    joint_config=None,
    training_speed=False,
):
    if training_speed and (
        task_profile != "cat_source_v1"
        or execution_profile != "source_train"
        or joint_config is not None
        or online_sensor is not None
    ):
        raise ValueError(
            "Training speed variation requires the offline CAT source task."
        )
    unitree_bridge = training_disturbance_profile == UNITREE_G1_BRIDGE
    if training_disturbance_profile is not None and (
        not unitree_bridge
        or execution_profile != "source_train"
        or phase_pushes is not None
        or training_rfi_multiplier is not None
        or rfi_amplitude_multiplier != 1.0
        or not all(options.get(key) for key in ("random_pd", "random_rfi", "push"))
        or options.get("noise_level") != 1.0
    ):
        raise ValueError(
            "Unitree bridge requires its own training disturbance profile."
        )
    if obstacle_phase_push is not None:
        from embodied_learning.tasks.cat_phase_push_curriculum import (
            TraversalPhasePush,
        )
        from embodied_learning.tasks.cat_traversal_safety import TRAVERSAL_VERSION

        if (
            obstacle_phase_push != TraversalPhasePush.version
            or not unitree_bridge
            or options.get("traversal_robustness") != TRAVERSAL_VERSION
        ):
            raise ValueError("Obstacle phase pushes require v2 Unitree training.")
    if training_rfi_multiplier is not None and (
        execution_profile != "source_train" or rfi_amplitude_multiplier != 1.0
    ):
        raise ValueError(
            "Training RFI schedule requires the original source profile."
        )
    if (
        task_profile == "cat_recovery_v1"  # """ 任务配置类型 """
        and online_sensor is not None
    ):  # """ 在线传感器 """
        raise ValueError(
            "Online sensors do not support the known-scene recovery task."
        )
    if online_sensor is not None and aux_sensor is not None:
        raise ValueError("online_sensor and aux_sensor are mutually exclusive.")
    if online_sensor is not None:
        from embodied_learning.tasks.cat_online import CatOnlineFields

        if not isinstance(bank, CatOnlineFields):
            raise ValueError("Online sensors require measured CatOnlineFields.")
    elif bank.cache_identity is None:
        raise ValueError("Source task requires a verified field-cache identity.")
    names = tuple(s.id for s in manifest.scenes)
    if not scene_ids or any(n not in names for n in scene_ids):
        raise ValueError("Unknown source scene.")
    # 保存了环境运行所需要的任务信息，
    # 也就是把前面的整合到一个class中。
    state_class, state_extra = CatTaskState, {}
    if joint_config is not None:
        from embodied_learning.tasks.cat_dynamic_state import JointTaskState

        if task_profile != "cat_source_v1" or online_sensor is not None:
            raise ValueError(
                "Joint expert requires the offline CAT source controller."
            )
        state_class, state_extra = JointTaskState, dict(joint_config=joint_config)
    state = state_class(
        manifest,
        bank,
        tuple(names.index(n) for n in scene_ids),
        num_envs,
        device,
        options,
        task_profile=task_profile,
        recovery_options=recovery_options,
        execution_profile=execution_profile,
        risk_guidance=risk_guidance,
        unitree_bridge=unitree_bridge,
        **state_extra,
    )
    if training_speed:
        from embodied_learning.tasks.cat_training_speed import CatTrainingSpeed

        state.training_speed = CatTrainingSpeed(
            num_envs, device, seed=seed, dt=state.gait.dt
        )
    cfg = build_cat_cfg(  # 生成环境配置对象，并存入cfg中
        num_envs=num_envs,
        seed=seed,
        random_pd=state.options["random_pd"],
        random_rfi=state.options["random_rfi"] and not unitree_bridge,
        rfi_amplitude_multiplier=(
            rfi_amplitude_multiplier
            if training_rfi_multiplier is None
            else training_rfi_multiplier
        ),
    )
    cfg.commands = {}
    cfg.curriculum = {}
    cfg.metrics = {}
    cfg.events = {"cat_reset": EventTermCfg(func=_source_reset, mode="reset")}
    cfg.observations = {
        g: ObservationGroupCfg(
            terms={
                "source": ObservationTermCfg(func=_source_obs, params={"group": g})
            },
            enable_corruption=False,
        )
        for g in ("actor", "critic")
    }
    cfg.rewards = {"source": RewardTermCfg(func=_source_reward, weight=1.0)}
    cfg.terminations = {
        n: TerminationTermCfg(
            func=_source_done,
            params={"name": n},
            time_out=n == "timeout" and joint_config is None,
        )
        for n in ("fall", "collision", "invalid", "timeout")
    }
    if joint_config is not None:
        for name in ("outside_corridor", "complete"):
            cfg.terminations[name] = TerminationTermCfg(
                func=_source_done, params={"name": name}
            )
    sensors = []

    def contact(name, primary, secondary):
        sensors.append(
            ContactSensorCfg(
                name=name,
                primary=primary,
                secondary=secondary,
                fields=("found",),
                reduce="netforce",
                num_slots=1,
            )
        )

    for side in ("left", "right"):
        contact(
            f"cat_{side}_ground",
            ContactMatch(
                mode="geom", pattern=f"{side}_foot.*_collision", entity="robot"
            ),
            ContactMatch(mode="body", pattern="terrain"),
        )
    contact(
        "cat_feet_self",
        ContactMatch(mode="geom", pattern="left_foot.*_collision", entity="robot"),
        ContactMatch(mode="geom", pattern="right_foot.*_collision", entity="robot"),
    )
    for side, other in [("left", "right"), ("right", "left")]:
        contact(
            f"cat_{side}_foot_shin",
            ContactMatch(
                mode="geom", pattern=f"{side}_foot.*_collision", entity="robot"
            ),
            ContactMatch(
                mode="geom", pattern=f"{other}_shin_collision", entity="robot"
            ),
        )
    obstacle_contacts = []
    for i, scene in enumerate(manifest.scenes):
        for j, box in enumerate(scene.boxes):
            entity = f"obstacle_{i}_{j}"
            cfg.scene.entities[entity] = EntityCfg(
                spec_fn=lambda half=box.half_size: _box_spec(half),
                init_state=EntityCfg.InitialStateCfg(pos=(0.0, 0.0, -100.0)),
            )
            name = f"cat_obstacle_{i}_{j}"
            obstacle_contacts.append(name)
            contact(
                name,
                ContactMatch(mode="subtree", pattern="pelvis", entity="robot"),
                ContactMatch(mode="body", pattern="box", entity=entity),
            )
    if joint_config is not None:
        from embodied_learning.simulators.mjlab.cat_dynamic import RADII, sphere_spec

        for i, radius in enumerate(RADII):
            entity = f"obstacle_dynamic_{i}"
            cfg.scene.entities[entity] = EntityCfg(
                spec_fn=lambda radius=radius: sphere_spec(radius),
                init_state=EntityCfg.InitialStateCfg(pos=(0.0, 0.0, -100.0)),
            )
            name = f"cat_dynamic_{i}"
            obstacle_contacts.append(name)
            contact(
                name,
                ContactMatch(mode="subtree", pattern="pelvis", entity="robot"),
                ContactMatch(mode="body", pattern="ball", entity=entity),
            )
    cfg.scene.sensors = tuple(sensors)
    force_baseline = None
    if foot_contact_force is not None:
        from mjlab.scene import Scene

        from embodied_learning.tasks.cat_contact_force import validate_schema

        validate_schema(foot_contact_force)
        if online_sensor is not None or task_profile != "cat_source_v1":
            raise ValueError("Force pilot requires offline source task.")
        force_baseline = Scene(cfg.scene, device="cpu").compile()
        cfg.sim.mujoco.apply(force_baseline)
        cfg.scene.sensors = tuple(
            replace(sensor, fields=("found", "force"))
            if sensor.name in ("cat_left_ground", "cat_right_ground")
            else sensor
            for sensor in cfg.scene.sensors
        )
    baseline_identity = None
    attached_sensor = online_sensor if online_sensor is not None else aux_sensor
    if attached_sensor is not None:
        from mjlab.scene import Scene

        from embodied_learning.simulators.mjlab.cat_sensors import (
            attach_online_sensor,
        )

        # Sensor attachments change compiled model arrays. Validate checkpoints
        # against an independently compiled sensorless model, not a wildcard hash.
        baseline = Scene(cfg.scene, device="cpu").compile()
        cfg.sim.mujoco.apply(baseline)
        baseline_identity = native_model_identity(baseline)
        attach_online_sensor(cfg, attached_sensor)

    class CatNativeEnv(ManagerBasedRlEnv):
        def __init__(self):
            self.cat_state = self.field_state = state
            self.cat_obstacle_contacts = obstacle_contacts
            self.cat_sensor_config = online_sensor
            self.cat_aux_sensor_config = aux_sensor
            self.cat_sensor_reader = None
            self.cat_sensor_schedule = None
            self.cat_phase_pushes = phase_pushes
            self.cat_obstacle_pushes = (
                TraversalPhasePush(num_envs, device) if obstacle_phase_push else None
            )
            self.cat_baseline_identity = baseline_identity
            self.cat_force_baseline_identity = (
                native_model_identity(force_baseline)
                if force_baseline is not None
                else None
            )
            self.cat_substep_contacts = None
            self.cat_foot_envelope = None
            self.cat_collision_envelope = None
            self.cat_collision_query = None
            self.cat_dynamic = None
            super().__init__(cfg=cfg, device=device)
            if state.traversal_safety is not None:
                from embodied_learning.tasks.cat_substep_contacts import (
                    SubstepContacts,
                )

                self.cat_substep_contacts = SubstepContacts(self)

        def load_managers(self):
            # Describe the frozen evaluation interface. The training-only
            # amplitude is already present in the action manager's config.
            self.cat_rfi_amplitude_multiplier = rfi_amplitude_multiplier
            if joint_config is not None:
                from embodied_learning.simulators.mjlab.cat_dynamic import (
                    DynamicSphereRuntime,
                )

                self.cat_dynamic = DynamicSphereRuntime(self, joint_config)
            if state.traversal_safety is not None:
                from embodied_learning.simulators.mjlab.cat_geometry import (
                    CollisionEnvelope,
                )

                self.cat_foot_envelope = CollisionEnvelope.from_model(
                    self.sim.mj_model, device
                )
            if task_profile == "cat_recovery_v1":
                from embodied_learning.simulators.mjlab.cat_geometry import (
                    BoxEnvelopeQuery,
                    CollisionEnvelope,
                )

                self.cat_collision_envelope = CollisionEnvelope.from_model(
                    self.sim.mj_model, device
                )
                self.cat_collision_query = BoxEnvelopeQuery(
                    state.manifest,
                    self.cat_collision_envelope,
                    dtype=self.sim.data.geom_xpos.dtype,
                )
            if online_sensor is not None:
                from embodied_learning.simulators.mjlab.cat_online import (
                    install_sensor_schedule,
                )

                install_sensor_schedule(self)
            super().load_managers()

        def close(self):
            if self.cat_dynamic is not None:
                self.cat_dynamic.close()
            if self.cat_substep_contacts is not None:
                self.cat_substep_contacts.close()
            if self.cat_sensor_schedule is not None:
                self.cat_sensor_schedule.close()
            super().close()

        def step(self, actions):
            state.advance_before_physics(actions)
            if self.cat_dynamic is not None:
                self.cat_dynamic.begin()
            if unitree_bridge:
                tick = self.episode_length_buf + 1
                if self.cat_obstacle_pushes is None:
                    ids = torch.nonzero(tick == state.push_interval, as_tuple=True)[
                        0
                    ]
                else:
                    robot = self.scene["robot"]
                    site = [
                        robot.site_names.index(name) for name in G1_BODY_SCHEMA[3:5]
                    ]
                    feet_x = (
                        robot.data.site_pose_w[:, site, 0]
                        - self.scene.env_origins[:, None, 0]
                    )
                    contact = torch.stack(
                        [
                            self.scene[name].data.found.flatten(1).any(1)
                            for name in ("cat_left_ground", "cat_right_ground")
                        ],
                        1,
                    )
                    geometry = state.traversal_safety
                    ids = self.cat_obstacle_pushes.select(
                        tick,
                        state.push_interval,
                        feet_x,
                        contact,
                        geometry.push_front[state.scene_ids],
                        geometry.push_back[state.scene_ids],
                    )
                if len(ids):
                    if self.cat_dynamic is not None:
                        # Dynamic pushes are introduced only in S4. Static
                        # rehearsal retains the original disturbance process.
                        moving = self.cat_dynamic.episode_dynamic[ids]
                        keep = ~moving
                        if joint_config["stage"] == 4:
                            keep |= moving & (
                                torch.rand(len(ids), device=device) < 0.2
                            )
                        state.push_interval[ids] = tick[
                            ids
                        ] + state.sample_push_interval(len(ids))
                        ids = ids[keep]
                    push_by_setting_velocity(self, ids, UNITREE_PUSH_VELOCITY_RANGE)
                    # In this profile the buffer holds each slot's next deadline.
                    state.push_interval[ids] = tick[
                        ids
                    ] + state.sample_push_interval(len(ids))
            elif state.options["push"]:
                push = ((self.episode_length_buf + 1) % state.push_interval) == 0
                if push.any():
                    ids = torch.nonzero(push, as_tuple=True)[0]
                    root = torch.cat(
                        (
                            self.scene["robot"].data.root_link_pose_w[ids],
                            self.scene["robot"].data.root_link_vel_w[ids],
                        ),
                        1,
                    ).clone()
                    angle = 2 * torch.pi * torch.rand(len(ids), device=device)
                    magnitude = 0.1 + 0.9 * torch.rand(len(ids), device=device)
                    root[:, 7:9] += (
                        torch.stack((torch.cos(angle), torch.sin(angle)), 1)
                        * magnitude[:, None]
                    )
                    self.scene["robot"].write_root_state_to_sim(root, env_ids=ids)
                if self.cat_phase_pushes is not None:
                    robot = self.scene["robot"]
                    ids = self.cat_phase_pushes.select(
                        self.episode_length_buf + 1,
                        state.push_interval,
                        state.goal_distance,
                        state.gait.last_command[:, 1:3].norm(dim=-1),
                        robot.data.root_link_vel_w[:, :2].norm(dim=-1),
                    )
                    if len(ids):
                        root = torch.cat(
                            (
                                robot.data.root_link_pose_w[ids],
                                robot.data.root_link_vel_w[ids],
                            ),
                            dim=1,
                        ).clone()
                        root[:, 7:9] += self.cat_phase_pushes.impulse(
                            ids, self.common_step_counter
                        )
                        robot.write_root_state_to_sim(root, env_ids=ids)
            if self.cat_substep_contacts is None:
                return super().step(actions)
            self.cat_substep_contacts.begin()
            try:
                return super().step(actions)
            finally:
                self.cat_substep_contacts.active = False
                if self.cat_dynamic is not None:
                    self.cat_dynamic.active = False

    native = CatNativeEnv()
    if force_baseline is not None:
        from embodied_learning.tasks.cat_contact_force import (
            verify_measurement_model,
        )

        try:
            verify_measurement_model(native.sim.mj_model, force_baseline)
        except Exception:
            native.close()
            raise
    env = CatEnv(native)
    if joint_config is not None:
        from embodied_learning.tasks.cat_dynamic import JOINT_VERSION

        env.schema.update(
            task_profile=JOINT_VERSION,
            observation="cat_joint_actor191_critic279_v1",
            joint=dict(joint_config),
            dynamic_envelope=native.cat_dynamic.envelope.schema(),
        )
    if force_baseline is not None:
        env.schema["robot_model_identity"] = native.cat_force_baseline_identity
    if aux_sensor is not None:
        env.schema["robot_model_identity"] = native.cat_baseline_identity
    return env


class CatEnv(RslRlVecEnvWrapper):
    def __init__(self, native):
        super().__init__(native, clip_actions=None)
        self.inference_only = native.cat_sensor_config is not None
        self.inference_only |= (
            native.cat_state.execution_profile == "author_playback"
        )
        self.cat_state = self.field_state = native.cat_state
        self.scene_ids = self.cat_state.scene_ids
        state = self.cat_state
        self.schema = dict(
            task_profile="cat_source_v1",
            field_cache_identity=state.bank.cache_identity,
            robot_model_identity=native_model_identity(native.sim.mj_model),
            source_commit="866ba392f1c1e84b92ad75fa66550f26e8af8e48",
            scene_hash=state.manifest.identity,
            scene_names=[s.id for s in state.manifest.scenes],
            body_sites=list(G1_BODY_SCHEMA),
            joint_names=list(CAT_JOINT_NAMES),
            action_names=list(CAT_ACTION_NAMES),
            obs_joint_names=list(CAT_OBS_NAMES),
            action_scale=0.5,
            action_transform="latent_tanh_v1",
            reward_action_history="previous_two_controls_v1",
            task=state.options,
            source_profile=state.bank.source_profile,
            physics={"timestep": 0.002, "decimation": 10},
            observation="cat_source_actor162_critic250_v1",
            normalization=False,
        )
        if state.risk_guidance is not None:
            self.schema["risk_guidance"] = dict(state.risk_guidance)
        multiplier = getattr(native, "cat_rfi_amplitude_multiplier", 1.0)
        if multiplier != 1.0:
            self.schema["rfi_amplitude_multiplier"] = multiplier
        if state.execution_profile != "source_train":
            self.schema["execution_profile"] = state.execution_profile
        if state.task_profile == "cat_recovery_v1":
            self.schema.update(
                task_profile="cat_recovery_v1",
                observation="cat_recovery_actor171_critic256_v1",
                recovery=dict(
                    config=asdict(state.recovery.config),
                    envelope=native.cat_collision_envelope.schema(),
                ),
            )
        if native.cat_sensor_config is not None:
            self.schema["online_perception"] = dict(
                source=native.cat_sensor_config.source,
                version="cat_online_v1",
                sensorless_model_identity=native.cat_baseline_identity,
                execution=state.bank.execution,
                field_backend=state.bank.online.field_backend,
                mapping_backend=state.bank.online.mapper.backend,
            )

    def close(self):
        try:
            super().close()
        finally:
            if self.unwrapped.cat_sensor_config is not None:
                self.cat_state.bank.close()

    @property
    def training_step(self):
        return self.unwrapped.common_step_counter

    @training_step.setter
    def training_step(self, value):
        self.unwrapped.common_step_counter = value
        # This is learner bookkeeping, not an additional control step.
        self.cat_state._last_common = value
        if self.cat_state._key is not None:
            self.cat_state._key = (value, self.cat_state.generation)

    def reset_slots(self, slots):
        self.unwrapped.reset(env_ids=slots)

    def step(self, actions):
        # PPO stores the latent Gaussian sample; source control/rewards receive
        # bounded tanh actions, as in Brax. Play and DAgger use the same boundary.
        if not torch.isfinite(actions).all():
            raise ValueError("Policy latent actions must be finite.")
        result = super().step(torch.tanh(actions))
        state = self.cat_state
        result[3]["field_outcomes"] = state.saved_outcomes
        capture = getattr(getattr(self, "env", None), "cat_substep_contacts", None)
        if capture is not None:
            result[3]["contact_sensor_names"] = capture.names
            result[3]["contact_sensor_hits"] = capture.hits.clone()
            if capture.record_details:
                result[3]["contact_geom_pairs"] = {
                    k: sorted(v) for k, v in capture.pairs.items()
                }
        result[3]["cat_metrics"] = state.last_metrics
        result[3]["cat_metric_definitions"] = state.metric_definitions
        log = result[3].setdefault("log", {})
        for name, v in state.saved_terms.items():
            log["CatReward/" + name] = v.mean()
            log["CatWeighted/" + name] = (v * state.scales[name]).mean()
        for name, v in state.saved_reward_diagnostics.items():
            log["CatRewardDiagnostic/" + name] = v.float().mean()
        for name, v in state.last_metrics.items():
            finite = torch.isfinite(v)
            safe = torch.where(finite, v.float(), 0.0)
            log["Cat/" + name] = safe.sum() / finite.sum().clamp_min(1)
        log["Cat/clipped_reward"] = result[1].mean()
        return result
