"""Native mjlab 29-DoF AMP + GPU 3D potential-field environment for Unitree G1."""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Any

import torch
from mjlab.actuator import BuiltinMotorActuatorCfg
from mjlab.entity import EntityCfg
from mjlab.envs import ManagerBasedRlEnv
from mjlab.managers.event_manager import EventTermCfg
from mjlab.managers.observation_manager import (
    ObservationGroupCfg,
    ObservationTermCfg,
)
from mjlab.managers.reward_manager import RewardTermCfg
from mjlab.managers.termination_manager import TerminationTermCfg
from mjlab.sensor import ContactMatch, ContactSensorCfg
from mjlab.tasks.velocity.config.g1.env_cfgs import unitree_g1_flat_env_cfg
from torch import Tensor

from embodied_learning.data.amp_features import (
    AMP_KEY_BODY_NAMES,
    extract_amp_observation,
    quat_rotate_inverse_wxyz,
    quat_rotate_wxyz,
)
from embodied_learning.data.amp_motion_bank import AmpMotionBank
from embodied_learning.data.field_scenes import SceneManifest
from embodied_learning.robots.g1 import (
    CAT_JOINT_NAMES,
    G1_ADDED_SITES,
    G1_BODY_SCHEMA,
)
from embodied_learning.simulators.mjlab.amp_control import (
    AMP_DEFAULT_JOINTS,
    WholeBodyAmpActionCfg,
)
from embodied_learning.simulators.mjlab.field_traversal import _box_spec
from embodied_learning.tasks.cat_amp_reward import (
    AMP_FIELD_TASK_SCALES,
    AmpFieldRewardInputs,
    aggregate_amp_field_task_reward,
    compute_amp_field_task_terms,
)
from embodied_learning.tasks.field_assets import FieldBank

AMP_ENV_OBS_DIM = 175
AMP_ENV_ACTION_DIM = 29


@dataclass(frozen=True)
class CatAmpEnvOptions:
    """Explicit physics, randomization, and task settings (always logged)."""

    num_envs: int = 256
    seed: int = 42
    episode_length_s: float = 16.0
    target_speed_m_s: float = 0.65
    goal_radius_m: float = 0.25
    fall_pelvis_z_m: float = 0.38
    fall_gravity_z_max: float = -0.35
    random_pd: bool = False
    random_rfi: bool = False
    rfi_amplitude_multiplier: float = 0.0
    noise_level: float = 0.0
    terminate_on_collision: bool = False
    rsi_prob: float = 0.0


class _AmpFieldState:
    """Per-slot scene/goal routing and geometry state."""

    def __init__(
        self,
        manifest: SceneManifest,
        bank: FieldBank,
        allowed: tuple[int, ...],
        num_envs: int,
        device: torch.device,
        motion_bank: AmpMotionBank | None = None,
        rsi_prob: float = 0.0,
    ) -> None:
        self.manifest = manifest
        self.bank = bank
        self.allowed = allowed
        self.motion_bank = motion_bank
        self.rsi_prob = rsi_prob
        self.scene_ids = torch.zeros(num_envs, dtype=torch.int64, device=device)
        self.goal_ids = torch.zeros(num_envs, dtype=torch.int64, device=device)
        self.goals = torch.zeros((num_envs, 3), dtype=torch.float32, device=device)
        self.generation = 0


def _reset_amp_scene(env: Any, env_ids: Tensor | None) -> None:
    state: _AmpFieldState = env.amp_field_state
    if env_ids is None:
        env_ids = torch.arange(env.num_envs, device=env.device)
    count = len(env_ids)
    allowed = torch.tensor(state.allowed, device=env.device, dtype=torch.int64)
    selected = allowed[torch.randint(len(allowed), (count,), device=env.device)]
    state.scene_ids[env_ids] = selected

    robot = env.scene["robot"]
    roots = robot.data.default_root_state[env_ids].clone()
    roots[:, 3:7] = roots.new_tensor([1.0, 0.0, 0.0, 0.0])
    roots[:, 7:] = 0.0
    for scene_id, scene in enumerate(state.manifest.scenes):
        mask = selected == scene_id
        slots = env_ids[mask]
        if slots.numel() == 0:
            continue
        start_ids = torch.randint(
            len(scene.starts), (len(slots),), device=env.device
        )
        goal_ids = torch.randint(len(scene.goals), (len(slots),), device=env.device)
        starts = roots.new_tensor(scene.starts)[start_ids]
        roots[mask, :3] = starts + env.scene.env_origins[slots]
        state.goal_ids[slots] = goal_ids
        state.goals[slots] = roots.new_tensor(scene.goals)[goal_ids]

    robot.write_root_state_to_sim(roots, env_ids=env_ids)
    q_init = robot.data.default_joint_pos[env_ids].clone()
    dq_init = robot.data.default_joint_vel[env_ids].clone()
    if state.motion_bank is not None and state.rsi_prob > 0.0 and count > 0:
        rsi_mask = torch.rand(count, device=env.device) < state.rsi_prob
        n_rsi = int(rsi_mask.sum().item())
        if n_rsi > 0:
            ref = state.motion_bank.sample_reference_states(
                n_rsi,
                category_weights={
                    "locomotion": 0.45,
                    "low_obstacle": 0.35,
                    "overhead": 0.20,
                },
            )
            ctrl = getattr(env, "amp_controller", None)
            if ctrl is not None:
                q_rsi_native = q_init[rsi_mask].clone()
                dq_rsi_native = dq_init[rsi_mask].clone()
                q_rsi_native[:, ctrl.indices] = ref["joint_pos"].clamp(
                    ctrl.lower, ctrl.upper
                )
                dq_rsi_native[:, ctrl.indices] = ref["joint_vel"].clamp(-8.0, 8.0)
                q_init[rsi_mask] = q_rsi_native
                dq_init[rsi_mask] = dq_rsi_native
                roots_rsi = roots[rsi_mask].clone()
                roots_rsi[:, 2] = ref["root_pos_w"][:, 2].clamp(0.55, 0.90)
                roots[rsi_mask] = roots_rsi
                robot.write_root_state_to_sim(roots, env_ids=env_ids)
    robot.write_joint_state_to_sim(q_init, dq_init, env_ids=env_ids)
    for scene_id, scene in enumerate(state.manifest.scenes):
        for box_id, box in enumerate(scene.boxes):
            pose = torch.zeros(count, 7, device=env.device)
            pose[:, 3] = 1.0
            pose[:, :3] = pose.new_tensor(box.center)
            pose[selected != scene_id, 2] = -100.0
            pose[:, :3] += env.scene.env_origins[env_ids]
            env.scene[f"obstacle_{scene_id}_{box_id}"].write_mocap_pose_to_sim(
                pose, env_ids=env_ids
            )
    state.generation += 1


def _zero_obs(env: Any) -> Tensor:
    return torch.zeros((env.num_envs, 1), device=env.device)


def _zero_rew(env: Any) -> Tensor:
    return torch.zeros(env.num_envs, device=env.device)


def _false_term(env: Any) -> Tensor:
    return torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)


class CatAmpEnv:
    """29-DoF AMP + GPU 3D potential-field vectorized environment on mjlab."""

    def __init__(
        self,
        manifest: SceneManifest,
        bank: FieldBank,
        *,
        allowed_scenes: tuple[int, ...] | None = None,
        options: CatAmpEnvOptions | None = None,
        motion_bank: AmpMotionBank | None = None,
        device: str = "cuda:0",
    ) -> None:
        self.options = options or CatAmpEnvOptions()
        self.device = torch.device(device)
        self.num_envs = self.options.num_envs
        self.obs_dim = AMP_ENV_OBS_DIM
        self.action_dim = AMP_ENV_ACTION_DIM
        allowed = (
            allowed_scenes
            if allowed_scenes is not None
            else tuple(range(len(manifest.scenes)))
        )

        cfg = unitree_g1_flat_env_cfg()
        cfg.scene.num_envs = self.num_envs
        cfg.sim.nconmax = 256
        cfg.sim.njmax = 768
        cfg.seed = self.options.seed
        cfg.sim.mujoco.timestep = 0.002
        cfg.decimation = 10
        cfg.episode_length_s = self.options.episode_length_s

        robot = cfg.scene.entities["robot"]
        original_spec_fn = robot.spec_fn

        def spec_fn():
            spec = original_spec_fn()
            for name, (body, pos) in G1_ADDED_SITES.items():
                spec.body(body).add_site(name=name, pos=pos, size=(0.01, 0, 0))
            return spec

        cfg.scene.entities["robot"] = replace(
            robot,
            spec_fn=spec_fn,
            articulation=replace(
                robot.articulation,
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
                joint_pos=dict(
                    zip(CAT_JOINT_NAMES, AMP_DEFAULT_JOINTS, strict=True)
                ),
                joint_vel={".*": 0.0},
                pos=(0.0, 0.0, 0.8),
            ),
        )

        obstacle_entities: list[tuple[str, bool]] = []
        for scene_id, scene in enumerate(manifest.scenes):
            is_step_scene = "step" in scene.id.lower() or "stair" in scene.id.lower()
            for box_id, box in enumerate(scene.boxes):
                ent_name = f"obstacle_{scene_id}_{box_id}"
                half = tuple(float(s) for s in box.half_size)
                cfg.scene.entities[ent_name] = EntityCfg(
                    spec_fn=lambda h=half: _box_spec(h),
                    init_state=EntityCfg.InitialStateCfg(pos=(0.0, 0.0, -100.0)),
                )
                obstacle_entities.append((ent_name, is_step_scene))

        sensors = []
        obstacle_sensor_names: list[str] = []
        for ent_name, is_step_scene in obstacle_entities:
            sname = f"amp_contact_{ent_name}"
            # On step/stair platforms, foot sole contact on top is required;
            # only non-foot body contact counts as an obstacle collision.
            if is_step_scene:
                primary_match = ContactMatch(
                    mode="body",
                    pattern=(
                        "^(pelvis|torso_link|left_knee_link|right_knee_link"
                        "|left_elbow_link|right_elbow_link)$"
                    ),
                    entity="robot",
                )
            else:
                primary_match = ContactMatch(
                    mode="subtree", pattern="pelvis", entity="robot"
                )
            sensors.append(
                ContactSensorCfg(
                    name=sname,
                    primary=primary_match,
                    secondary=ContactMatch(
                        mode="body",
                        pattern="box",
                        entity=ent_name,
                    ),
                    fields=("found",),
                    reduce="none",
                    num_slots=1,
                )
            )
            obstacle_sensor_names.append(sname)
        cfg.scene.sensors = tuple(sensors)
        cfg.commands = {}
        cfg.curriculum = {}
        cfg.actions = {
            "joint_pos": WholeBodyAmpActionCfg(
                entity_name="robot",
                random_pd=self.options.random_pd,
                random_rfi=self.options.random_rfi,
                rfi_amplitude_multiplier=self.options.rfi_amplitude_multiplier,
            )
        }
        cfg.observations = {
            "actor": ObservationGroupCfg(
                terms={"dummy": ObservationTermCfg(func=_zero_obs)},
                concatenate_terms=True,
                enable_corruption=False,
            )
        }
        cfg.rewards = {"dummy": RewardTermCfg(func=_zero_rew, weight=1.0)}
        cfg.terminations = {"dummy": TerminationTermCfg(func=_false_term)}
        cfg.events = {
            "reset_scene": EventTermCfg(func=_reset_amp_scene, mode="reset")
        }

        state = _AmpFieldState(
            manifest,
            bank,
            allowed,
            self.num_envs,
            self.device,
            motion_bank=motion_bank,
            rsi_prob=self.options.rsi_prob,
        )

        class _NativeAmpEnv(ManagerBasedRlEnv):
            def __init__(self) -> None:
                self.amp_field_state = state
                super().__init__(cfg=cfg, device=str(device))

        self.native = _NativeAmpEnv()
        self.state = state
        self.robot = self.native.scene["robot"]
        self.ctrl = self.native.amp_controller
        self.obstacle_sensor_names = tuple(obstacle_sensor_names)
        self.site_ids = torch.tensor(
            [self.robot.site_names.index(n) for n in G1_BODY_SCHEMA],
            dtype=torch.long,
            device=self.device,
        )
        self.key_body_ids = torch.tensor(
            [self.robot.body_names.index(n) for n in AMP_KEY_BODY_NAMES],
            dtype=torch.long,
            device=self.device,
        )
        self.step_count = torch.zeros(
            self.num_envs, dtype=torch.int64, device=self.device
        )
        self.max_steps = int(round(self.options.episode_length_s / 0.02))
        self._last_amp_obs = torch.zeros((self.num_envs, 83), device=self.device)

    def _compute_amp_obs(self) -> Tensor:
        data = self.robot.data
        idx = self.ctrl.indices
        q = data.joint_pos[:, idx]
        dq = data.joint_vel[:, idx]
        root_pos = data.root_link_pos_w - self.native.scene.env_origins
        root_quat = data.root_link_quat_w
        root_lin = data.root_link_lin_vel_w
        root_ang = data.root_link_ang_vel_w
        key_pos = data.body_link_pos_w[
            :, self.key_body_ids
        ] - self.native.scene.env_origins.unsqueeze(1)
        return extract_amp_observation(
            joint_pos=q,
            joint_vel=dq,
            root_pos_w=root_pos,
            root_quat_wxyz=root_quat,
            root_lin_vel_w=root_lin,
            root_ang_vel_w=root_ang,
            key_body_pos_w=key_pos,
        )

    def _query_field_and_obs(self) -> tuple[Tensor, dict[str, Tensor]]:
        data = self.robot.data
        idx = self.ctrl.indices
        origins = self.native.scene.env_origins
        site_pos_local = data.site_pos_w[:, self.site_ids] - origins.unsqueeze(1)
        sample = self.state.bank.sample(
            site_pos_local, self.state.scene_ids, self.state.goal_ids, source=False
        )
        root_quat = data.root_link_quat_w
        root_pos_local = data.root_link_pos_w - origins

        q_exp = root_quat.unsqueeze(1).expand(-1, len(G1_BODY_SCHEMA), -1)
        gf_b = quat_rotate_inverse_wxyz(q_exp, sample.guidance)
        sdf_grad_b = quat_rotate_inverse_wxyz(q_exp, sample.sdf_gradient)
        sdf_clamped = sample.sdf.clamp(-0.5, 2.0)

        goal_vec_w = self.state.goals - root_pos_local
        goal_dist = goal_vec_w[:, :2].norm(dim=-1, keepdim=True)
        goal_vec_b = quat_rotate_inverse_wxyz(
            root_quat, goal_vec_w / goal_dist.clamp_min(1e-3)
        )
        # Keep natural walking speed straight through the goal circle so AMP
        # style reward does not drop at ultra-low speeds before goal_radius.
        target_speed = torch.full(
            (self.num_envs, 1), self.options.target_speed_m_s, device=self.device
        )

        q_rel = data.joint_pos[:, idx] - self.ctrl.default
        dq = data.joint_vel[:, idx]
        obs = torch.cat(
            [
                data.root_link_ang_vel_b,
                data.projected_gravity_b,
                q_rel,
                dq,
                self.ctrl.actions,
                gf_b.reshape(self.num_envs, -1),
                sdf_grad_b.reshape(self.num_envs, -1),
                sdf_clamped,
                goal_vec_b,
                target_speed,
                goal_dist.clamp(0.0, 10.0),
            ],
            dim=-1,
        )
        aux = {
            "sdf": sample.sdf,
            "guidance": sample.guidance,
            "goal_dist": goal_dist.squeeze(-1),
            "target_speed": target_speed.squeeze(-1),
            "head_z": site_pos_local[:, 0, 2],
            "feet_z": site_pos_local[:, 3:5, 2],
            "pelvis_z": root_pos_local[:, 2],
        }
        return obs, aux

    def reset(self) -> Tensor:
        self.native.reset()
        self.step_count.zero_()
        self._last_amp_obs = self._compute_amp_obs()
        obs, _ = self._query_field_and_obs()
        return obs

    def step(self, actions: Tensor) -> tuple[Tensor, Tensor, Tensor, dict[str, Any]]:
        amp_s_t = self._last_amp_obs
        clipped = actions.clamp(-5.0, 5.0)
        self.native.step(clipped)
        self.step_count += 1

        amp_s_next = self._compute_amp_obs()
        obs, aux = self._query_field_and_obs()

        obstacle_collision = torch.zeros(
            self.num_envs, dtype=torch.bool, device=self.device
        )
        for sname in self.obstacle_sensor_names:
            found = self.native.scene[sname].data.found
            obstacle_collision |= found.flatten(1).any(dim=1)

        data = self.robot.data
        idx = self.ctrl.indices
        q = data.joint_pos[:, idx]
        dq = data.joint_vel[:, idx]
        torques = self.ctrl.compute_torques(q, dq, rfi=torch.zeros_like(q))

        sdf = aux["sdf"]
        # G1_BODY_SCHEMA indices:
        # 0=head, 1=pelvis, 2=torso, 3:5=feet, 5:7=hands, 7:9=knees, 9:11=shoulders
        fwd_b = torch.zeros((self.num_envs, 3), device=self.device)
        fwd_b[:, 0] = 1.0
        root_heading_xy_w = quat_rotate_wxyz(data.root_link_quat_w, fwd_b)[:, :2]
        rew_inputs = AmpFieldRewardInputs(
            root_vel_w=data.root_link_lin_vel_w,
            root_field_dir_w=aux["guidance"][:, 1],
            target_speed_m_s=aux["target_speed"],
            head_sdf_m=sdf[:, 0],
            feet_sdf_m=sdf[:, 3:5],
            hands_sdf_m=sdf[:, 5:7],
            knees_sdf_m=sdf[:, 7:9],
            shoulders_sdf_m=sdf[:, 9:11],
            joint_pos=q,
            soft_lower=self.ctrl.lower,
            soft_upper=self.ctrl.upper,
            torques=torques,
            actions=self.ctrl.actions,
            last_actions=self.ctrl.last_actions,
            last_last_actions=self.ctrl.last_last_actions,
            obstacle_collision=obstacle_collision,
            root_heading_xy_w=root_heading_xy_w,
            feet_z_w=aux["feet_z"],
        )
        terms = compute_amp_field_task_terms(rew_inputs)
        task_reward = aggregate_amp_field_task_reward(
            terms, AMP_FIELD_TASK_SCALES, dt=0.02
        )

        reached_goal = aux["goal_dist"] <= self.options.goal_radius_m
        task_reward = task_reward + 2.0 * reached_goal.to(dtype=torch.float32)
        fall = (aux["pelvis_z"] < self.options.fall_pelvis_z_m) | (
            data.projected_gravity_b[:, 2] > self.options.fall_gravity_z_max
        )
        timeout = self.step_count >= self.max_steps
        dones = reached_goal | fall | timeout
        if self.options.terminate_on_collision:
            dones = dones | obstacle_collision

        if dones.any():
            reset_ids = torch.nonzero(dones, as_tuple=True)[0]
            _reset_amp_scene(self.native, reset_ids)
            self.ctrl.reset(reset_ids)
            self.step_count[reset_ids] = 0
            obs, _ = self._query_field_and_obs()

        self._last_amp_obs = self._compute_amp_obs()
        infos = {
            "amp_s_t": amp_s_t,
            "amp_s_next": amp_s_next,
            "amp_valid": ~dones,
            "reached_goal": reached_goal,
            "obstacle_collision": obstacle_collision,
            "fall": fall,
            "timeout": timeout,
            "head_z": aux["head_z"],
        }
        return obs, task_reward, dones, infos

    def close(self) -> None:
        self.native.close()
