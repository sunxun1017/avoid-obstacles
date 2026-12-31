"""Native mjlab 29-DoF AMP + GPU 3D potential-field environment for Unitree G1."""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Any

import torch
from mjlab.actuator import BuiltinMotorActuatorCfg
from mjlab.entity import EntityCfg
from mjlab.envs import ManagerBasedRlEnv
from mjlab.envs.mdp import dr as mjlab_dr
from mjlab.managers.event_manager import EventTermCfg
from mjlab.managers.metrics_manager import MetricsTermCfg
from mjlab.managers.observation_manager import (
    ObservationGroupCfg,
    ObservationTermCfg,
)
from mjlab.managers.reward_manager import RewardTermCfg
from mjlab.managers.scene_entity_config import SceneEntityCfg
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
from embodied_learning.data.amp_groups import TrainingGroups
from embodied_learning.data.amp_guidance import GuidedBank
from embodied_learning.data.amp_motion_bank import AmpMotionBank
from embodied_learning.data.amp_stages import PhaseTrainingGroups
from embodied_learning.data.field_scenes import (
    SceneManifest,
    box_quat_wxyz,
)
from embodied_learning.perception.voxel_heightmap import (
    VoxelHeightmapBank,
    rebuild_voxel_foot_guidance,
)
from embodied_learning.robots.g1 import (
    CAT_JOINT_NAMES,
    G1_ADDED_SITES,
    G1_BODY_SCHEMA,
)
from embodied_learning.simulators.mjlab.amp_control import (
    AMP_DEFAULT_JOINTS,
    WholeBodyAmpActionCfg,
)
from embodied_learning.simulators.mjlab.amp_fields import (
    BatchedAmpFields,
    project_foot_sites,
)
from embodied_learning.simulators.mjlab.amp_geometry import (
    AmpContacts,
    AmpGeometry,
    record_substep_contacts,
)
from embodied_learning.simulators.mjlab.field_traversal import _box_spec
from embodied_learning.tasks.amp_balance import Parking, balance_terms
from embodied_learning.tasks.amp_guided_reward import GuidedProgress
from embodied_learning.tasks.amp_progress import ProgressReward
from embodied_learning.tasks.amp_randomization import (
    AmpDomainRandomizer,
    randomization_profile,
)
from embodied_learning.tasks.cat_amp_reward import (
    AMP_FIELD_TASK_SCALES,
    AmpFieldRewardInputs,
    aggregate_amp_field_task_reward,
    compute_amp_field_task_terms,
    compute_standing_quality,
    traversal_reward,
)
from embodied_learning.tasks.field_assets import FieldBank

AMP_COMPACT_OBS_DIM = 175
AMP_ENV_OBS_DIM = 262
AMP_ENV_ACTION_DIM = 29


@dataclass(frozen=True)
class CatAmpEnvOptions:
    """Explicit physics, randomization, and task settings (always logged)."""

    num_envs: int = 256
    seed: int = 42
    episode_length_s: float = 16.0
    target_speed_m_s: float = 0.65
    goal_radius_m: float = 0.25
    fall_pelvis_z_m: float = 0.50
    fall_gravity_z_max: float = -0.35
    random_pd: bool = False
    random_rfi: bool = False
    rfi_amplitude_multiplier: float = 0.0
    noise_level: float = 0.0
    terminate_on_collision: bool = False
    rsi_prob: float = 0.0
    stand_hold_steps: int = 150
    arrival_ramp_start_m: float = 0.45
    arrival_ramp_end_m: float = 0.05
    park_enter_radius_m: float = 0.22
    park_exit_radius_m: float = 0.30
    foot_guidance_radius_m: float = 0.35
    rsi_category_weights: tuple[tuple[str, float], ...] | None = None
    v6: bool = False
    balanced_starts: bool = False
    progress_control: bool = False
    terminal_balance: bool = False
    parking_strength: float = 1.0
    stand_fraction: float = 0.0
    compact_obs: bool = False
    grouped: bool = False
    batched_fields: bool = False
    hurdle_fall_pelvis_z_m: float | None = None
    project_foot_guidance: bool = True
    stage_sampling: bool = False
    refined_rewards: bool = False
    narrow_hurdle: bool = False
    anti_drag: bool = False
    dr_profile: str = "none"
    random_scenes: int = 0

    @property
    def obs_dim(self) -> int:
        """Return the common actor, critic and demonstration input width."""
        return AMP_COMPACT_OBS_DIM if self.compact_obs else AMP_ENV_OBS_DIM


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
        rsi_category_weights: tuple[tuple[str, float], ...] | None = None,
        balanced_starts: bool = False,
    ) -> None:
        self.manifest = manifest
        self.bank = bank
        self.allowed = allowed
        self.groups: TrainingGroups | PhaseTrainingGroups | None = None
        self.balanced_starts = balanced_starts
        self.motion_bank = motion_bank
        self.rsi_prob = rsi_prob
        self.rsi_category_weights = dict(
            rsi_category_weights or (("locomotion", 1.0),)
        )
        self.is_step_scene_lut = torch.tensor(
            [
                "step" in s.id.lower() or "stair" in s.id.lower()
                for s in manifest.scenes
            ],
            dtype=torch.bool,
            device=device,
        )
        self.scene_ids = torch.zeros(num_envs, dtype=torch.int64, device=device)
        self.goal_ids = torch.zeros(num_envs, dtype=torch.int64, device=device)
        self.goals = torch.zeros((num_envs, 3), dtype=torch.float32, device=device)
        self.stood_once = torch.zeros(num_envs, dtype=torch.bool, device=device)
        self.settled_steps = torch.zeros(num_envs, dtype=torch.int64, device=device)
        self.prev_goal_dist = torch.zeros(
            num_envs, dtype=torch.float32, device=device
        )
        self.reached_goal_once = torch.zeros(
            num_envs, dtype=torch.bool, device=device
        )
        self.progress: ProgressReward | None = None
        self.randomizer: AmpDomainRandomizer | None = None
        self.safe_start_y_max = torch.tensor(
            [
                min(
                    (
                        abs(b.center[1]) - b.half_size[1] - 0.35
                        for b in s.boxes
                        if (b.center[2] - b.half_size[2] <= 0.10)
                        and (b.center[2] + b.half_size[2] >= 1.50)
                    ),
                    default=0.95,
                )
                for s in manifest.scenes
            ],
            dtype=torch.float32,
            device=device,
        ).clamp_min(0.0)
        self.generation = 0


def _reset_amp_scene(env: Any, env_ids: Tensor | None) -> None:
    state: _AmpFieldState = env.amp_field_state
    if env_ids is None:
        env_ids = torch.arange(env.num_envs, device=env.device)
    count = len(env_ids)
    if state.groups is None:
        allowed = torch.tensor(state.allowed, device=env.device, dtype=torch.int64)
        selected = allowed[torch.randint(len(allowed), (count,), device=env.device)]
    else:
        selected = state.groups.draw(env_ids)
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
        if state.balanced_starts:
            # Stable slot IDs preserve pairs even with partial resets.
            start_ids = slots % len(scene.starts)
            goal_ids = (slots // len(scene.starts)) % len(scene.goals)
        else:
            start_ids = torch.randint(
                len(scene.starts), (len(slots),), device=env.device
            )
            goal_ids = torch.randint(
                len(scene.goals), (len(slots),), device=env.device
            )
        starts = roots.new_tensor(scene.starts)[start_ids]
        roots[mask, :3] = starts + env.scene.env_origins[slots]
        state.goal_ids[slots] = goal_ids
        state.goals[slots] = roots.new_tensor(scene.goals)[goal_ids]

    if state.randomizer is not None and state.randomizer.config.enabled:
        state.randomizer.reset(env_ids)
        cfg = state.randomizer.config
        if (
            not state.balanced_starts
            and state.randomizer.strength > 0.0
            and (cfg.start_y_range_m > 0.0 or cfg.start_yaw_range_rad > 0.0)
        ):
            dy, dyaw = state.randomizer.sample_start_offsets(count)
            limit = state.safe_start_y_max[selected]
            local_y = (roots[:, 1] - env.scene.env_origins[env_ids, 1] + dy).clamp(
                -limit, limit
            )
            roots[:, 1] = local_y + env.scene.env_origins[env_ids, 1]
            half = 0.5 * dyaw
            roots[:, 3] = torch.cos(half)
            roots[:, 6] = torch.sin(half)

    state.stood_once[env_ids] = False
    env.amp_geometry.reset(env_ids)
    state.settled_steps[env_ids] = 0
    state.reached_goal_once[env_ids] = False
    init_xy_local = roots[:, :2] - env.scene.env_origins[env_ids, :2]
    state.prev_goal_dist[env_ids] = (state.goals[env_ids, :2] - init_xy_local).norm(
        dim=-1
    )

    if state.progress is not None:
        state.progress.reset(env_ids, state.prev_goal_dist[env_ids])

    q_init = robot.data.default_joint_pos[env_ids].clone()
    dq_init = robot.data.default_joint_vel[env_ids].clone()
    rsi = None
    if state.motion_bank is not None and state.rsi_prob > 0.0:
        rsi = (
            (torch.rand(count, device=env.device) < state.rsi_prob)
            .nonzero()
            .flatten()
        )
        if rsi.numel():
            ref = state.motion_bank.sample_reference_states(
                rsi.numel(),
                category_weights=state.rsi_category_weights,
                only_valid_rsi=True,
            )
            ctrl = env.amp_controller
            # Preserve the complete reference frame, translating XY to the start.
            q_init[rsi[:, None], ctrl.indices] = ref["joint_pos"].clamp(
                ctrl.lower, ctrl.upper
            )
            dq_init[rsi[:, None], ctrl.indices] = ref["joint_vel"]
            roots[rsi, 2] = (
                ref["root_pos_w"][:, 2] + env.scene.env_origins[env_ids[rsi], 2]
            )
            roots[rsi, 3:7] = ref["root_quat_wxyz"]
            roots[rsi, 7:10] = ref["root_lin_vel_w"]
            roots[rsi, 10:13] = ref["root_ang_vel_w"]
    robot.write_root_state_to_sim(roots, env_ids=env_ids)
    robot.write_joint_state_to_sim(q_init, dq_init, env_ids=env_ids)
    if rsi is not None and rsi.numel():
        # Joint clipping may change the support height. The native reset will
        # run forward again after this final write and the obstacle updates.
        env.sim.forward()
        slots = env_ids[rsi]
        roots[rsi, 2] -= env.amp_geometry.lowest_sole(env)[slots]
        robot.write_root_state_to_sim(roots[rsi], env_ids=slots)
    for scene_id, scene in enumerate(state.manifest.scenes):
        for box_id, box in enumerate(scene.boxes):
            pose = torch.zeros(count, 7, device=env.device)
            pose[:, 3:7] = pose.new_tensor(box_quat_wxyz(box))
            pose[:, :3] = pose.new_tensor(box.center)
            pose[selected != scene_id, 2] = -100.0
            pose[:, :3] += env.scene.env_origins[env_ids]
            env.scene[f"obstacle_{scene_id}_{box_id}"].write_mocap_pose_to_sim(
                pose, env_ids=env_ids
            )
    state.generation += 1


def _advance_stand(
    state: _AmpFieldState, settled_now: Tensor, required: int
) -> Tensor:
    """Count uninterrupted holds and emit a single event per episode."""
    state.settled_steps = torch.where(settled_now, state.settled_steps + 1, 0)
    event = (required > 0) & (state.settled_steps >= required) & ~state.stood_once
    state.stood_once |= event
    return event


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
        guided_bank: GuidedBank | None = None,
        motion_bank: AmpMotionBank | None = None,
        device: str = "cuda:0",
    ) -> None:
        self.options = options or CatAmpEnvOptions()
        self.guided_bank = guided_bank
        expert_manifest = manifest
        if self.options.stage_sampling and not self.options.grouped:
            raise ValueError("Stage sampling requires grouped training.")
        if self.options.refined_rewards and not self.options.stage_sampling:
            raise ValueError("Refined rewards require stage sampling.")
        if self.options.narrow_hurdle and not self.options.stage_sampling:
            raise ValueError("Narrow hurdle rewards require stage sampling.")
        if self.options.narrow_hurdle and self.options.refined_rewards:
            raise ValueError("Cannot combine narrow_hurdle with refined_rewards.")
        if self.options.anti_drag and not self.options.stage_sampling:
            raise ValueError("Anti-drag penalties require stage sampling.")
        if self.options.anti_drag and self.options.refined_rewards:
            raise ValueError("Cannot combine anti_drag with refined_rewards.")
        if self.options.grouped:
            if (
                guided_bank is None
                or not self.options.compact_obs
                or not self.options.v6
                or allowed_scenes is not None
                or self.options.stand_fraction
                != (0.15 if self.options.stage_sampling else 0.125)
            ):
                raise ValueError(
                    "Expected compact guided training with grouped resets."
                )
            expert_manifest = SceneManifest(
                manifest.scenes[: len(guided_bank.goals)]
            )
        if guided_bank is not None and (
            not self.options.progress_control
            or guided_bank.identity != expert_manifest.identity
        ):
            raise ValueError("Guidance requires matching progress-control scenes.")
        if (
            self.options.v6
            and self.options.rsi_prob > 0.0
            and any(
                name != "locomotion" and weight > 0
                for name, weight in (self.options.rsi_category_weights or ())
            )
        ):
            raise ValueError("V6 starts require flat locomotion references.")
        self.device = torch.device(device)
        self.num_envs = self.options.num_envs
        if self.options.terminal_balance and (
            not self.options.v6
            or not self.options.stand_hold_steps
            or not 0
            < self.options.park_enter_radius_m
            <= self.options.goal_radius_m
            < self.options.park_exit_radius_m
        ):
            raise ValueError(
                "Terminal balance requires v6 with a valid parking zone."
            )
        fraction = self.options.stand_fraction
        n_stand = int(fraction * self.num_envs)
        if fraction and (
            not self.options.terminal_balance
            or guided_bank is None
            or not 0 < n_stand < self.num_envs
        ):
            raise ValueError("Reserve a nonempty subset of guided training slots.")
        if n_stand:
            guided_bank.build_stand_pools()
        self.stand_slots = (
            torch.arange(self.num_envs, device=self.device)
            >= self.num_envs - n_stand
        )
        self.parking = (
            Parking(self.num_envs, self.device)
            if self.options.terminal_balance
            else None
        )
        if self.parking is not None:
            self.parking.strength = self.options.parking_strength
            self.parking.full.copy_(self.stand_slots)
        self.obs_dim = self.options.obs_dim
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

        step_entities: set[str] = set()
        for scene_id, scene in enumerate(manifest.scenes):
            is_step_scene = "step" in scene.id.lower() or "stair" in scene.id.lower()
            for box_id, box in enumerate(scene.boxes):
                ent_name = f"obstacle_{scene_id}_{box_id}"
                half = tuple(float(s) for s in box.half_size)
                cfg.scene.entities[ent_name] = EntityCfg(
                    spec_fn=lambda h=half: _box_spec(h),
                    init_state=EntityCfg.InitialStateCfg(pos=(0.0, 0.0, -100.0)),
                )
                if is_step_scene:
                    step_entities.add(ent_name)

        sensors = []
        for side in ("left", "right"):
            sensors.append(
                ContactSensorCfg(
                    name=f"amp_{side}_ground",
                    primary=ContactMatch(
                        mode="geom",
                        pattern=f"{side}_foot.*_collision",
                        entity="robot",
                    ),
                    secondary=ContactMatch(mode="body", pattern="terrain"),
                    fields=("found",),
                    reduce="netforce",
                    num_slots=1,
                )
            )
        cfg.scene.sensors = tuple(sensors)
        cfg.metrics["amp_contact"] = MetricsTermCfg(
            func=record_substep_contacts, per_substep=True
        )
        cfg.commands = {}
        cfg.curriculum = {}
        dr_cfg = randomization_profile(
            self.options.dr_profile,
            nominal_speed=self.options.target_speed_m_s,
        )
        if self.options.noise_level > dr_cfg.obs_noise_level:
            dr_cfg = replace(dr_cfg, obs_noise_level=self.options.noise_level)
        if self.options.random_pd and dr_cfg.pd_scale_delta == 0.0:
            dr_cfg = replace(dr_cfg, pd_scale_delta=0.25)
        if self.options.random_rfi and dr_cfg.rfi_multiplier == 0.0:
            dr_cfg = replace(
                dr_cfg, rfi_multiplier=self.options.rfi_amplitude_multiplier
            )
        self.dr_cfg = dr_cfg
        use_pd = self.options.random_pd or dr_cfg.pd_scale_delta > 0.0
        use_rfi = self.options.random_rfi or dr_cfg.rfi_multiplier > 0.0
        cfg.actions = {
            "joint_pos": WholeBodyAmpActionCfg(
                entity_name="robot",
                v6=self.options.v6,
                random_pd=use_pd,
                random_rfi=use_rfi,
                rfi_amplitude_multiplier=max(
                    self.options.rfi_amplitude_multiplier, dr_cfg.rfi_multiplier
                ),
                pd_scale_delta=dr_cfg.pd_scale_delta if use_pd else 0.0,
                action_delay_prob=dr_cfg.action_delay_prob,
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
        events: dict[str, EventTermCfg] = {
            "reset_scene": EventTermCfg(func=_reset_amp_scene, mode="reset")
        }
        if dr_cfg.friction_range is not None:
            foot_geoms = tuple(
                f"{side}_foot{i}_collision"
                for side in ("left", "right")
                for i in range(1, 8)
            )
            events["foot_friction"] = EventTermCfg(
                func=mjlab_dr.geom_friction,
                mode="startup",
                params={
                    "asset_cfg": SceneEntityCfg("robot", geom_names=foot_geoms),
                    "operation": "abs",
                    "ranges": dr_cfg.friction_range,
                    "shared_random": True,
                },
            )
        if dr_cfg.torso_com_offset_m > 0.0:
            c_off = dr_cfg.torso_com_offset_m
            events["base_com"] = EventTermCfg(
                func=mjlab_dr.body_com_offset,
                mode="startup",
                params={
                    "asset_cfg": SceneEntityCfg("robot", body_names=("torso_link",)),
                    "operation": "add",
                    "ranges": {
                        0: (-c_off, c_off),
                        1: (-c_off, c_off),
                        2: (-c_off, c_off),
                    },
                },
            )
        cfg.events = events

        state = _AmpFieldState(
            manifest,
            bank,
            allowed,
            self.num_envs,
            self.device,
            motion_bank=motion_bank,
            rsi_prob=0.0 if guided_bank is not None else self.options.rsi_prob,
            rsi_category_weights=self.options.rsi_category_weights,
            balanced_starts=self.options.balanced_starts,
        )

        if self.options.grouped:
            assert guided_bank is not None
            guided_bank.build_recovery_pools()
            if self.options.stage_sampling:
                state.groups = PhaseTrainingGroups(
                    manifest, guided_bank, self.num_envs, self.device
                )
            else:
                state.groups = TrainingGroups(
                    manifest, len(expert_manifest.scenes), self.num_envs, self.device
                )
            self.stand_slots = state.groups.standing
            assert self.parking is not None
            self.parking.full.copy_(self.stand_slots)

        if self.options.progress_control:
            if not self.options.v6 or any("step" in s.id for s in manifest.scenes):
                raise ValueError("Progress control requires v6 without steps.")
            count = max(1, max(len(s.boxes) for s in manifest.scenes))
            reward_cls = (
                GuidedProgress if guided_bank is not None else ProgressReward
            )
            state.progress = reward_cls(self.num_envs, count, self.device)

        narrow_hurdle = self.options.narrow_hurdle

        self.randomizer = AmpDomainRandomizer(
            self.dr_cfg,
            self.num_envs,
            self.device,
            nominal_speed=self.options.target_speed_m_s,
        )
        state.randomizer = self.randomizer

        class _NativeAmpEnv(ManagerBasedRlEnv):
            def __init__(self) -> None:
                self.amp_field_state = state
                super().__init__(cfg=cfg, device=str(device))
                self.amp_contacts = AmpContacts(self, step_entities)
                self.amp_geometry = AmpGeometry(
                    self,
                    manifest,
                    state.is_step_scene_lut,
                    narrow_hurdle=narrow_hurdle,
                )

        self.native = _NativeAmpEnv()
        self.state = state
        # Keep the two specialists' fall criteria when their scenes share a batch.
        self.fall_heights = None
        if self.options.hurdle_fall_pelvis_z_m is not None:
            boxes = self.native.amp_geometry.boxes
            valid = boxes[..., 3] > 0
            low = (boxes[..., 2] - boxes[..., 5]) <= 0.60
            hurdle = (valid & low).any(dim=1) & ~state.is_step_scene_lut
            self.fall_heights = torch.where(
                hurdle,
                self.options.hurdle_fall_pelvis_z_m,
                self.options.fall_pelvis_z_m,
            )
        self.heightmap_bank = VoxelHeightmapBank(
            tuple(goals[0] for goals in bank.fields),
            device=self.device,
            scenes=manifest.scenes if self.options.v6 else None,
            batched=self.options.batched_fields,
        )
        foot_fields = tuple(
            tuple(
                replace(
                    f,
                    guidance=rebuild_voxel_foot_guidance(
                        f, foot_radius_m=self.options.foot_guidance_radius_m
                    ),
                )
                for f in goals
            )
            for goals in bank.fields
        )
        self.ground_grid = torch.tensor(
            [scene.origin[2] == 0.0 for scene in manifest.scenes], device=self.device
        )
        self.foot_bank = FieldBank(
            fields=foot_fields,
            identity=bank.identity,
            scene_names=bank.scene_names,
            source_profile=bank.source_profile,
            cache_identity=bank.cache_identity,
            source_interpolation=bank.source_interpolation,
        )
        self.batched_fields = (
            BatchedAmpFields(bank, self.foot_bank)
            if self.options.batched_fields
            else None
        )
        self.robot = self.native.scene["robot"]
        self.ctrl = self.native.amp_controller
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
        self.torso_id = self.robot.body_names.index("torso_link")
        self.foot_body_ids = torch.tensor(
            [
                self.robot.body_names.index("left_ankle_roll_link"),
                self.robot.body_names.index("right_ankle_roll_link"),
            ],
            dtype=torch.long,
            device=self.device,
        )
        self._prev_joint_vel = torch.zeros(
            (self.num_envs, 29), dtype=torch.float32, device=self.device
        )
        self.ctrl.dr_strength = self.randomizer.strength
        self.step_count = torch.zeros(
            self.num_envs, dtype=torch.int64, device=self.device
        )
        self.max_steps = int(round(self.options.episode_length_s / 0.02))
        self._last_amp_obs = torch.zeros((self.num_envs, 83), device=self.device)

    def set_dr_strength(self, strength: float) -> None:
        """Scale curriculum randomization strength in [0, 1] across env and PD."""
        self.randomizer.set_strength(strength)
        self.ctrl.dr_strength = float(strength)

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

    def _com_xy(self) -> Tensor:
        """Use the entire robot subtree, in the same frame as foot bounds."""
        data = self.robot.data
        xy = data.data.subtree_com[:, data.indexing.root_body_id, :2]
        return xy - self.native.scene.env_origins[:, :2]

    def _query_field_and_obs(
        self, *, update_latch: bool = True, expert: bool = False
    ) -> tuple[Tensor, dict[str, Tensor]]:
        data = self.robot.data
        idx = self.ctrl.indices
        origins = self.native.scene.env_origins
        site_pos_local = data.site_pos_w[:, self.site_ids] - origins.unsqueeze(1)
        # Only v6 replaces foot SDF and gradients with physical geometry below.
        # Keep the true positions for rewards, contact and clearance measures.
        query = site_pos_local
        if self.options.v6 and self.options.project_foot_guidance:
            query = project_foot_sites(
                site_pos_local, self.ground_grid[self.state.scene_ids]
            )
        if self.options.batched_fields:
            sdf, grad, guidance = self.batched_fields.sample(
                query, self.state.scene_ids, self.state.goal_ids
            )
        else:
            sample = self.state.bank.sample(
                site_pos_local,
                self.state.scene_ids,
                self.state.goal_ids,
                source=False,
            )
            foot_sample = self.foot_bank.sample(
                query[:, 3:5],
                self.state.scene_ids,
                self.state.goal_ids,
                source=False,
            )
            guidance = sample.guidance.clone()
            guidance[:, 3:5] = foot_sample.guidance
            sdf, grad = sample.sdf, sample.sdf_gradient
        root_quat = data.root_link_quat_w
        root_pos_local = data.root_link_pos_w - origins

        fwd_b = torch.zeros((self.num_envs, 3), device=self.device)
        fwd_b[:, 0] = 1.0
        heading_raw = quat_rotate_wxyz(root_quat, fwd_b)[:, :2]
        heading_xy = heading_raw / heading_raw.norm(dim=-1, keepdim=True).clamp_min(
            1e-6
        )

        # Foot clearance is a reward input even when maps are hidden from the policy.
        foot_under_h, foot_ahead_h = self.heightmap_bank.sample_foot_obstacle_height(
            site_pos_local[:, 3:5, :2], heading_xy, self.state.scene_ids
        )

        q_exp = root_quat.unsqueeze(1).expand(-1, len(G1_BODY_SCHEMA), -1)
        gf_b = quat_rotate_inverse_wxyz(q_exp, guidance)
        geom = self.native.amp_geometry.measure(
            self.native,
            self.state.scene_ids,
            per_foot=self.options.progress_control or self.parking is not None,
        )
        if self.options.v6:
            sdf, grad = sdf.clone(), grad.clone()
            sdf[:, 0], sdf[:, 3:5] = geom["head_sdf"], geom["feet_sdf"]
            grad[:, 0], grad[:, 3:5] = geom["head_grad"], geom["feet_grad"]
        sdf_grad_b = quat_rotate_inverse_wxyz(q_exp, grad)
        sdf_clamped = sdf.clamp(-0.5, 2.0)

        goal_vec_w = self.state.goals - root_pos_local
        goal_dist_1d = goal_vec_w[:, :2].norm(dim=-1)
        goal_dist = goal_dist_1d.unsqueeze(-1)
        # A distant goal predicted crouching even on empty v5 routes. Keep the
        # full distance for the task, limiting the actor to the braking zone.
        # Remove the vertical term too, or delta_z / distance leaks range.
        range_limit = 10.0
        if self.options.v6:
            goal_vec_w[:, 2] = 0.0
            range_limit = self.options.arrival_ramp_start_m
        goal_vec_b = quat_rotate_inverse_wxyz(
            root_quat, goal_vec_w / goal_dist.clamp_min(1e-3)
        )

        base_speed = (
            torch.full(
                (self.num_envs,), self.options.target_speed_m_s, device=self.device
            )
            if expert
            else self.randomizer.target_speed
        )
        if self.options.stand_hold_steps > 0:
            denom = max(
                self.options.arrival_ramp_start_m - self.options.arrival_ramp_end_m,
                1e-3,
            )
            ramp = ((goal_dist_1d - self.options.arrival_ramp_end_m) / denom).clamp(
                0.0, 1.0
            )
            target_speed_1d = base_speed * ramp
            move_weight_1d = (target_speed_1d / 0.20).clamp(0.0, 1.0)
            arrival_blend_1d = 1.0 - move_weight_1d
        else:
            target_speed_1d = base_speed
            move_weight_1d = torch.ones(self.num_envs, device=self.device)
            arrival_blend_1d = torch.zeros(self.num_envs, device=self.device)

        obs_speed, obs_dist = target_speed_1d, goal_dist
        if self.parking is not None:
            direction, alpha, parked = self.parking.command(
                goal_vec_w,
                goal_dist_1d,
                data.root_link_lin_vel_w[:, :2].norm(dim=1),
                enter=self.options.park_enter_radius_m,
                leave=self.options.park_exit_radius_m,
                update=update_latch,
                expert=expert,
            )
            goal_vec_b = quat_rotate_inverse_wxyz(root_quat, direction)
            # Blend the policy input over 1.6 s. Reward no further movement
            # toward the center once the robot is inside and slow.
            obs_speed = target_speed_1d * (1 - alpha)
            obs_dist = torch.lerp(
                goal_dist,
                torch.full_like(goal_dist, self.options.arrival_ramp_end_m),
                alpha[:, None],
            )
            arrival_blend_1d = 1 - move_weight_1d * (1 - alpha)
            target_speed_1d = target_speed_1d.masked_fill(parked, 0)
            move_weight_1d = move_weight_1d.masked_fill(parked, 0)

        ang_vel_obs = data.root_link_ang_vel_b
        proj_grav_obs = data.projected_gravity_b
        q_rel = data.joint_pos[:, idx] - self.ctrl.default
        dq = data.joint_vel[:, idx]
        gf_obs, sdf_grad_obs, sdf_obs = gf_b, sdf_grad_b, sdf_clamped
        if not expert:
            gf_obs, sdf_grad_obs, sdf_obs = self.randomizer.corrupt_field(
                gf_obs, sdf_grad_obs, sdf_obs
            )
            ang_vel_obs, proj_grav_obs, q_rel, dq = self.randomizer.corrupt_proprio(
                ang_vel_obs, proj_grav_obs, q_rel, dq
            )
        features = [
            ang_vel_obs,
            proj_grav_obs,
            q_rel,
            dq,
            self.ctrl.actions,
            gf_obs.reshape(self.num_envs, -1),
            sdf_grad_obs.reshape(self.num_envs, -1),
            sdf_obs,
            goal_vec_b,
            obs_speed.unsqueeze(-1),
            obs_dist.clamp(0.0, range_limit),
        ]
        if not self.options.compact_obs:
            ground_hm, ceil_hm = self.heightmap_bank.sample_local_maps(
                root_pos_local[:, :2], heading_xy, self.state.scene_ids
            )
            features.extend((arrival_blend_1d.unsqueeze(-1), ground_hm, ceil_hm))
        obs = torch.cat(features, dim=-1)
        aux = {
            **geom,
            "root_xy": root_pos_local[:, :2],
            "sdf": sdf,
            "sdf_gradient": grad,
            "guidance": guidance,
            "goal_dist": goal_dist_1d,
            "target_speed": target_speed_1d,
            "move_weight": move_weight_1d,
            "stand_mode": arrival_blend_1d,
            "head_z": site_pos_local[:, 0, 2],
            "feet_z": site_pos_local[:, 3:5, 2],
            "pelvis_z": root_pos_local[:, 2],
            "heading_xy": heading_xy,
            "foot_under_h": foot_under_h,
            "foot_ahead_h": foot_ahead_h,
        }
        return obs, aux

    def _guided_reset(self, ids: Tensor) -> None:
        """Reset only selected slots after native controller and obstacle reset."""
        bank = self.guided_bank
        if bank is None:
            return
        self.reset_phase[ids] = 0
        groups = self.state.groups
        if groups is not None:
            if isinstance(groups, PhaseTrainingGroups):
                assert self.parking is not None
                self.parking.full[ids] = groups.standing[ids]
            slots, idx, offsets = groups.samples(
                bank,
                self.state.scene_ids,
                ids,
                self.options.rsi_prob,
                self.reset_phase,
            )
            if slots.numel() == 0:
                return
            special = ids[self.stand_slots[ids]]
        else:
            dedicated = self.stand_slots[ids]
            ordinary = ids[
                ~dedicated
                & (torch.rand(len(ids), device=self.device) < self.options.rsi_prob)
            ]
            special = ids[dedicated]
            slots = torch.cat((ordinary, special))
            if slots.numel() == 0:
                return
            idx = bank.sample(self.state.scene_ids[ordinary])
            self.reset_phase[ordinary] = bank.phase[idx]
            offsets = None
            if special.numel():
                late, stage, delta = bank.sample_stand(self.state.scene_ids[special])
                idx = torch.cat((idx, late))
                offsets = torch.cat((delta.new_zeros(len(ordinary), 4), delta))
                self.reset_phase[special] = stage + 5
        if isinstance(groups, PhaseTrainingGroups):
            groups.write(bank, self, slots, idx, offsets)
        else:
            bank.write(self, slots, idx, offsets=offsets)
        progress = self.state.progress
        assert isinstance(progress, GuidedProgress)
        progress.reset(slots, self.state.prev_goal_dist[slots])
        geo = self.native.amp_geometry
        measured = geo.measure(self.native, self.state.scene_ids, per_foot=True)
        progress.seed(
            slots,
            geo.boxes[self.state.scene_ids[slots]],
            measured["foot_bounds"][slots],
            measured["heads"][slots, 0] - geo.head_radius,
            geo.entered,
            geo.cleared,
        )
        # Do not pay a roof-exit bonus for starting beyond the last obstacle.
        suppress = special if groups is None else ids[groups.group[ids] == 3]
        progress.recovered[suppress] = geo.cleared[suppress]
        self.state.reached_goal_once[special] = (
            self.state.prev_goal_dist[special] <= self.options.goal_radius_m
        )

    def reset(self) -> Tensor:
        self.native.reset()
        self.step_count.zero_()
        self._prev_joint_vel.zero_()
        if self.guided_bank is not None:
            self.reset_phase = torch.zeros_like(self.step_count)
            self._guided_reset(torch.arange(self.num_envs, device=self.device))
        if self.parking is not None:
            self.parking.reset(
                torch.arange(self.num_envs, device=self.device), self._com_xy()
            )
        self._last_amp_obs = self._compute_amp_obs()
        obs, _ = self._query_field_and_obs(update_latch=False)
        return obs

    def step(self, actions: Tensor) -> tuple[Tensor, Tensor, Tensor, dict[str, Any]]:
        amp_s_t = self._last_amp_obs
        clipped = actions.clamp(-5.0, 5.0)
        contacts = self.native.amp_contacts
        contacts.flags.zero_()
        self.native.step(clipped)
        # Include the final post-integration pose in addition to the ten solves.
        obstacle_collision = contacts.sample().bool()
        step_top = (contacts.flags & 2).bool()
        self.step_count += 1

        amp_s_next = self._compute_amp_obs()
        obs, aux = self._query_field_and_obs(update_latch=True)

        feet_contact = torch.stack(
            [
                self.native.scene[f"amp_{side}_ground"]
                .data.found.flatten(1)
                .any(dim=1)
                for side in ("left", "right")
            ],
            dim=-1,
        )

        data = self.robot.data
        idx = self.ctrl.indices
        q = data.joint_pos[:, idx]
        dq = data.joint_vel[:, idx]
        torques = self.ctrl.compute_torques(q, dq, rfi=torch.zeros_like(q))
        feet_vel_w = data.site_vel_w[:, self.site_ids[3:5], :3]

        move_weight = aux["move_weight"]
        feet_quat_w = data.body_link_quat_w[:, self.foot_body_ids]

        sdf = aux["sdf"]
        # G1_BODY_SCHEMA indices:
        # 0=head, 1=pelvis, 2=torso, 3:5=feet, 5:7=hands, 7:9=knees, 9:11=shoulders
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
            root_heading_xy_w=aux["heading_xy"],
            feet_z_w=aux["feet_z"],
            root_ang_vel_b=data.root_link_ang_vel_b,
            default_joint_pos=self.ctrl.default,
            pelvis_z_w=aux["pelvis_z"],
            goal_dist_m=aux["goal_dist"],
            prev_goal_dist_m=self.state.prev_goal_dist,
            move_weight=move_weight,
            feet_vel_w=feet_vel_w,
            feet_gf_w=aux["guidance"][:, 3:5],
            feet_sdf_grad_w=aux["sdf_gradient"][:, 3:5],
            feet_contact=feet_contact,
            feet_ahead_obs_h=aux["foot_ahead_h"],
            feet_under_obs_h=aux["foot_under_h"],
            is_step_env=self.state.is_step_scene_lut[self.state.scene_ids],
            joint_vel=dq,
            prev_joint_vel=self._prev_joint_vel,
            proj_grav_b=data.projected_gravity_b,
            feet_quat_w=feet_quat_w,
        )
        terms = compute_amp_field_task_terms(rew_inputs)
        progress = self.state.progress
        if progress is not None:
            terms["action_rate"] *= 0.5
        stand_quality = compute_standing_quality(rew_inputs)
        fall_height = (
            self.options.fall_pelvis_z_m
            if self.fall_heights is None
            else self.fall_heights[self.state.scene_ids]
        )
        fall = (aux["pelvis_z"] < fall_height) | (
            data.projected_gravity_b[:, 2] > self.options.fall_gravity_z_max
        )
        events = self.native.amp_geometry.advance(
            aux,
            self.state.scene_ids,
            obstacle_collision,
            step_top,
            fall,
        )
        diagnostics = {}
        if self.parking is not None:
            com = self._com_xy()
            com_velocity = (com - self.parking.previous_com) / self.native.step_dt
            self.parking.previous_com.copy_(com)
            blend = events.get("amp_hurdle_blend")
            if blend is not None:
                ctx = events["amp_context"]
                open_space = torch.where(
                    (ctx == 0) | (ctx == 2),
                    1.0 - blend,
                    (ctx == 3).to(dtype=q.dtype),
                ) * (~events["under_roof"]).to(dtype=q.dtype)
            else:
                open_space = (
                    (events["amp_context"] == 0) | (events["amp_context"] == 3)
                ) & ~events["under_roof"]
            balance = balance_terms(
                joint=q,
                reference=self.parking.reference,
                torso_quat=data.body_link_quat_w[:, self.torso_id],
                height=aux["pelvis_z"],
                com=com,
                com_velocity=com_velocity,
                omega=data.root_link_ang_vel_b,
                bounds=aux["foot_bounds"],
                contact=feet_contact,
                distance=aux["goal_dist"],
                gate=1 - move_weight,
                open_space=open_space,
                goal_radius=self.options.goal_radius_m,
            )
            stand_quality = balance.pop("quality")
            terms["standing_stability"] = (1 - move_weight) * stand_quality
            diagnostics = balance
        guided = isinstance(progress, GuidedProgress)
        if progress is not None:
            drive, pace_gate, stalled = progress.motion(
                aux["goal_dist"],
                events["safe_progress"],
                braking=self.options.arrival_ramp_start_m,
                target_step=self.randomizer.target_speed.clamp_min(0.10)
                * self.native.step_dt,
            )
            geo = self.native.amp_geometry
            if guided:
                stability = {}
                if self.options.refined_rewards or self.options.anti_drag:
                    feet = self.foot_body_ids
                    foot_speed = geo.tangent_speed(
                        self.native,
                        data.body_link_pos_w[:, feet],
                        data.body_link_vel_w[:, feet],
                    )
                    if self.options.refined_rewards:
                        stability = dict(
                            torso_quat=data.body_link_quat_w[:, self.torso_id],
                            root_ang_vel_b=data.root_link_ang_vel_b,
                            foot_speed=foot_speed,
                        )
                    else:
                        foot_xy = data.body_link_pos_w[:, feet, :2]
                        foot_dx = (
                            (foot_xy[:, 0] - foot_xy[:, 1]) * aux["heading_xy"]
                        ).sum(dim=-1)
                        stability = dict(
                            foot_speed=foot_speed,
                            foot_dx=foot_dx,
                            anti_drag=True,
                        )
                extra, pace_gate, signals = progress.guided(
                    geo.boxes[self.state.scene_ids],
                    aux,
                    events,
                    geo.cleared,
                    q[:, 14],
                    data.projected_gravity_b,
                    data.root_link_lin_vel_w,
                    feet_contact,
                    terms,
                    drive,
                    pace_gate,
                    stalled,
                    narrow_hurdle=self.options.narrow_hurdle,
                    allow_bypass=geo.allow_bypass[self.state.scene_ids],
                    **stability,
                )
            else:
                stages, signals = progress.passage(
                    geo.boxes[self.state.scene_ids],
                    aux,
                    events,
                    geo.cleared,
                    q[:, 14],
                )
                extra = drive + stages
            events.update(signals)
            events["stalled"] = stalled
        task_reward = aggregate_amp_field_task_reward(
            terms, AMP_FIELD_TASK_SCALES, dt=0.02
        )
        if self.options.v6:
            gain = self.state.prev_goal_dist - aux["goal_dist"]
            task_reward += traversal_reward(
                events,
                aux["head_sdf"],
                aux["pelvis_z"],
                q[:, 14],
                torch.zeros_like(gain) if guided else gain,
                target_progress=aux["target_speed"] * self.native.step_dt,
            )
        if progress is not None:
            task_reward += extra - 4.0 * fall.float()
        if self.parking is not None:
            task_reward -= diagnostics.pop("cost")
        self.state.prev_goal_dist.copy_(aux["goal_dist"])

        v_xy_norm = data.root_link_lin_vel_w[:, :2].norm(dim=-1)
        gyro_norm = data.root_link_ang_vel_b.norm(dim=-1)
        in_goal = aux["goal_dist"] <= self.options.goal_radius_m
        reached_goal = in_goal & ~self.state.reached_goal_once
        self.state.reached_goal_once |= in_goal
        settled_now = (
            in_goal
            & (v_xy_norm < 0.15)
            & (gyro_norm < 0.35)
            & (aux["head_z"] >= 1.10)
            & feet_contact.all(dim=-1)
            & (~obstacle_collision)
        )
        strict_settled_now = (
            in_goal
            & (v_xy_norm < 0.12)
            & (gyro_norm < 0.30)
            & (aux["head_z"] >= 1.12)
            & feet_contact.all(dim=-1)
            & (~obstacle_collision)
        )
        if self.parking is not None:
            # Keep the historical evaluation event separately for paired comparisons.
            settled_now = strict_settled_now & diagnostics.pop("balanced")
            diagnostics["balanced_now"] = settled_now
            diagnostics["parked"] = self.parking.active.clone()
            diagnostics["stand_training"] = self.stand_slots.clone()
            diagnostics["stand_training_fall"] = self.stand_slots & fall
            diagnostics["stand_training_balanced"] = self.stand_slots & settled_now
        settled_milestone = _advance_stand(
            self.state,
            settled_now & events["safe_progress"],
            self.options.stand_hold_steps,
        )
        if self.options.stand_hold_steps > 0:
            task_reward = task_reward + settled_milestone.float()
        else:
            task_reward = task_reward + 3.0 * reached_goal.float()
        reached_goal_once_out = self.state.reached_goal_once.clone()

        no_col = (~obstacle_collision).to(dtype=torch.float32)
        dir_xy = aux["guidance"][:, 1, :2]
        unit_dir_xy = dir_xy / dir_xy.norm(dim=-1, keepdim=True).clamp_min(1e-6)
        proj_speed = (data.root_link_lin_vel_w[:, :2] * unit_dir_xy).sum(dim=-1)
        forward_gate = (proj_speed / 0.25).clamp(0.15, 1.0)
        if progress is not None:
            forward_gate = torch.where(
                aux["goal_dist"] > self.options.arrival_ramp_start_m,
                pace_gate,
                (proj_speed / 0.25).clamp(0.0, 1.0),
            )
        stand_gate = (1.0 - move_weight) * (aux["goal_dist"] <= 0.30).to(
            dtype=torch.float32
        )
        amp_style_scale = (move_weight * forward_gate + stand_gate).clamp(
            0.0, 1.0
        ) * no_col
        supplement = 0.08 if self.parking is not None else 0.35
        stand_style_sub = supplement * stand_gate * stand_quality * no_col

        timeout = self.step_count >= self.max_steps
        if self.options.stand_fraction:
            groups = self.state.groups
            if groups is None:
                truncated = self.stand_slots & (self.step_count >= 300)
            else:
                geo = self.native.amp_geometry
                present = geo.boxes[self.state.scene_ids, :, 3] > 0
                completed = (geo.cleared | ~present).all(1)
                truncated = groups.deadline(
                    completed,
                    self.step_count,
                    arrived=self.state.reached_goal_once,
                )
                diagnostics["group_id"] = groups.group.clone()
                diagnostics["practice_complete"] = (
                    truncated & ~fall & ~obstacle_collision
                )
                diagnostics["recovery_dynamic"] = groups.dynamic.clone()
            timeout |= truncated
        clean_trunc = timeout & ~fall & ~obstacle_collision
        if self.options.stand_hold_steps == 0:
            clean_trunc = clean_trunc & ~reached_goal
        ids = torch.where(clean_trunc)[0]
        if self.options.stand_fraction or ids.numel():
            diagnostics["practice_timeout"] = ids
            diagnostics["practice_final_obs"] = obs[ids]
        if self.options.stand_hold_steps > 0:
            dones = fall | timeout
        else:
            dones = reached_goal | fall | timeout
        if self.options.terminate_on_collision:
            dones = dones | obstacle_collision
            task_reward = task_reward - 3.0 * obstacle_collision.to(
                dtype=torch.float32
            )

        amp_valid = (
            (~dones)
            & (~obstacle_collision)
            & ((move_weight > 0.5) | (stand_gate > 0.5))
        )

        groups = self.state.groups
        if isinstance(groups, PhaseTrainingGroups):
            # Attribute terminal events before reset changes the slot's source.
            diagnostics.update(
                phase_source=groups.source.clone(),
                phase_mirrored=groups.mirrored.clone(),
                phase_policy_walk=groups.policy_walk.clone(),
            )
            groups.observe(self, events, feet_contact, dones)
        self.randomizer.step_speed(self.native.step_dt)
        in_swing = (events["amp_context"] == 2) & (feet_contact.sum(dim=-1) == 1)
        self.randomizer.apply_push(
            self.robot, in_swing=in_swing, dt=self.native.step_dt
        )
        self._prev_joint_vel.copy_(dq)
        if dones.any():
            reset_ids = torch.nonzero(dones, as_tuple=True)[0]
            # Native reset refreshes kinematics and sensors after all writes.
            self.native.reset(env_ids=reset_ids)
            self._prev_joint_vel[reset_ids] = 0.0
            self.step_count[reset_ids] = 0
            self._guided_reset(reset_ids)
            if self.parking is not None:
                self.parking.reset(reset_ids, self._com_xy())
            obs, _ = self._query_field_and_obs(update_latch=False)

        self._last_amp_obs = self._compute_amp_obs()
        infos = {
            "amp_s_t": amp_s_t,
            "amp_s_next": amp_s_next,
            "amp_valid": amp_valid,
            "amp_style_scale": amp_style_scale,
            "stand_style_sub": stand_style_sub,
            "reached_goal": reached_goal,
            "reached_goal_once": reached_goal_once_out,
            **events,
            **diagnostics,
            "settled_stand": settled_milestone,
            "pelvis_z": aux["pelvis_z"],
            "root_xy": aux["root_xy"],
            "waist_pitch": q[:, 14],
            "head_top_z": aux["head_top_z"],
            "head_clearance": aux["head_sdf"],
            "feet_clearance": aux["feet_sdf"],
            "strict_settled_now": strict_settled_now,
            "obstacle_collision": obstacle_collision,
            "fall": fall,
            "timeout": timeout,
            "head_z": aux["head_z"],
            "feet_z": aux["feet_z"],
        }
        if isinstance(groups, PhaseTrainingGroups):
            infos.update(
                reset_source=groups.source.clone(),
                reset_mirrored=groups.mirrored.clone(),
                reset_policy_walk=groups.policy_walk.clone(),
            )
        if guided:
            stop = (
                11
                if self.options.grouped
                else (8 if self.options.stand_fraction else 5)
            )
            for phase in range(1, stop):
                infos[f"reset_phase_{phase}"] = dones & (self.reset_phase == phase)
        return obs, task_reward, dones, infos

    def close(self) -> None:
        self.native.close()
