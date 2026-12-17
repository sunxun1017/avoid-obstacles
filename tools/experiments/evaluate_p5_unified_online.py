"""Evaluate Stage 5 unified static+dynamic online closed-loop LiDAR planning."""

from __future__ import annotations

import argparse
import copy
import json
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from unittest.mock import patch

import mujoco
import numpy as np
import torch

CODE = Path(__file__).resolve().parents[2]
for extra in (CODE / "src", CODE / "tools/experiments"):
    if str(extra) not in sys.path:
        sys.path.insert(0, str(extra))

from evaluate_p4_online_closed_loop import (  # noqa: E402
    CAT_EXPERT_SHA256,
    DT,
    FINAL_GOAL,
    GRID_ORIGIN,
    GRID_SHAPE,
    LIDAR_MAX_RANGE_M,
    MAX_FIELD_AGE_S,
    NAV_STEP_LIMIT,
    OFFLINE_ONLY_TASK_KEYS,
    STAND_TARGET_STEPS,
    STARTS,
    UNITREE_LIMITS,
    UPDATE_PERIOD_S,
    VOXEL_SIZE,
    _apply_nominal_physics,
    _box,
    _install_final_goal_hooks,
    _load_online_cat_actor,
    _make_unitree_factory,
    _p50,
    _p95,
    _upright_head_clearance,
    _yaw_from_quat,
)
from train_cat_curriculum import sha256, write_json  # noqa: E402

from embodied_learning.data.field_scenes import load_scene_manifest  # noqa: E402
from embodied_learning.policies.cat_expert_handoff import (  # noqa: E402
    _MODE_CODES,
    ExpertMode,
    HandoffConfig,
    MultiExpertHandoffActor,
)
from embodied_learning.simulators.mjlab import (  # noqa: E402
    cat_traversal as native_cat,
)
from embodied_learning.simulators.mjlab.cat_online import (  # noqa: E402
    refresh_online_fields,
)
from embodied_learning.simulators.mjlab.cat_sensors import (  # noqa: E402
    CatSensorReader,
    OnlineSensorConfig,
)
from embodied_learning.simulators.mjlab.cat_traversal import (  # noqa: E402
    make_cat_env,
)
from embodied_learning.tasks.cat_corridor_avoidance import (  # noqa: E402
    compute_unitree_waypoint_command,
)
from embodied_learning.tasks.cat_high_level_planner import Motion  # noqa: E402
from embodied_learning.tasks.cat_online import CatOnlineFields  # noqa: E402
from embodied_learning.tasks.cat_online_planner import (  # noqa: E402
    OnlineStaticPlanner,
    OnlineStaticPlannerConfig,
)
from embodied_learning.tasks.cat_static_route_generator import (  # noqa: E402
    ExpertCalibrationProfile,
)
from embodied_learning.tasks.cat_unified_online_supervisor import (  # noqa: E402
    UnifiedDecision,
    UnifiedOnlineSupervisor,
    UnifiedSupervisorConfig,
)

HUMAN_HALF = (0.23, 0.31, 0.72)
BLOCKER_HALF = (0.23, 0.425, 0.72)


@dataclass(frozen=True)
class DynamicFixtureMotion:
    """Deterministic mocap obstacle trajectory aligned across paired arms."""

    x_m: float
    start_y_m: float
    end_y_m: float
    speed_y_m_s: float
    appearance_step: int
    half_size: tuple[float, float, float]

    def pose(self, step: int) -> tuple[float, float, float]:
        if step < self.appearance_step:
            return (self.x_m, 0.0, -100.0)
        dy = self.speed_y_m_s * (step - self.appearance_step) * DT
        raw_y = self.start_y_m + dy
        if self.speed_y_m_s >= 0:
            y = min(self.end_y_m, raw_y)
        else:
            y = max(self.end_y_m, raw_y)
        return (self.x_m, y, self.half_size[2])


def _humanoid_fixture_spec(half_size: tuple[float, float, float]):
    if half_size != HUMAN_HALF:
        return _ORIG_BOX_SPEC(half_size)
    spec = mujoco.MjSpec()
    body = spec.worldbody.add_body(name="box")
    for name, pos, size in (
        ("torso", (0, 0, 0.24), (0.22, 0.29, 0.22)),
        ("head", (0.01, 0, 0.60), (0.13, 0.13, 0.12)),
        ("left_leg", (0, 0.14, -0.34), (0.15, 0.095, 0.34)),
        ("right_leg", (0, -0.14, -0.34), (0.15, 0.095, 0.34)),
    ):
        body.add_geom(
            name=name,
            type=mujoco.mjtGeom.mjGEOM_BOX,
            pos=pos,
            size=size,
            rgba=(0.21, 0.43, 0.72, 1),
        )
    return spec


_ORIG_BOX_SPEC = native_cat._box_spec


def build_p5_scenarios() -> list[dict]:
    """Construct the 3 unified static+dynamic online LiDAR scenarios."""
    u1_boxes = [
        _box("block_right", "wall", -0.60, -1.70, 0.0, 2.20, 1.20, 1.6),
        _box("wall_n", "wall", -0.60, 1.16, 0.0, 2.20, 0.12, 1.6),
        _box("bar_0", "bar", 0.0, 0.0, 0.0, 0.18, 2.20, 0.100),
        _box("block_left", "wall", -0.60, 2.30, 0.0, 2.20, 2.20, 1.6),
    ]
    u2_boxes = [
        _box("wall_s", "wall", -0.15, -1.16, 0.0, 3.30, 0.12, 1.6),
        _box("wall_n", "wall", -0.15, 1.16, 0.0, 3.30, 0.12, 1.6),
        _box("dead_end_wall", "wall", 1.35, 0.0, 0.0, 0.20, 2.20, 1.6),
        _box("block_left", "wall", -0.15, 2.30, 0.0, 3.30, 2.20, 1.6),
    ]
    u3_boxes = [
        _box("wall_s", "wall", -0.10, -0.91, 0.0, 2.8, 0.12, 1.6),
        _box("wall_n", "wall", -0.10, 0.91, 0.0, 2.8, 0.12, 1.6),
        _box("block_right", "wall", -0.10, -1.62, 0.0, 2.8, 1.30, 1.6),
        _box("roof_left", "roof", 0.0, 2.07, 1.35, 1.30, 2.20, 0.14),
        _box("wall_left_out", "wall", -0.10, 3.23, 0.0, 2.8, 0.12, 1.6),
    ]
    return [
        dict(
            id="u1_hurdle_with_crossing_obstacle",
            boxes=u1_boxes,
            dynamic=DynamicFixtureMotion(
                x_m=0.95,
                start_y_m=-1.45,
                end_y_m=1.65,
                speed_y_m_s=0.28,
                appearance_step=110,
                half_size=HUMAN_HALF,
            ),
        ),
        dict(
            id="u2_occluded_dead_end_with_dynamic_crosser",
            boxes=u2_boxes,
            dynamic=DynamicFixtureMotion(
                x_m=0.40,
                start_y_m=-1.55,
                end_y_m=-3.35,
                speed_y_m_s=-0.28,
                appearance_step=520,
                half_size=HUMAN_HALF,
            ),
        ),
        dict(
            id="u3_dynamic_blocker_forces_low_roof_switch",
            boxes=u3_boxes,
            dynamic=DynamicFixtureMotion(
                x_m=0.40,
                start_y_m=-0.42,
                end_y_m=0.0,
                speed_y_m_s=0.25,
                appearance_step=100,
                half_size=BLOCKER_HALF,
            ),
        ),
    ]


def _write_p5_scenario_config(
    benchmark_assets: Path, out_dir: Path, scenario: dict
) -> tuple[Path, dict, dict, int]:
    protocol = json.loads((benchmark_assets / "protocol.json").read_text())
    base_settings = json.loads(
        (benchmark_assets / "stages/9/config.json").read_text()
    )
    settings = copy.deepcopy(base_settings)
    for key in OFFLINE_ONLY_TASK_KEYS:
        settings["task"].pop(key, None)
    dyn: DynamicFixtureMotion = scenario["dynamic"]
    boxes = [
        dict(center=b["center"], half_size=[s / 2 for s in b["size"]])
        for b in scenario["boxes"]
    ]
    dyn_idx = len(boxes)
    boxes.append(
        dict(center=[dyn.x_m, 0.0, -100.0], half_size=list(dyn.half_size))
    )
    settings["scenes"] = [
        dict(
            id=scenario["id"],
            origin=list(GRID_ORIGIN),
            shape=list(GRID_SHAPE),
            voxel_size=VOXEL_SIZE,
            starts=[list(s) for s in STARTS],
            goals=[list(FINAL_GOAL)],
            boxes=boxes,
        )
    ]
    cfg_dir = out_dir / "configs"
    cfg_dir.mkdir(parents=True, exist_ok=True)
    cfg_path = cfg_dir / f"{scenario['id']}.json"
    write_json(cfg_path, settings)
    return cfg_path, settings, protocol, dyn_idx


def _build_p5_env(
    cfg_path: Path,
    settings: dict,
    protocol: dict,
    scenario: dict,
    *,
    seed: int,
    device: str,
):
    from embodied_learning.tasks.cat_hurdle import apply_runtime_settings

    manifest = load_scene_manifest(cfg_path)
    sensor = OnlineSensorConfig(
        source="lidar",
        max_range=LIDAR_MAX_RANGE_M,
        azimuth_count=128,
        elevation_count=32,
    )
    bank = CatOnlineFields(
        manifest,
        num_envs=1,
        device=device,
        update_period=UPDATE_PERIOD_S,
        max_age=MAX_FIELD_AGE_S,
        execution="async",
        field_backend="cuda",
        mapping_backend="warp",
        max_rays=sensor.azimuth_count * sensor.elevation_count,
        double_buffer_goal_switch=True,
        foot_radius_m=float(protocol["foot_radius_m"]),
        source_interpolation=protocol.get("source_interpolation", "legacy_xz"),
    )
    bank.start()
    try:
        with patch.object(native_cat, "_box_spec", _humanoid_fixture_spec):
            env = make_cat_env(
                manifest,
                bank,
                risk_guidance=protocol.get("risk_guidance"),
                scene_ids=[scenario["id"]],
                num_envs=1,
                device=device,
                seed=seed,
                options=settings["task"],
                online_sensor=sensor,
            )
        if protocol.get("standing_slip_mode") == "ground_contact_v1":
            env.cat_state.standing_contact_slip = True
        if protocol.get("standing_balance_mode") == "stand_free_v1":
            env.cat_state.standing_balance_free = True
        apply_runtime_settings(env, protocol)
        if "source_interpolation" in protocol:
            env.schema["source_interpolation"] = protocol["source_interpolation"]
        if protocol.get("optimization_profile") == "brax_0_12_3_v1":
            env.schema["optimization_profile"] = "brax_0_12_3_v1"
            env.schema["policy_activation"] = "swish"
        return env, bank
    except BaseException:
        bank.close()
        raise


def _live_lidar_hits(native) -> np.ndarray:
    if native.cat_sensor_reader is None:
        native.cat_sensor_reader = CatSensorReader(
            native, native.cat_sensor_config
        )
    rays = native.cat_sensor_reader.read()
    valid = (rays.valid_mask & rays.hit_mask)[0]
    if not bool(valid.any()):
        return np.empty((0, 3), dtype=np.float32)
    pts = rays.endpoints[0][valid] - native.scene.env_origins[0]
    return pts.detach().cpu().numpy()


@torch.inference_mode()
def _run_p5_episode(
    env,
    bank: CatOnlineFields,
    cat_actor,
    unitree_factory,
    scenario: dict,
    dyn_idx: int,
    *,
    arm_name: str,
    seed: int,
    reference_initial: dict | None,
) -> tuple[dict, dict]:
    state = env.cat_state
    native = env.unwrapped
    robot = native.scene["robot"].data
    dyn_entity = native.scene[f"obstacle_0_{dyn_idx}"]
    dyn_motion: DynamicFixtureMotion = scenario["dynamic"]

    if arm_name == "online_static_only":
        sup_cfg = UnifiedSupervisorConfig(dynamic_enabled=False)
    elif arm_name == "online_unified_instant":
        sup_cfg = UnifiedSupervisorConfig(
            dynamic_enabled=True, estimate_velocity=False
        )
    else:
        sup_cfg = UnifiedSupervisorConfig(
            dynamic_enabled=True, estimate_velocity=True
        )

    planner = OnlineStaticPlanner(
        origin=GRID_ORIGIN,
        voxel_size=VOXEL_SIZE,
        goal_xy=FINAL_GOAL[:2],
        config=OnlineStaticPlannerConfig(
            replan_period_s=0.45,
            hysteresis_s=1.50,
            switch_radius_m=0.25,
            min_route_wall_clear_m=0.32,
        ),
        profile=ExpertCalibrationProfile(robot_radius_m=0.50),
    )
    supervisor = UnifiedOnlineSupervisor(planner, config=sup_cfg)
    step_flags, restore_hooks = _install_final_goal_hooks(env)
    actor = MultiExpertHandoffActor(
        env, cat_actor, unitree_factory, HandoffConfig(blend_steps=10)
    )

    try:
        _apply_nominal_physics(native, state)
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
        ids = torch.arange(1, device=env.device)
        state.allowed = (0,)
        state.goals.copy_(state.goals.new_tensor([[*FINAL_GOAL]]))
        env.reset_slots(ids)
        bank.online.goal_switch_swap_ms.clear()
        hidden = state.goals.new_tensor([(dyn_motion.x_m, 0.0, -100.0, 1, 0, 0, 0)])
        hidden[:, :3] += native.scene.env_origins
        dyn_entity.write_mocap_pose_to_sim(hidden, env_ids=ids)

        data = native.sim.data
        initial = dict(
            qpos=data.qpos.detach().cpu().numpy().copy(),
            qvel=data.qvel.detach().cpu().numpy().copy(),
            phase=state.gait.phase.detach().cpu().numpy().copy(),
            scene_ids=state.scene_ids.detach().cpu().numpy().copy(),
        )
        if reference_initial is not None:
            for key, arr in initial.items():
                np.testing.assert_array_equal(
                    arr, reference_initial[key], err_msg=f"{arm_name}:{key}"
                )

        actor.unitree.rng.manual_seed(seed + 100_000_000)
        actor.initialize_episodes(ids, ExpertMode.UNITREE_WALK)
        _apply_nominal_physics(native, state)

        refresh_online_fields(native)
        deadline = time.monotonic() + 10.0
        while int(bank.online.versions[0]) < 1:
            bank.online.poll()
            if time.monotonic() >= deadline:
                raise RuntimeError(f"Initial async field timeout: {arm_name}")
            time.sleep(0.01)
        bank.timestamp = time.monotonic()
        state._key = None
        state._last_common = None
        obs = native.observation_manager.compute()

        mode = ExpertMode.UNITREE_WALK
        h1_done = False
        h2_done = False
        obstacle_cleared = False
        last_map_version = -1
        last_occ_np: np.ndarray | None = None
        last_known_np: np.ndarray | None = None
        route_state = None
        decision: UnifiedDecision | None = None
        worker_ms: list[float] = []
        field_ages_ms: list[float] = []
        seen_worker_pub = 0

        arrived_goal = False
        arrived_step = None
        entered_stand = False
        stand_dwell = 0
        stand_steps = 0
        collision = False
        fall = False
        invalid = False
        nav_timeout = False
        nav_steps = 0
        max_gsw = 0
        max_blk = 0

        max_steps = NAV_STEP_LIMIT + STAND_TARGET_STEPS + 50
        for step in range(1, max_steps + 1):
            if step == dyn_motion.appearance_step or (
                step > dyn_motion.appearance_step and dyn_motion.speed_y_m_s != 0.0
            ):
                pose = state.goals.new_tensor([(*dyn_motion.pose(step), 1, 0, 0, 0)])
                pose[:, :3] += native.scene.env_origins
                dyn_entity.write_mocap_pose_to_sim(pose, env_ids=ids)

            _apply_nominal_physics(native, state)
            native.episode_length_buf.clamp_(max=900)
            roots = (robot.root_link_pos_w - native.scene.env_origins).cpu().numpy()
            quats = robot.root_link_quat_w.cpu().numpy()
            lin = float(robot.root_link_lin_vel_w.norm(dim=-1).item())
            ang = float(robot.root_link_ang_vel_b.norm(dim=-1).item())
            left_g = bool(native.scene["cat_left_ground"].data.found.any().item())
            right_g = bool(native.scene["cat_right_ground"].data.found.any().item())
            double_sup = left_g and right_g
            rx, ry = float(roots[0, 0]), float(roots[0, 1])
            yaw = _yaw_from_quat(tuple(quats[0].tolist()))
            dist_goal = float(np.hypot(rx - FINAL_GOAL[0], ry - FINAL_GOAL[1]))
            now_s = step * DT

            if bank.online.poll():
                pub = int(bank.online._published)
                if pub > seen_worker_pub and bank.online.last_update_seconds > 0:
                    worker_ms.append(bank.online.last_update_seconds * 1000.0)
                    seen_worker_pub = pub

            if mode is ExpertMode.UNITREE_STAND:
                field_goal_xy = FINAL_GOAL[:2]
                walk_target_xy = FINAL_GOAL[:2]
                route_mode = (
                    route_state.candidate.mode if route_state is not None else "walk"
                )
                need_cat = (
                    route_state.candidate.expert == "cat_traversal_v2"
                    if route_state is not None
                    else False
                )
                span = route_state.obs_span if route_state is not None else None
                at_final = True
                gain = 1.0
                allow_cat = True
            else:
                committed = mode is ExpertMode.CAT_TRAVERSAL
                wp_radius = 0.45 if committed else 0.25
                map_ver = int(bank.online.versions[0])
                if map_ver != last_map_version:
                    occ_pair = bank.latest_occupancy(0)
                    if occ_pair is not None:
                        last_occ_np = occ_pair[0].cpu().numpy()
                        last_known_np = occ_pair[1].cpu().numpy()
                        route_state = supervisor.update_static_map(
                            last_occ_np,
                            (rx, ry),
                            now_s=now_s,
                            committed=committed,
                            switch_radius_m=wp_radius,
                            known_mask=last_known_np,
                        )
                        last_map_version = map_ver
                elif route_state is not None:
                    planner.advance_waypoint((rx, ry), switch_radius_m=wp_radius)

                if (step % 5 == 0 or decision is None) and last_occ_np is not None:
                    hits_xyz = _live_lidar_hits(native)
                    settled_stop = double_sup and lin < 0.15 and ang < 0.45
                    decision = supervisor.step_dynamic(
                        hits_xyz,
                        last_occ_np,
                        (rx, ry),
                        lin,
                        now_s,
                        route_state,
                        in_cat_mode=committed,
                        settled_stop=settled_stop,
                        known_mask=last_known_np,
                    )
                else:
                    supervisor.advance_local_detour((rx, ry))

                gain = (
                    supervisor.step_ramp_gain(
                        now_s, settled=double_sup and lin < 0.15 and ang < 0.45
                    )
                    if decision is not None
                    else 1.0
                )
                if route_state is not None:
                    raw_goal_xy = route_state.current_waypoint
                    at_final = route_state.at_final_goal
                else:
                    raw_goal_xy = FINAL_GOAL[:2]
                    at_final = True
                gmin_x = GRID_ORIGIN[0] + 0.16
                gmax_x = GRID_ORIGIN[0] + (GRID_SHAPE[0] - 1) * VOXEL_SIZE - 0.16
                gmin_y = GRID_ORIGIN[1] + 0.16
                gmax_y = GRID_ORIGIN[1] + (GRID_SHAPE[1] - 1) * VOXEL_SIZE - 0.16
                field_goal_xy = (
                    float(np.clip(raw_goal_xy[0], gmin_x, gmax_x)),
                    float(np.clip(raw_goal_xy[1], gmin_y, gmax_y)),
                )
                walk_target_xy = (
                    decision.target_xy
                    if (decision is not None and decision.detour_active)
                    else field_goal_xy
                )
                if decision is not None and decision.detour_active:
                    at_final = False
                route_mode = (
                    route_state.candidate.mode if route_state is not None else "walk"
                )
                need_cat = (
                    route_state.candidate.expert == "cat_traversal_v2"
                    if route_state is not None
                    else False
                )
                span = route_state.obs_span if route_state is not None else None
                allow_cat = (
                    decision.allow_cat_entry if decision is not None else True
                )

            state.goals[0, 0] = field_goal_xy[0]
            state.goals[0, 1] = field_goal_xy[1]
            state.goals[0, 2] = FINAL_GOAL[2]

            cmds = torch.zeros((1, 3), device=env.device)
            target_mode = torch.tensor(
                [_MODE_CODES[mode]], dtype=torch.int64, device=env.device
            )
            ramp_trigger = torch.zeros(1, dtype=torch.bool, device=env.device)

            if mode is ExpertMode.UNITREE_WALK:
                settled_stop = double_sup and lin < 0.15 and ang < 0.45
                if not h1_done and need_cat and span is not None and not allow_cat:
                    near_cat = (
                        route_mode == "cross" and rx >= span[0] - 1.55
                    ) or (
                        route_mode == "duck"
                        and rx >= span[0] - 1.25
                        and abs(ry - span[2]) < 0.80
                    )
                    if near_cat:
                        gain = (
                            min(
                                gain,
                                supervisor.step_ramp_gain(
                                    now_s, settled=settled_stop
                                ),
                            )
                            if supervisor.motion is Motion.STOP
                            else 0.0
                        )
                vx, vy, wz = compute_unitree_waypoint_command(
                    (rx, ry), walk_target_xy, yaw, gain, UNITREE_LIMITS
                )
                if step <= 25:
                    vx, vy, wz = 0.0, 0.0, 0.0
                cmds[0] = cmds.new_tensor((vx, vy, wz))

                if not h1_done and need_cat and span is not None and allow_cat:
                    obs_xmin, _, obs_y = span
                    if route_mode == "cross":
                        enter_cat = rx >= obs_xmin - 1.35
                    else:
                        enter_cat = (
                            rx >= obs_xmin - 1.05 and abs(ry - obs_y) < 0.30
                        )
                    if enter_cat:
                        h1_done = True
                        mode = ExpertMode.CAT_TRAVERSAL
                        target_mode[0] = _MODE_CODES[ExpertMode.CAT_TRAVERSAL]

                if (
                    (h2_done or not need_cat)
                    and at_final
                    and dist_goal <= 0.35
                    and supervisor.motion is Motion.CONTINUE
                    and not bool(actor.mixer.ramping[0])
                ):
                    ramp_trigger[0] = True
                if at_final and dist_goal <= 0.45 and not arrived_goal:
                    arrived_goal = True
                    arrived_step = step

                head_clear = (
                    _upright_head_clearance(scenario["boxes"], (rx, ry))
                    >= actor.config.stand_min_head_clearance_m
                )
                stand_ok = (
                    (h2_done or not need_cat)
                    and bool(actor.mixer.ramping[0])
                    and dist_goal <= 0.45
                    and head_clear
                    and double_sup
                    and lin < actor.config.stand_enter_linear_m_s
                    and ang < actor.config.stand_enter_angular_rad_s
                )
                stand_dwell = stand_dwell + 1 if stand_ok else 0
                if stand_dwell >= actor.config.stand_dwell_steps or (
                    bool(actor.mixer.ramping[0])
                    and int(actor.mixer.ramp_step[0]) >= actor.config.ramp_steps
                    and head_clear
                    and double_sup
                    and ang < 1.0
                ):
                    entered_stand = True
                    mode = ExpertMode.UNITREE_STAND
                    target_mode[0] = _MODE_CODES[ExpertMode.UNITREE_STAND]

            elif mode is ExpertMode.CAT_TRAVERSAL:
                if not h2_done and obstacle_cleared and span is not None:
                    _, obs_xmax, _ = span
                    exit_x = obs_xmax + (0.75 if route_mode == "cross" else 0.45)
                    if rx >= exit_x:
                        h2_done = True
                        mode = ExpertMode.UNITREE_WALK
                        target_mode[0] = _MODE_CODES[ExpertMode.UNITREE_WALK]
                        vx, vy, wz = compute_unitree_waypoint_command(
                            (rx, ry), walk_target_xy, yaw, 1.0, UNITREE_LIMITS
                        )
                        cmds[0] = cmds.new_tensor((vx, vy, wz))

            actor.set_commands(cmds)
            if ramp_trigger.any():
                actor.start_ramp_brake(ramp_trigger, cmds)
            actor.set_modes(target_mode)
            actions = actor.predict(obs)

            max_gsw = max(max_gsw, int(bank.online.goal_switch_count[0]))
            max_blk = max(max_blk, int(bank.online.goal_switch_blackout_steps[0]))
            step_flags.clear()
            obs, _, _done, _ = env.step(actions)
            max_gsw = max(
                max_gsw,
                int(step_flags.get("goal_switch_count", 0)),
                int(bank.online.goal_switch_count[0]),
            )
            max_blk = max(
                max_blk,
                int(step_flags.get("goal_switch_blackout_steps", 0)),
                int(bank.online.goal_switch_blackout_steps[0]),
            )
            if bank.last_query is not None and bool(
                torch.isfinite(bank.last_query.age[0])
            ):
                field_ages_ms.append(float(bank.last_query.age[0]) * 1000.0)

            fl = step_flags["latest"][0]
            col = bool(fl[1:4].any())
            fal = bool(fl[0])
            inv = bool(fl[4])
            suc = bool(fl[6])
            if col:
                collision = True
            if fal:
                fall = True
            if inv:
                invalid = True

            after = (robot.root_link_pos_w - native.scene.env_origins).cpu().numpy()
            arx, ary = float(after[0, 0]), float(after[0, 1])
            adist = float(np.hypot(arx - FINAL_GOAL[0], ary - FINAL_GOAL[1]))
            if suc or adist <= 0.45:
                if not arrived_goal:
                    arrived_goal = True
                    arrived_step = step

            if (
                need_cat
                and route_state is not None
                and route_state.obs_span is not None
            ):
                _, obs_xmax, obs_y = route_state.obs_span
                if arx > obs_xmax + 0.05 and (
                    route_mode == "cross" or abs(ary - obs_y) < 1.10
                ):
                    obstacle_cleared = True

            if mode is ExpertMode.UNITREE_STAND:
                stand_steps += 1
                if stand_steps >= STAND_TARGET_STEPS or col or fal or inv:
                    break
            else:
                nav_steps += 1
                if col or fal or inv:
                    break
                if nav_steps >= NAV_STEP_LIMIT:
                    nav_timeout = True
                    break

        w_diag = bank.diagnostics()["worker"]
        nav_safe = arrived_goal and not (collision or fall or invalid or nav_timeout)
        stand_ok = (
            entered_stand
            and stand_steps >= STAND_TARGET_STEPS
            and not (collision or fall or invalid)
        )
        return dict(
            seed=seed,
            arm=arm_name,
            nav_safe=nav_safe,
            full_chain_safe_12s=nav_safe and stand_ok,
            collision=collision,
            fall=fall,
            invalid=invalid,
            nav_timeout=nav_timeout,
            route_time_s=(
                round(arrived_step * DT, 2)
                if nav_safe and arrived_step is not None
                else None
            ),
            replan_count=planner.replan_count,
            invalidation_replans=planner.invalidation_replans,
            dynamic_yields=supervisor.dynamic_yield_count,
            dynamic_detours=supervisor.dynamic_detour_count,
            detour_aborts=supervisor.detour_abort_count,
            stalled_promotions=supervisor.stalled_promotion_count,
            pre_entry_holds=supervisor.pre_entry_hold_count,
            route_modes_history=list(planner.route_modes_history),
            planning_times_ms=list(planner.planning_times_ms),
            supervisor_times_ms=list(supervisor.supervisor_times_ms),
            worker_ms=worker_ms,
            field_ages_ms=field_ages_ms,
            goal_switch_count=max_gsw,
            goal_switch_blackout_steps=max_blk,
            goal_switch_swap_ms=list(w_diag["goal_switch_swap_ms"]),
        ), initial
    finally:
        actor.restore()
        restore_hooks()


def _aggregate_p5_arm(records: list[dict], arm_name: str) -> dict:
    plan_ms = [v for r in records for v in r["planning_times_ms"]]
    sup_ms = [v for r in records for v in r["supervisor_times_ms"]]
    work_ms = [v for r in records for v in r["worker_ms"]]
    age_ms = [v for r in records for v in r["field_ages_ms"]]
    swap_ms = [v for r in records for v in r["goal_switch_swap_ms"]]
    return dict(
        arm=arm_name,
        episodes=len(records),
        nav_safe=sum(r["nav_safe"] for r in records),
        full_chain_safe_12s=sum(r["full_chain_safe_12s"] for r in records),
        collision=sum(r["collision"] for r in records),
        fall=sum(r["fall"] for r in records),
        nav_timeout=sum(r["nav_timeout"] for r in records),
        route_time_s_median=_p50(
            [r["route_time_s"] for r in records if r["route_time_s"] is not None]
        ),
        planner_p50_ms=_p50(plan_ms),
        planner_p95_ms=_p95(plan_ms),
        supervisor_p50_ms=_p50(sup_ms),
        supervisor_p95_ms=_p95(sup_ms),
        worker_p50_ms=_p50(work_ms),
        worker_p95_ms=_p95(work_ms),
        field_age_p50_ms=_p50(age_ms),
        field_age_p95_ms=_p95(age_ms),
        goal_switch_count=sum(r["goal_switch_count"] for r in records),
        goal_switch_blackout_steps=sum(
            r["goal_switch_blackout_steps"] for r in records
        ),
        goal_switch_swap_p95_ms=_p95(swap_ms),
        dynamic_yield_episodes=sum(r["dynamic_yields"] > 0 for r in records),
        dynamic_detour_episodes=sum(r["dynamic_detours"] > 0 for r in records),
        detour_abort_episodes=sum(r["detour_aborts"] > 0 for r in records),
        stalled_promotion_episodes=sum(
            r["stalled_promotions"] > 0 for r in records
        ),
        pre_entry_hold_episodes=sum(r["pre_entry_holds"] > 0 for r in records),
        invalidation_replan_episodes=sum(
            r["invalidation_replans"] > 0 for r in records
        ),
        route_modes_sample=records[0]["route_modes_history"] if records else [],
    )


def _build_p5_summary(args, scenario_reports: list[dict]) -> dict:
    plan_p95s = [
        r["arms"]["online_unified_predicted"]["planner_p95_ms"]
        for r in scenario_reports
        if r["arms"]["online_unified_predicted"]["planner_p95_ms"] is not None
    ]
    sup_p95s = [
        r["arms"]["online_unified_predicted"]["supervisor_p95_ms"]
        for r in scenario_reports
        if r["arms"]["online_unified_predicted"]["supervisor_p95_ms"] is not None
    ]
    return dict(
        device=args.device,
        seeds_per_scenario=args.seeds,
        exact_initial_state_matched=True,
        nominal_conditions=True,
        stand_horizon_s=round(STAND_TARGET_STEPS * DT, 1),
        sensor=dict(
            source="lidar",
            max_range_m=LIDAR_MAX_RANGE_M,
            azimuth_count=128,
            elevation_count=32,
            update_period_s=UPDATE_PERIOD_S,
            max_field_age_s=MAX_FIELD_AGE_S,
            foot_radius_m=0.30,
        ),
        cat_checkpoint=str(args.cat_checkpoint),
        cat_checkpoint_sha256=CAT_EXPERT_SHA256,
        unitree_dir=str(args.unitree_dir),
        planner_max_p95_ms=max(plan_p95s) if plan_p95s else None,
        supervisor_max_p95_ms=max(sup_p95s) if sup_p95s else None,
        scenarios=scenario_reports,
    )


def _merge_p5_shards(args, n_scenarios: int) -> dict:
    reports = []
    meta_ref = None
    for idx in range(n_scenarios):
        shard_path = args.output / f"scenario_{idx}.json"
        if not shard_path.is_file():
            raise FileNotFoundError(f"Missing shard: {shard_path}")
        shard = json.loads(shard_path.read_text())
        if meta_ref is None:
            meta_ref = {
                k: shard[k]
                for k in (
                    "seeds_per_scenario",
                    "exact_initial_state_matched",
                    "cat_checkpoint_sha256",
                )
            }
        else:
            for k, val in meta_ref.items():
                if shard[k] != val:
                    raise ValueError(
                        f"Shard {idx} mismatch {k}: {shard[k]} != {val}"
                    )
        reports.extend(shard["scenarios"])
    first = json.loads((args.output / "scenario_0.json").read_text())
    args.seeds = int(meta_ref["seeds_per_scenario"])
    args.device = str(first["device"])
    args.cat_checkpoint = Path(first["cat_checkpoint"])
    args.unitree_dir = Path(first["unitree_dir"])
    payload = _build_p5_summary(args, reports)
    out = args.output / "summary.json"
    write_json(out, payload)
    print(f"Merged {n_scenarios} Stage 5 scenarios -> {out}")
    return payload


def run_eval(args) -> dict:
    scenarios = build_p5_scenarios()
    args.output.mkdir(parents=True, exist_ok=True)
    if args.merge_scenarios:
        return _merge_p5_shards(args, len(scenarios))
    assert sha256(args.cat_checkpoint) == CAT_EXPERT_SHA256
    if args.scenario_index is not None and not (
        0 <= args.scenario_index < len(scenarios)
    ):
        raise ValueError(f"Invalid --scenario-index: {args.scenario_index}")
    torch.set_num_threads(2)

    scenario_reports = []
    for idx, scenario in enumerate(scenarios):
        if args.scenario_index is not None and idx != args.scenario_index:
            continue
        cfg_path, settings, protocol, dyn_idx = _write_p5_scenario_config(
            args.benchmark_assets, args.output, scenario
        )
        arms_records: dict[str, list[dict]] = {
            arm: []
            for arm in (
                "online_static_only",
                "online_unified_instant",
                "online_unified_predicted",
            )
        }
        refs: list[dict | None] = [None] * args.seeds

        env, bank = _build_p5_env(
            cfg_path,
            settings,
            protocol,
            scenario,
            seed=args.seed + idx * 100,
            device=args.device,
        )
        try:
            cat_actor = _load_online_cat_actor(args.cat_checkpoint, env, args.device)
            unitree_factory = _make_unitree_factory(
                env, args.unitree_dir, args.seed + idx * 100
            )
            for arm_name in arms_records:
                for s_i in range(args.seeds):
                    ep_seed = args.eval_seed + idx * 100 + s_i
                    ep_t0 = time.monotonic()
                    rec, initial = _run_p5_episode(
                        env,
                        bank,
                        cat_actor,
                        unitree_factory,
                        scenario,
                        dyn_idx,
                        arm_name=arm_name,
                        seed=ep_seed,
                        reference_initial=refs[s_i],
                    )
                    if refs[s_i] is None:
                        refs[s_i] = initial
                    arms_records[arm_name].append(rec)
                    print(
                        f"[P5-ep] {scenario['id']} {arm_name} "
                        f"s={s_i + 1}/{args.seeds} "
                        f"nav={rec['nav_safe']} 12s={rec['full_chain_safe_12s']} "
                        f"col={rec['collision']} fal={rec['fall']} "
                        f"to={rec['nav_timeout']} hold={rec['pre_entry_holds']} "
                        f"prom={rec['stalled_promotions']} "
                        f"yld={rec['dynamic_yields']} "
                        f"wall={time.monotonic() - ep_t0:.1f}s",
                        flush=True,
                    )
        finally:
            env.close()
            bank.close()

        arms = {
            name: _aggregate_p5_arm(recs, name)
            for name, recs in arms_records.items()
        }
        scenario_reports.append(dict(scenario_id=scenario["id"], arms=arms))
        st = arms["online_static_only"]
        ins = arms["online_unified_instant"]
        pr = arms["online_unified_predicted"]
        print(
            f"[P5] {scenario['id']} "
            f"static={st['nav_safe']}/{args.seeds} "
            f"instant={ins['nav_safe']}/{args.seeds} "
            f"pred={pr['nav_safe']}/{args.seeds} "
            f"(12s={pr['full_chain_safe_12s']}, "
            f"blackout={pr['goal_switch_blackout_steps']}, "
            f"yield={pr['dynamic_yield_episodes']}, "
            f"hold={pr['pre_entry_hold_episodes']}, "
            f"prom={pr['stalled_promotion_episodes']}, "
            f"sup_p95={pr['supervisor_p95_ms']}ms)",
            flush=True,
        )

    payload = _build_p5_summary(args, scenario_reports)
    out_name = (
        f"scenario_{args.scenario_index}.json"
        if args.scenario_index is not None
        else "summary.json"
    )
    out = args.output / out_name
    write_json(out, payload)
    print(f"Wrote {out}")
    return payload


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--benchmark-assets",
        type=Path,
        default=CODE / "runs/g1-p2b-p4b-handoffs-20261203/assets",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=CODE / "runs/g1-p5-unified-online-20261210",
    )
    parser.add_argument(
        "--cat-checkpoint",
        type=Path,
        default=CODE / "runs/g1-p2a-hurdle-retrain-20261203-v2/train/model_80.pt",
    )
    parser.add_argument(
        "--unitree-dir",
        type=Path,
        default=CODE / "runs/g1-unitree-velocity-corridor-20261125/upstream",
    )
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--seeds", type=int, default=8)
    parser.add_argument("--seed", type=int, default=20261210)
    parser.add_argument("--eval-seed", type=int, default=95001)
    parser.add_argument("--scenario-index", type=int, default=None)
    parser.add_argument("--merge-scenarios", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    run_eval(args)


if __name__ == "__main__":
    main()
