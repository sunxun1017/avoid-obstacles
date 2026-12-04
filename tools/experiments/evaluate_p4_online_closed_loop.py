"""Evaluate Stage 4 online closed-loop LiDAR mapping, replanning, and handoffs."""

import argparse
import copy
import json
import sys
import time
from math import atan2, inf
from pathlib import Path
from statistics import median

import numpy as np
import torch

CODE = Path(__file__).resolve().parents[2]
for extra in (CODE / "src", CODE / "tools/experiments"):
    if str(extra) not in sys.path:
        sys.path.insert(0, str(extra))

from train_cat_curriculum import sha256, write_json  # noqa: E402

from embodied_learning.data.field_scenes import load_scene_manifest  # noqa: E402
from embodied_learning.policies.cat_expert_handoff import (  # noqa: E402
    _MODE_CODES,
    ExpertMode,
    HandoffConfig,
    MultiExpertHandoffActor,
)
from embodied_learning.policies.cat_unitree_isaac import (  # noqa: E402
    IsaacLabG1Stand,
)
from embodied_learning.policies.field_policy import load_teacher  # noqa: E402
from embodied_learning.protocols.imitation import PolicyContract  # noqa: E402
from embodied_learning.simulators.mjlab.cat_online import (  # noqa: E402
    refresh_online_fields,
)
from embodied_learning.simulators.mjlab.cat_sensors import (  # noqa: E402
    OnlineSensorConfig,
)
from embodied_learning.simulators.mjlab.cat_traversal import (  # noqa: E402
    make_cat_env,
)
from embodied_learning.tasks.cat_corridor_avoidance import (  # noqa: E402
    compute_unitree_waypoint_command,
)
from embodied_learning.tasks.cat_hurdle import (  # noqa: E402
    apply_runtime_settings,
)
from embodied_learning.tasks.cat_online import CatOnlineFields  # noqa: E402
from embodied_learning.tasks.cat_online_planner import (  # noqa: E402
    OnlineStaticPlanner,
    OnlineStaticPlannerConfig,
)
from embodied_learning.tasks.cat_static_route_generator import (  # noqa: E402
    ExpertCalibrationProfile,
)

DT = 0.02
NAV_STEP_LIMIT = 1800
STAND_TARGET_STEPS = 600  # 12.0 s stationary indoor stand.
FINAL_QUIET_STEPS = 100
HEAD_RADIUS_M = 0.06
UPDATE_PERIOD_S = 0.12
MAX_FIELD_AGE_S = 0.60
LIDAR_MAX_RANGE_M = 3.5

GRID_ORIGIN = (-3.4, -3.4, -0.2)
GRID_SHAPE = (171, 171, 51)
VOXEL_SIZE = 0.04
STARTS = ((-2.8, -0.05, 0.8), (-2.8, 0.05, 0.8))
FINAL_GOAL = (2.8, 0.0, 0.8)

CAT_EXPERT_SHA256 = (
    "dd85b5d0307804e278aab6f09688e1740a150877df3e0fbe21ffff0d3d64152f"
)
UNITREE_POLICY_SHA = (
    "610c27e463a8f666aa50a06346678c00b4df3859f10b54bcc1f817c28251406f"
)
UNITREE_PARAMETERS_SHA = (
    "64b04c0596a7010f39f8ac6e9ec46dc750141063cdcf2d42c83ecc444e57bc63"
)
UNITREE_LIMITS = ((-0.5, 1.0), (-0.3, 0.3), (-0.2, 0.2))
FLAGS = (
    "fall",
    "physical_collision",
    "prohibited_contact",
    "collision",
    "invalid",
    "timeout",
    "success",
)
OFFLINE_ONLY_TASK_KEYS = (
    "posture_reward",
    "traversal_robustness",
    "standing_stability",
    "stop_transition",
)


def _box(
    name: str,
    kind: str,
    x: float,
    y: float,
    bottom: float,
    l_m: float,
    w_m: float,
    h_m: float,
) -> dict:
    return dict(
        name=name,
        kind=kind,
        center=[x, y, bottom + h_m / 2],
        size=[l_m, w_m, h_m],
    )


def build_p4_scenarios() -> list[dict]:
    """Construct the 3 online LiDAR scenarios for Stage 4 closed-loop eval."""
    s1_boxes = [
        _box("wall_s", "wall", -0.15, -1.16, 0.0, 3.30, 0.12, 1.6),
        _box("wall_n", "wall", -0.15, 1.16, 0.0, 3.30, 0.12, 1.6),
        # Dead-end at x=+1.35 (front +1.25 -> 4.05 m > 3.5 m unseen at start).
        _box("dead_end_wall", "wall", 1.35, 0.0, 0.0, 0.20, 2.20, 1.6),
        _box("block_left", "wall", -0.15, 2.30, 0.0, 3.30, 2.20, 1.6),
    ]
    s2_boxes = [
        _box("block_right", "wall", 0.0, -1.70, 0.0, 3.4, 1.20, 1.6),
        _box("wall_n", "wall", 0.0, 1.16, 0.0, 3.4, 0.12, 1.6),
        _box("bar_0", "bar", 0.0, 0.0, 0.0, 0.18, 2.20, 0.100),
        _box("block_left", "wall", 0.0, 2.30, 0.0, 3.4, 2.20, 1.6),
    ]
    s3_boxes = [
        _box("wall_s", "wall", -0.10, -1.16, 0.0, 2.8, 0.12, 1.6),
        _box("wall_n", "wall", -0.10, 1.16, 0.0, 2.8, 0.12, 1.6),
        # Occluded center block at x=+1.10 (front +1.00 -> 3.80 m > 3.5 m).
        _box("center_wall", "wall", 1.10, 0.0, 0.0, 0.20, 2.20, 1.6),
        _box("roof_left", "roof", 0.0, 2.26, 1.35, 1.30, 2.20, 0.14),
        _box("wall_left_out", "wall", -0.10, 3.36, 0.0, 2.8, 0.12, 1.6),
        _box("block_right", "wall", -0.10, -1.75, 0.0, 2.8, 1.30, 1.6),
    ]
    return [
        dict(
            id="s1_occluded_dead_end_detour",
            expect_invalidation_replan=True,
            boxes=s1_boxes,
        ),
        dict(
            id="s2_online_hurdle_crossing",
            expect_invalidation_replan=False,
            boxes=s2_boxes,
        ),
        dict(
            id="s3_occluded_mixed_multi_path",
            expect_invalidation_replan=True,
            boxes=s3_boxes,
        ),
    ]


def _write_scenario_config(
    benchmark_assets: Path, out_dir: Path, scenario: dict
) -> tuple[Path, dict, dict]:
    protocol = json.loads((benchmark_assets / "protocol.json").read_text())
    base_settings = json.loads(
        (benchmark_assets / "stages/9/config.json").read_text()
    )
    settings = copy.deepcopy(base_settings)
    for key in OFFLINE_ONLY_TASK_KEYS:
        settings["task"].pop(key, None)
    settings["scenes"] = [
        dict(
            id=scenario["id"],
            origin=list(GRID_ORIGIN),
            shape=list(GRID_SHAPE),
            voxel_size=VOXEL_SIZE,
            starts=[list(s) for s in STARTS],
            goals=[list(FINAL_GOAL)],
            boxes=[
                dict(
                    center=b["center"],
                    half_size=[s / 2 for s in b["size"]],
                )
                for b in scenario["boxes"]
            ],
        )
    ]
    cfg_dir = out_dir / "configs"
    cfg_dir.mkdir(parents=True, exist_ok=True)
    cfg_path = cfg_dir / f"{scenario['id']}.json"
    write_json(cfg_path, settings)
    return cfg_path, settings, protocol


def _build_online_env(
    cfg_path: Path,
    settings: dict,
    protocol: dict,
    scenario: dict,
    *,
    seed: int,
    device: str,
    double_buffer_goal_switch: bool,
):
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
        double_buffer_goal_switch=double_buffer_goal_switch,
        foot_radius_m=float(protocol["foot_radius_m"]),
        source_interpolation=protocol.get("source_interpolation", "legacy_xz"),
    )
    bank.start()
    try:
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


def _load_online_cat_actor(ckpt: Path, env, device: str):
    assert sha256(ckpt) == CAT_EXPERT_SHA256
    saved = torch.load(ckpt, map_location="cpu", weights_only=False)
    saved_contract = PolicyContract.from_dict(saved["field_contract"])
    perception = env.schema.get("online_perception", {})
    # Scene obstacle geoms alter native_model_identity(baseline); verify all
    # robot/action/observation schema keys match and sensorless id is present.
    match_keys = (
        "action_scale",
        "action_transform",
        "joint_names",
        "action_names",
        "obs_joint_names",
        "body_sites",
        "physics",
        "observation",
    )
    dims = (
        saved_contract.actor_dim,
        saved_contract.critic_dim,
        saved_contract.action_dim,
    )
    if (
        perception.get("version") != "cat_online_v1"
        or not perception.get("sensorless_model_identity")
        or dims != (162, 250, 12)
        or any(env.schema.get(k) != saved_contract.schema.get(k) for k in match_keys)
    ):
        raise ValueError("Online environment does not match locked CAT contract.")
    return load_teacher(ckpt, expected_contract=saved_contract, device=device)


class _BatchedOnnxSession:
    """Slice batch rows for static batch=1 ONNX runtime sessions."""

    def __init__(self, session) -> None:
        self._session = session

    def get_inputs(self):
        return self._session.get_inputs()

    def run(self, output_names, input_feed):
        name, arr = next(iter(input_feed.items()))
        if len(arr) == 1:
            return self._session.run(output_names, input_feed)
        outs = [
            self._session.run(output_names, {name: arr[i : i + 1]})[0]
            for i in range(len(arr))
        ]
        return [np.concatenate(outs, axis=0)]


def _make_unitree_factory(env, policy_dir: Path, seed: int):
    import onnxruntime as ort
    import yaml

    onnx_path = policy_dir / "policy.onnx"
    yaml_path = policy_dir / "deploy.yaml"
    assert sha256(onnx_path) == UNITREE_POLICY_SHA
    assert sha256(yaml_path) == UNITREE_PARAMETERS_SHA
    cfg = yaml.safe_load(yaml_path.read_text())
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 1
    session = _BatchedOnnxSession(
        ort.InferenceSession(
            str(onnx_path), sess_options=opts, providers=["CPUExecutionProvider"]
        )
    )
    return lambda: IsaacLabG1Stand(env, cfg, session, seed)


def _apply_nominal_physics(native, state) -> None:
    state.options["noise_level"] = 0.0
    state.push_interval.fill_(100000)
    ctrl = native.cat_controller
    ctrl.kp_scale.fill_(1.0)
    ctrl.kd_scale.fill_(1.0)
    ctrl.rfi_scale.zero_()


def _yaw_from_quat(q: tuple[float, float, float, float]) -> float:
    w, x, y, z = q
    return atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))


def _upright_head_clearance(boxes: list[dict], xy: tuple[float, float]) -> float:
    best = inf
    for b in boxes:
        if b["kind"] != "roof":
            continue
        bx, by, bz = b["center"]
        lx, ly, lz = b["size"]
        bottom = bz - lz / 2
        if (
            abs(xy[0] - bx) <= lx / 2 + HEAD_RADIUS_M
            and abs(xy[1] - by) <= ly / 2 + HEAD_RADIUS_M
        ):
            best = min(best, bottom)
    return best


def _install_final_goal_hooks(env):
    """Preserve task goal=0 distance checks when planner sets temp waypoints."""
    state = env.cat_state
    old_refresh = state.refresh
    old_record = state.record_goal
    final_xy = torch.tensor(
        FINAL_GOAL[:2], dtype=state.goals.dtype, device=env.device
    )
    final_distance = final_xy.new_full((env.num_envs,), float("inf"))
    step_flags: dict = {}

    def track_final_goal(_distance, safe):
        old_record(final_distance, safe)

    def refresh(payload, controller, lengths, common):
        root = payload["root_position"]
        fresh = state._last_common != common
        final_distance.copy_((root[:, :2] - final_xy).norm(dim=-1))
        old_refresh(payload, controller, lengths, common)
        if fresh:
            step_flags["latest"] = (
                torch.stack([state.saved_outcomes[k] for k in FLAGS], 1)
                .cpu()
                .numpy()
                .copy()
            )
            step_flags["goal_switch_count"] = int(
                state.bank.online.goal_switch_count[0]
            )
            step_flags["goal_switch_blackout_steps"] = int(
                state.bank.online.goal_switch_blackout_steps[0]
            )

    state.refresh = refresh
    state.record_goal = track_final_goal

    def restore() -> None:
        state.refresh = old_refresh
        state.record_goal = old_record

    return step_flags, restore


def _p50(vals: list[float]) -> float | None:
    return round(float(median(vals)), 2) if vals else None


def _p95(vals: list[float]) -> float | None:
    return round(float(np.percentile(vals, 95)), 2) if vals else None


@torch.inference_mode()
def _run_online_episode(
    env,
    bank: CatOnlineFields,
    cat_actor,
    unitree_factory,
    scenario: dict,
    *,
    arm_name: str,
    seed: int,
    reference_initial: dict | None,
) -> tuple[dict, dict]:
    state = env.cat_state
    native = env.unwrapped
    robot = native.scene["robot"].data
    use_planner = arm_name != "online_direct_cat"

    step_flags, restore_hooks = _install_final_goal_hooks(env)
    actor = (
        MultiExpertHandoffActor(
            env, cat_actor, unitree_factory, HandoffConfig(blend_steps=10)
        )
        if use_planner
        else None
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

    try:
        _apply_nominal_physics(native, state)
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
        ids = torch.arange(1, device=env.device)
        state.allowed = (0,)
        state.goals.copy_(
            state.goals.new_tensor([[FINAL_GOAL[0], FINAL_GOAL[1], FINAL_GOAL[2]]])
        )
        env.reset_slots(ids)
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

        if actor is not None:
            actor.unitree.rng.manual_seed(seed + 100_000_000)
            actor.initialize_episodes(ids, ExpertMode.UNITREE_WALK)
        _apply_nominal_physics(native, state)

        # Wait cleanly once for initial LiDAR scan + async CUDA JIT field build.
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

        mode = ExpertMode.UNITREE_WALK if use_planner else ExpertMode.CAT_TRAVERSAL
        h1_done = False
        h2_done = False
        obstacle_cleared = False
        obstacle_xmin_seen = None
        last_map_version = -1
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
        route_state = None
        target_xy = FINAL_GOAL[:2]
        max_gsw = 0
        max_blk = 0

        max_steps = NAV_STEP_LIMIT + (STAND_TARGET_STEPS if use_planner else 0) + 50
        for step in range(1, max_steps + 1):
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

            if bank.online.poll():
                pub = int(bank.online._published)
                if pub > seen_worker_pub and bank.online.last_update_seconds > 0:
                    worker_ms.append(bank.online.last_update_seconds * 1000.0)
                    seen_worker_pub = pub

            if actor is not None:
                if mode is ExpertMode.UNITREE_STAND:
                    target_xy = FINAL_GOAL[:2]
                    route_mode = (
                        route_state.candidate.mode
                        if route_state is not None
                        else "walk"
                    )
                    need_cat = (
                        route_state.candidate.expert == "cat_traversal_v2"
                        if route_state is not None
                        else False
                    )
                    span = (
                        route_state.obs_span
                        if route_state is not None
                        else None
                    )
                    at_final = True
                else:
                    map_ver = int(bank.online.versions[0])
                    committed = mode is ExpertMode.CAT_TRAVERSAL
                    wp_radius = 0.45 if committed else 0.25
                    if map_ver != last_map_version:
                        occ_pair = bank.latest_occupancy(0)
                        if occ_pair is not None:
                            route_state = planner.update(
                                occ_pair[0].cpu().numpy(),
                                (rx, ry),
                                now_s=step * DT,
                                committed=committed,
                                switch_radius_m=wp_radius,
                            )
                            last_map_version = map_ver
                    elif route_state is not None:
                        planner.advance_waypoint(
                            (rx, ry), switch_radius_m=wp_radius
                        )

                    if route_state is not None:
                        target_xy = route_state.current_waypoint
                        route_mode = route_state.candidate.mode
                        need_cat = (
                            route_state.candidate.expert == "cat_traversal_v2"
                        )
                        span = route_state.obs_span
                        at_final = route_state.at_final_goal
                    else:
                        target_xy = FINAL_GOAL[:2]
                        route_mode = "walk"
                        need_cat = False
                        span = None
                        at_final = True

                state.goals[0, 0] = target_xy[0]
                state.goals[0, 1] = target_xy[1]
                state.goals[0, 2] = FINAL_GOAL[2]

                cmds = torch.zeros((1, 3), device=env.device)
                target_mode = torch.tensor(
                    [_MODE_CODES[mode]], dtype=torch.int64, device=env.device
                )
                ramp_trigger = torch.zeros(1, dtype=torch.bool, device=env.device)

                if mode is ExpertMode.UNITREE_WALK:
                    vx, vy, wz = compute_unitree_waypoint_command(
                        (rx, ry), target_xy, yaw, 1.0, UNITREE_LIMITS
                    )
                    if step <= 25:
                        vx, vy, wz = 0.0, 0.0, 0.0
                    cmds[0] = cmds.new_tensor((vx, vy, wz))

                    if not h1_done and need_cat and span is not None:
                        obs_xmin, _, obs_y = span
                        obstacle_xmin_seen = obs_xmin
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
                        and int(actor.mixer.ramp_step[0])
                        >= actor.config.ramp_steps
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
                                (rx, ry), target_xy, yaw, 1.0, UNITREE_LIMITS
                            )
                            cmds[0] = cmds.new_tensor((vx, vy, wz))

                actor.set_commands(cmds)
                if ramp_trigger.any():
                    actor.start_ramp_brake(ramp_trigger, cmds)
                actor.set_modes(target_mode)
                actions = actor.predict(obs)
            else:
                actions = cat_actor.predict(obs)

            max_gsw = max(max_gsw, int(bank.online.goal_switch_count[0]))
            max_blk = max(max_blk, int(bank.online.goal_switch_blackout_steps[0]))
            step_flags.clear()
            obs, _, done, _ = env.step(actions)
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

            if actor is not None and need_cat and route_state is not None:
                if route_state.obs_span is not None:
                    _, obs_xmax, obs_y = route_state.obs_span
                    margin = 0.05 if route_mode == "cross" else 0.05
                    if arx > obs_xmax + margin and (
                        route_mode == "cross" or abs(ary - obs_y) < 1.10
                    ):
                        obstacle_cleared = True

            if mode is ExpertMode.UNITREE_STAND:
                stand_steps += 1
                if stand_steps >= STAND_TARGET_STEPS or col or fal or inv:
                    break
            else:
                nav_steps += 1
                if not use_planner and arrived_goal:
                    break
                if col or fal or inv or (not use_planner and bool(done[0])):
                    break
                if nav_steps >= NAV_STEP_LIMIT:
                    nav_timeout = True
                    break

        diag = bank.diagnostics()
        w_diag = diag["worker"]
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
            arrived_goal=arrived_goal,
            collision=collision,
            fall=fall,
            invalid=invalid,
            nav_timeout=nav_timeout,
            entered_stand=entered_stand if use_planner else None,
            stand_survived_12s=stand_ok if use_planner else None,
            full_chain_safe_12s=(nav_safe and stand_ok) if use_planner else None,
            route_time_s=(
                round(arrived_step * DT, 2)
                if nav_safe and arrived_step is not None
                else None
            ),
            replan_count=planner.replan_count if use_planner else 0,
            invalidation_replans=planner.invalidation_replans if use_planner else 0,
            route_modes_history=list(planner.route_modes_history),
            obstacle_xmin_seen=obstacle_xmin_seen,
            planning_times_ms=list(planner.planning_times_ms),
            worker_ms=worker_ms,
            field_ages_ms=field_ages_ms,
            goal_switch_count=max_gsw,
            goal_switch_blackout_steps=max_blk,
            goal_switch_swap_ms=list(w_diag["goal_switch_swap_ms"]),
        ), initial
    finally:
        if actor is not None:
            actor.restore()
        restore_hooks()


def _aggregate_arm(records: list[dict], arm_name: str) -> dict:
    use_planner = arm_name != "online_direct_cat"
    plan_ms = [v for r in records for v in r["planning_times_ms"]]
    work_ms = [v for r in records for v in r["worker_ms"]]
    age_ms = [v for r in records for v in r["field_ages_ms"]]
    swap_ms = [v for r in records for v in r["goal_switch_swap_ms"]]
    out = dict(
        arm=arm_name,
        episodes=len(records),
        nav_safe=sum(r["nav_safe"] for r in records),
        collision=sum(r["collision"] for r in records),
        fall=sum(r["fall"] for r in records),
        nav_timeout=sum(r["nav_timeout"] for r in records),
        route_time_s_median=_p50(
            [r["route_time_s"] for r in records if r["route_time_s"] is not None]
        ),
        worker_p50_ms=_p50(work_ms),
        worker_p95_ms=_p95(work_ms),
        field_age_p50_ms=_p50(age_ms),
        field_age_p95_ms=_p95(age_ms),
        goal_switch_count=sum(r["goal_switch_count"] for r in records),
        goal_switch_blackout_steps=sum(
            r["goal_switch_blackout_steps"] for r in records
        ),
        goal_switch_swap_p95_ms=_p95(swap_ms),
    )
    if use_planner:
        out.update(
            full_chain_safe_12s=sum(
                bool(r["full_chain_safe_12s"]) for r in records
            ),
            planner_p50_ms=_p50(plan_ms),
            planner_p95_ms=_p95(plan_ms),
            replan_count_median=_p50([r["replan_count"] for r in records]),
            invalidation_replan_episodes=sum(
                r["invalidation_replans"] > 0 for r in records
            ),
            route_modes_sample=records[0]["route_modes_history"]
            if records
            else [],
        )
    return out


def _build_summary_payload(
    args, scenario_reports: list[dict]
) -> dict:
    dbl_p95s = [
        r["arms"]["online_planned_double_buffer"]["planner_p95_ms"]
        for r in scenario_reports
        if r["arms"]["online_planned_double_buffer"]["planner_p95_ms"]
        is not None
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
        planner_max_p95_ms=max(dbl_p95s) if dbl_p95s else None,
        scenarios=scenario_reports,
    )


def _merge_scenario_outputs(args, n_scenarios: int) -> dict:
    scenario_reports = []
    meta_ref = None
    for idx in range(n_scenarios):
        shard_path = args.output / f"scenario_{idx}.json"
        if not shard_path.is_file():
            raise FileNotFoundError(f"Missing scenario shard: {shard_path}")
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
                        f"Shard {idx} mismatched {k}: {shard[k]} != {val}"
                    )
        scenario_reports.extend(shard["scenarios"])
    first = json.loads((args.output / "scenario_0.json").read_text())
    args.seeds = int(meta_ref["seeds_per_scenario"])
    args.device = str(first["device"])
    args.cat_checkpoint = Path(first["cat_checkpoint"])
    args.unitree_dir = Path(first["unitree_dir"])
    payload = _build_summary_payload(args, scenario_reports)
    out = args.output / "summary.json"
    write_json(out, payload)
    print(f"Merged {n_scenarios} scenarios -> {out}")
    return payload


def run_eval(args) -> dict:
    scenarios = build_p4_scenarios()
    args.output.mkdir(parents=True, exist_ok=True)
    if args.merge_scenarios:
        return _merge_scenario_outputs(args, len(scenarios))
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
        cfg_path, settings, protocol = _write_scenario_config(
            args.benchmark_assets, args.output, scenario
        )
        arms_records: dict[str, list[dict]] = {
            arm: []
            for arm in (
                "online_direct_cat",
                "online_planned_single_buffer",
                "online_planned_double_buffer",
            )
        }
        refs: list[dict | None] = [None] * args.seeds

        for arm_name, double_buf in (
            ("online_direct_cat", True),
            ("online_planned_single_buffer", False),
            ("online_planned_double_buffer", True),
        ):
            env, bank = _build_online_env(
                cfg_path,
                settings,
                protocol,
                scenario,
                seed=args.seed + idx * 100,
                device=args.device,
                double_buffer_goal_switch=double_buf,
            )
            try:
                cat_actor = _load_online_cat_actor(
                    args.cat_checkpoint, env, args.device
                )
                unitree_factory = _make_unitree_factory(
                    env, args.unitree_dir, args.seed + idx * 100
                )
                for s_i in range(args.seeds):
                    ep_seed = args.eval_seed + idx * 100 + s_i
                    rec, initial = _run_online_episode(
                        env,
                        bank,
                        cat_actor,
                        unitree_factory,
                        scenario,
                        arm_name=arm_name,
                        seed=ep_seed,
                        reference_initial=refs[s_i],
                    )
                    if refs[s_i] is None:
                        refs[s_i] = initial
                    arms_records[arm_name].append(rec)
            finally:
                env.close()
                bank.close()

        arms = {
            name: _aggregate_arm(recs, name) for name, recs in arms_records.items()
        }
        scenario_reports.append(
            dict(
                scenario_id=scenario["id"],
                expect_invalidation_replan=scenario["expect_invalidation_replan"],
                arms=arms,
            )
        )
        dbl = arms["online_planned_double_buffer"]
        dc = arms["online_direct_cat"]
        sb = arms["online_planned_single_buffer"]
        print(
            f"[P4] {scenario['id']} "
            f"direct={dc['nav_safe']}/{args.seeds} "
            f"single={sb['nav_safe']}/{args.seeds} "
            f"(blackout={sb['goal_switch_blackout_steps']}) "
            f"dbl={dbl['nav_safe']}/{args.seeds} "
            f"(12s={dbl['full_chain_safe_12s']}, "
            f"blackout={dbl['goal_switch_blackout_steps']}, "
            f"inv={dbl['invalidation_replan_episodes']}, "
            f"p95={dbl['planner_p95_ms']}ms)",
            flush=True,
        )

    payload = _build_summary_payload(args, scenario_reports)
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
        default=CODE / "runs/g1-p4-online-closed-loop-20261204",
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
    parser.add_argument("--seed", type=int, default=20261204)
    parser.add_argument("--eval-seed", type=int, default=94001)
    parser.add_argument("--scenario-index", type=int, default=None)
    parser.add_argument("--merge-scenarios", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    run_eval(args)


if __name__ == "__main__":
    main()
