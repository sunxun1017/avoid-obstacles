"""Visualize Stage 5 unified online closed-loop LiDAR navigation."""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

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
    NAV_STEP_LIMIT,
    STAND_TARGET_STEPS,
    UNITREE_LIMITS,
    VOXEL_SIZE,
    _apply_nominal_physics,
    _install_final_goal_hooks,
    _load_online_cat_actor,
    _make_unitree_factory,
    _upright_head_clearance,
    _yaw_from_quat,
)
from evaluate_p5_unified_online import (  # noqa: E402
    DynamicFixtureMotion,
    _build_p5_env,
    _live_lidar_hits,
    _write_p5_scenario_config,
    build_p5_scenarios,
)
from train_cat_curriculum import sha256  # noqa: E402

from embodied_learning.policies.cat_expert_handoff import (  # noqa: E402
    _MODE_CODES,
    ExpertMode,
    HandoffConfig,
    MultiExpertHandoffActor,
)
from embodied_learning.simulators.mjlab.cat_online import (  # noqa: E402
    refresh_online_fields,
)
from embodied_learning.tasks.cat_corridor_avoidance import (  # noqa: E402
    compute_unitree_waypoint_command,
)
from embodied_learning.tasks.cat_high_level_planner import Motion  # noqa: E402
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


def _supervisor_config(arm_name: str) -> UnifiedSupervisorConfig:
    if arm_name == "online_static_only":
        return UnifiedSupervisorConfig(dynamic_enabled=False)
    if arm_name == "online_unified_instant":
        return UnifiedSupervisorConfig(dynamic_enabled=True, estimate_velocity=False)
    return UnifiedSupervisorConfig(dynamic_enabled=True, estimate_velocity=True)


def _sync_mjdata(env, mj_model: mujoco.MjModel, mj_data: mujoco.MjData) -> None:
    sim_data = env.unwrapped.sim.data
    if mj_model.nq > 0:
        mj_data.qpos[:] = sim_data.qpos[0].cpu().numpy()
        mj_data.qvel[:] = sim_data.qvel[0].cpu().numpy()
    if mj_model.nu > 0:
        mj_data.ctrl[:] = sim_data.ctrl[0].cpu().numpy()
    if mj_model.nmocap > 0:
        mj_data.mocap_pos[:] = sim_data.mocap_pos[0].cpu().numpy()
        mj_data.mocap_quat[:] = sim_data.mocap_quat[0].cpu().numpy()
    mj_data.xfrc_applied[:] = sim_data.xfrc_applied[0].cpu().numpy()
    mujoco.mj_forward(mj_model, mj_data)


def _setup_display(env, viewer_kind: str, port: int):
    if viewer_kind in ("none", "video", "replay"):
        return None, None
    env.cfg.viewer.distance = 4.2
    env.cfg.viewer.elevation = -24.0
    env.cfg.viewer.azimuth = 125.0
    from mjlab.viewer import NativeMujocoViewer, ViserPlayViewer

    def _dummy_policy(_obs):
        return torch.zeros(env.num_envs, 12, device=env.device)

    if viewer_kind == "viser":
        import viser

        server = viser.ViserServer(host="127.0.0.1", port=port)
        display = ViserPlayViewer(env, _dummy_policy, viser_server=server)
        display.setup()
        print(f"[VIS] Viser viewer running at http://127.0.0.1:{port}", flush=True)
        return display, server

    display = NativeMujocoViewer(env, _dummy_policy)
    display.setup()
    print("[VIS] MuJoCo native viewer launched (Space=pause, [=slower, ]=faster)")
    return display, None


def _save_trajectory(
    traj_path: Path,
    mj_model: mujoco.MjModel,
    qpos_seq: list[np.ndarray],
    mocap_pos_seq: list[np.ndarray],
    mocap_quat_seq: list[np.ndarray],
) -> Path:
    traj_path.parent.mkdir(parents=True, exist_ok=True)
    mjb_path = traj_path.with_suffix(".mjb")
    mujoco.mj_saveModel(mj_model, str(mjb_path))
    np.savez_compressed(
        traj_path,
        qpos=np.asarray(qpos_seq, dtype=np.float32),
        mocap_pos=np.asarray(mocap_pos_seq, dtype=np.float32),
        mocap_quat=np.asarray(mocap_quat_seq, dtype=np.float32),
    )
    print(f"[VIS] Saved trajectory -> {traj_path} (+ {mjb_path.name})", flush=True)
    return mjb_path


def _replay_trajectory(
    mj_model: mujoco.MjModel,
    qpos_arr: np.ndarray,
    mocap_pos_arr: np.ndarray,
    mocap_quat_arr: np.ndarray,
    *,
    speed: float,
    hold_on_finish: bool,
) -> None:
    import mujoco.viewer

    n_frames = len(qpos_arr)
    if n_frames == 0:
        print("[VIS] Empty trajectory; nothing to replay.", flush=True)
        return

    mj_data = mujoco.MjData(mj_model)
    state = {
        "paused": False,
        "speed": speed if speed > 0 else 2.0,
        "sim_t": 0.0,
        "last_wall": time.monotonic(),
    }

    def _on_key(keycode: int) -> None:
        if keycode == 32:
            state["paused"] = not state["paused"]
            state["last_wall"] = time.monotonic()
        elif keycode in (93, 61):
            state["speed"] = min(16.0, state["speed"] * 1.5)
            print(f"[VIS] Replay speed = {state['speed']:.2f}x", flush=True)
        elif keycode in (91, 45):
            state["speed"] = max(0.125, state["speed"] / 1.5)
            print(f"[VIS] Replay speed = {state['speed']:.2f}x", flush=True)
        elif keycode in (259, 82):
            state["sim_t"] = 0.0
            state["last_wall"] = time.monotonic()
            print("[VIS] Replay restarted from t=0", flush=True)

    print(
        f"[VIS] Launching 60fps replay ({n_frames} frames = "
        f"{n_frames * DT:.1f}s sim) at {state['speed']:.2f}x | "
        "Space=pause, [/]=speed, R/Backspace=restart",
        flush=True,
    )
    with mujoco.viewer.launch_passive(
        mj_model,
        mj_data,
        key_callback=_on_key,
        show_left_ui=False,
        show_right_ui=False,
    ) as viewer:
        try:
            body_id = mj_model.body("torso_link").id
            viewer.cam.type = mujoco.mjtCamera.mjCAMERA_TRACKING
            viewer.cam.trackbodyid = body_id
        except KeyError:
            viewer.cam.type = mujoco.mjtCamera.mjCAMERA_FREE
            viewer.cam.lookat[:] = [
                float(qpos_arr[0, 0]),
                float(qpos_arr[0, 1]),
                0.75,
            ]
        viewer.cam.distance = 4.2
        viewer.cam.elevation = -24.0
        viewer.cam.azimuth = 125.0

        total_t = (n_frames - 1) * DT
        while viewer.is_running():
            now = time.monotonic()
            dt_wall = min(now - state["last_wall"], 0.1)
            state["last_wall"] = now
            if not state["paused"]:
                state["sim_t"] += dt_wall * state["speed"]
                if state["sim_t"] >= total_t:
                    if hold_on_finish:
                        state["sim_t"] = total_t
                        state["paused"] = True
                        print(
                            "[VIS] Replay finished (press R/Backspace to replay, "
                            "close window to exit).",
                            flush=True,
                        )
                    else:
                        break
            idx = min(n_frames - 1, max(0, int(state["sim_t"] / DT)))
            mj_data.qpos[:] = qpos_arr[idx]
            if mj_model.nmocap > 0 and len(mocap_pos_arr) == n_frames:
                mj_data.mocap_pos[:] = mocap_pos_arr[idx]
                mj_data.mocap_quat[:] = mocap_quat_arr[idx]
            mujoco.mj_forward(mj_model, mj_data)
            viewer.sync()
            time.sleep(1.0 / 60.0)


def _run_visual_episode(args) -> dict:
    scenarios = build_p5_scenarios()
    if not (0 <= args.scenario_index < len(scenarios)):
        raise ValueError(f"Invalid --scenario-index: {args.scenario_index}")
    scenario = scenarios[args.scenario_index]
    assert sha256(args.cat_checkpoint) == CAT_EXPERT_SHA256

    args.output.mkdir(parents=True, exist_ok=True)
    cfg_path, settings, protocol, dyn_idx = _write_p5_scenario_config(
        args.benchmark_assets, args.output, scenario
    )
    eval_seed = (
        args.eval_seed
        if args.eval_seed is not None
        else 95001 + args.scenario_index * 100
    )
    env, bank = _build_p5_env(
        cfg_path,
        settings,
        protocol,
        scenario,
        seed=args.env_seed + args.scenario_index * 100,
        device=args.device,
    )
    display = None
    server = None
    writer = None
    renderer = None
    try:
        cat_actor = _load_online_cat_actor(args.cat_checkpoint, env, args.device)
        unitree_factory = _make_unitree_factory(
            env, args.unitree_dir, args.env_seed + args.scenario_index * 100
        )
        state = env.cat_state
        native = env.unwrapped
        robot = native.scene["robot"].data
        dyn_entity = native.scene[f"obstacle_0_{dyn_idx}"]
        dyn_motion: DynamicFixtureMotion = scenario["dynamic"]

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
        supervisor = UnifiedOnlineSupervisor(
            planner, config=_supervisor_config(args.arm)
        )
        step_flags, restore_hooks = _install_final_goal_hooks(env)
        actor = MultiExpertHandoffActor(
            env, cat_actor, unitree_factory, HandoffConfig(blend_steps=10)
        )

        try:
            _apply_nominal_physics(native, state)
            torch.manual_seed(eval_seed)
            if torch.cuda.is_available():
                torch.cuda.manual_seed_all(eval_seed)
            ids = torch.arange(1, device=env.device)
            state.allowed = (0,)
            state.goals.copy_(state.goals.new_tensor([[*FINAL_GOAL]]))
            env.reset_slots(ids)
            hidden = state.goals.new_tensor(
                [(dyn_motion.x_m, 0.0, -100.0, 1, 0, 0, 0)]
            )
            hidden[:, :3] += native.scene.env_origins
            dyn_entity.write_mocap_pose_to_sim(hidden, env_ids=ids)

            actor.unitree.rng.manual_seed(eval_seed + 100_000_000)
            actor.initialize_episodes(ids, ExpertMode.UNITREE_WALK)
            _apply_nominal_physics(native, state)

            refresh_online_fields(native)
            deadline = time.monotonic() + 10.0
            while int(bank.online.versions[0]) < 1:
                bank.online.poll()
                if time.monotonic() >= deadline:
                    raise RuntimeError("Initial async field timeout")
                time.sleep(0.01)
            bank.timestamp = time.monotonic()
            state._key = None
            state._last_common = None
            obs = native.observation_manager.compute()

            display, server = _setup_display(env, args.viewer, args.port)
            if display is not None:
                display.sync_env_to_viewer()

            mj_model = native.sim.mj_model
            mj_data = None
            cam = None
            video_stride = max(
                1, round(2.0 * (args.speed if args.speed > 0 else 1.0))
            )
            render_every = max(1, int(args.render_every))
            record_traj = args.viewer == "replay" or args.save_traj is not None
            qpos_seq: list[np.ndarray] = []
            mocap_pos_seq: list[np.ndarray] = []
            mocap_quat_seq: list[np.ndarray] = []
            if args.viewer == "video":
                import imageio

                args.video.parent.mkdir(parents=True, exist_ok=True)
                renderer = mujoco.Renderer(mj_model, height=720, width=1280)
                mj_data = mujoco.MjData(mj_model)
                cam = mujoco.MjvCamera()
                cam.type = mujoco.mjtCamera.mjCAMERA_FREE
                cam.distance = 4.2
                cam.elevation = -24.0
                cam.azimuth = 125.0
                writer = imageio.get_writer(str(args.video), fps=25)

            mode = ExpertMode.UNITREE_WALK
            h1_done = False
            h2_done = False
            obstacle_cleared = False
            last_map_version = -1
            last_occ_np: np.ndarray | None = None
            last_known_np: np.ndarray | None = None
            route_state = None
            decision: UnifiedDecision | None = None

            arrived_goal = False
            entered_stand = False
            stand_dwell = 0
            stand_steps = 0
            collision = False
            fall = False
            invalid = False
            nav_timeout = False
            nav_steps = 0

            prev_log_state: tuple[str, str, str, bool] | None = None
            max_steps = (
                args.max_steps
                if args.max_steps is not None
                else NAV_STEP_LIMIT + STAND_TARGET_STEPS + 50
            )
            print(
                f"[VIS] Start {scenario['id']} | arm={args.arm} "
                f"| eval_seed={eval_seed}",
                flush=True,
            )

            for step in range(1, max_steps + 1):
                if display is not None:
                    display._process_actions()
                    if not display.is_running():
                        break
                    while display._is_paused and display.is_running():
                        display._process_actions()
                        display.sync_env_to_viewer()
                        time.sleep(0.02)
                    if not display.is_running():
                        break

                t_step0 = time.monotonic()
                if step == dyn_motion.appearance_step or (
                    step > dyn_motion.appearance_step
                    and dyn_motion.speed_y_m_s != 0.0
                ):
                    pose = state.goals.new_tensor(
                        [(*dyn_motion.pose(step), 1, 0, 0, 0)]
                    )
                    pose[:, :3] += native.scene.env_origins
                    dyn_entity.write_mocap_pose_to_sim(pose, env_ids=ids)

                _apply_nominal_physics(native, state)
                native.episode_length_buf.clamp_(max=900)
                roots = (
                    (robot.root_link_pos_w - native.scene.env_origins).cpu().numpy()
                )
                quats = robot.root_link_quat_w.cpu().numpy()
                lin = float(robot.root_link_lin_vel_w.norm(dim=-1).item())
                ang = float(robot.root_link_ang_vel_b.norm(dim=-1).item())
                left_g = bool(
                    native.scene["cat_left_ground"].data.found.any().item()
                )
                right_g = bool(
                    native.scene["cat_right_ground"].data.found.any().item()
                )
                double_sup = left_g and right_g
                rx, ry = float(roots[0, 0]), float(roots[0, 1])
                yaw = _yaw_from_quat(tuple(quats[0].tolist()))
                dist_goal = float(np.hypot(rx - FINAL_GOAL[0], ry - FINAL_GOAL[1]))
                now_s = step * DT
                bank.online.poll()

                if mode is ExpertMode.UNITREE_STAND:
                    field_goal_xy = FINAL_GOAL[:2]
                    walk_target_xy = FINAL_GOAL[:2]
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

                    if (
                        step % 5 == 0 or decision is None
                    ) and last_occ_np is not None:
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
                        route_state.candidate.mode
                        if route_state is not None
                        else "walk"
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

                cur_log_state = (
                    mode.name,
                    route_mode,
                    supervisor.motion.name,
                    bool(decision.detour_active) if decision is not None else False,
                )
                if cur_log_state != prev_log_state:
                    print(
                        f"[t={now_s:5.2f}s pos=({rx:+.2f},{ry:+.2f})] "
                        f"expert={mode.name} route={route_mode} "
                        f"sup={supervisor.motion.name} "
                        f"detour={cur_log_state[3]} allow_cat={allow_cat}",
                        flush=True,
                    )
                    prev_log_state = cur_log_state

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
                    if (
                        not h1_done
                        and need_cat
                        and span is not None
                        and not allow_cat
                    ):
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
                        print(
                            f"[t={now_s:5.2f}s] Arrived at final goal!",
                            flush=True,
                        )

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

                step_flags.clear()
                obs, _, _done, _ = env.step(actions)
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

                after = (
                    (robot.root_link_pos_w - native.scene.env_origins).cpu().numpy()
                )
                arx, ary = float(after[0, 0]), float(after[0, 1])
                adist = float(np.hypot(arx - FINAL_GOAL[0], ary - FINAL_GOAL[1]))
                if (suc or adist <= 0.45) and not arrived_goal:
                    arrived_goal = True
                    print(f"[t={now_s:5.2f}s] Arrived at final goal!", flush=True)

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

                if record_traj:
                    sim_data = native.sim.data
                    qpos_seq.append(sim_data.qpos[0].cpu().numpy().copy())
                    if mj_model.nmocap > 0:
                        mocap_pos_seq.append(
                            sim_data.mocap_pos[0].cpu().numpy().copy()
                        )
                        mocap_quat_seq.append(
                            sim_data.mocap_quat[0].cpu().numpy().copy()
                        )

                if display is not None and step % render_every == 0:
                    display.sync_env_to_viewer()
                if (
                    writer is not None
                    and renderer is not None
                    and mj_data is not None
                    and cam is not None
                    and step % video_stride == 0
                ):
                    _sync_mjdata(env, mj_model, mj_data)
                    cam.lookat[:] = [arx, ary, 0.75]
                    renderer.update_scene(mj_data, camera=cam)
                    writer.append_data(renderer.render())

                if display is not None and args.speed > 0:
                    mult = max(
                        float(args.speed) * float(display._time_multiplier), 0.05
                    )
                    rem = (DT / mult) - (time.monotonic() - t_step0)
                    if rem > 0:
                        time.sleep(rem)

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

            nav_safe = arrived_goal and not (
                collision or fall or invalid or nav_timeout
            )
            stand_ok = (
                entered_stand
                and stand_steps >= STAND_TARGET_STEPS
                and not (collision or fall or invalid)
            )
            summary = dict(
                scenario=scenario["id"],
                arm=args.arm,
                eval_seed=eval_seed,
                nav_safe=nav_safe,
                full_chain_safe_12s=nav_safe and stand_ok,
                collision=collision,
                fall=fall,
                nav_timeout=nav_timeout,
                stand_s=round(stand_steps * DT, 2),
                route_modes_history=list(planner.route_modes_history),
                dynamic_yields=supervisor.dynamic_yield_count,
                stalled_promotions=supervisor.stalled_promotion_count,
                pre_entry_holds=supervisor.pre_entry_hold_count,
            )
            print(f"[VIS] Done: {summary}", flush=True)
            if args.save_traj is not None and qpos_seq:
                _save_trajectory(
                    args.save_traj,
                    mj_model,
                    qpos_seq,
                    mocap_pos_seq,
                    mocap_quat_seq,
                )
            if args.viewer == "replay" and qpos_seq:
                _replay_trajectory(
                    mj_model,
                    np.asarray(qpos_seq, dtype=np.float32),
                    np.asarray(mocap_pos_seq, dtype=np.float32),
                    np.asarray(mocap_quat_seq, dtype=np.float32),
                    speed=args.speed,
                    hold_on_finish=args.hold_on_finish,
                )
            elif display is not None and args.hold_on_finish:
                print(
                    "[VIS] Episode finished. Close the viewer window to exit.",
                    flush=True,
                )
                while display.is_running():
                    display._process_actions()
                    display.sync_env_to_viewer()
                    time.sleep(0.05)
            return summary
        finally:
            actor.restore()
            restore_hooks()
    finally:
        if writer is not None:
            writer.close()
        if renderer is not None:
            renderer.close()
        if display is not None:
            display.close()
        if server is not None:
            server.stop()
        env.close()
        bank.close()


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
        default=CODE / "runs/g1-p5-local-vis",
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
    parser.add_argument("--scenario-index", type=int, default=2)
    parser.add_argument(
        "--arm",
        choices=(
            "online_static_only",
            "online_unified_instant",
            "online_unified_predicted",
        ),
        default="online_unified_predicted",
    )
    parser.add_argument("--env-seed", type=int, default=20261210)
    parser.add_argument("--eval-seed", type=int, default=None)
    parser.add_argument("--max-steps", type=int, default=None)
    parser.add_argument(
        "--viewer",
        choices=("native", "viser", "replay", "video", "none"),
        default="native",
    )
    parser.add_argument(
        "--speed",
        type=float,
        default=0.0,
        help="Playback speed multiplier (0=unthrottled; replay defaults to 2.0).",
    )
    parser.add_argument("--render-every", type=int, default=6)
    parser.add_argument("--save-traj", type=Path, default=None)
    parser.add_argument("--replay-traj", type=Path, default=None)
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument(
        "--video",
        type=Path,
        default=CODE / "runs/g1-p5-local-vis/p5_demo.mp4",
    )
    parser.add_argument(
        "--hold-on-finish",
        action=argparse.BooleanOptionalAction,
        default=True,
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.replay_traj is not None:
        mjb_path = args.replay_traj.with_suffix(".mjb")
        mj_model = mujoco.MjModel.from_binary_path(str(mjb_path))
        data = np.load(args.replay_traj)
        _replay_trajectory(
            mj_model,
            data["qpos"],
            data["mocap_pos"],
            data["mocap_quat"],
            speed=args.speed,
            hold_on_finish=args.hold_on_finish,
        )
        return
    _run_visual_episode(args)


if __name__ == "__main__":
    main()
