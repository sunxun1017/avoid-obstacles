"""Paired closed-loop evaluation for RFWM Stage A vs FastLocalEikonal."""

# ruff: noqa: E402
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from tensordict import TensorDict

CODE = Path(__file__).resolve().parents[2]
for extra in (CODE / "src", CODE / "tools/experiments"):
    if str(extra) not in sys.path:
        sys.path.insert(0, str(extra))

from train_cat_curriculum import sha256, write_json
from train_p2a_hurdle_expert import (
    FLAGS,
    _load_policy_checked,
    _pass_case,
    build_split_env,
    prepare_split_assets,
)

from embodied_learning.data.field_scenes import load_scene_manifest
from embodied_learning.perception.fast_local_eikonal import (
    FastLocalEikonalConfig,
    FastLocalEikonalField,
    SlamDriftConfig,
    SlamDriftInjector,
)
from embodied_learning.perception.local_sensor_encoding import (
    compute_local_step_delta,
    encode_lidar_range_image,
)
from embodied_learning.perception.occupancy import OccupancyMapper
from embodied_learning.perception.rays import RayMeasurements
from embodied_learning.policies.field_world_model import (
    RecurrentFieldWorldModel,
    load_rfwm_config,
    pack_field_features,
    postprocess_predicted_field,
)
from embodied_learning.simulators.mjlab.cat_sensors import (
    CatSensorReader,
    OnlineSensorConfig,
)
from embodied_learning.tasks.cat_rfwm_adapter import (
    CatRFWMAdapter,
    RFWMAdapterConfig,
)
from embodied_learning.tasks.cat_risk_guidance import (
    blend_guidance,
    risk_weights,
)

SUPPORTED_ARMS = (
    "oracle_pf",
    "fast_local_eikonal",
    "single_frame_mlp",
    "gru_no_wm",
    "rfwm_stage_a",
)


def _root_yaw(env) -> torch.Tensor:
    from mjlab.utils.lab_api.math import matrix_from_quat

    robot = env.unwrapped.scene["robot"]
    site_idx = robot.site_names.index("imu_in_pelvis")
    pelvis_rot = matrix_from_quat(robot.data.site_pose_w[:, site_idx, 3:7])
    return torch.atan2(pelvis_rot[:, 1, 0], pelvis_rot[:, 0, 0])


def _root_pos_xyz(env) -> torch.Tensor:
    robot = env.unwrapped.scene["robot"]
    return robot.data.root_link_pos_w - env.unwrapped.scene.env_origins


def _rotate_to_yaw_frame(vectors: torch.Tensor, yaw: torch.Tensor) -> torch.Tensor:
    cos_y = torch.cos(yaw)[:, None]
    sin_y = torch.sin(yaw)[:, None]
    vx, vy, vz = vectors.unbind(-1)
    lx = cos_y * vx + sin_y * vy
    ly = -sin_y * vx + cos_y * vy
    return torch.stack((lx, ly, vz), dim=-1)


def _load_rfwm(ckpt_path: Path, device: str) -> RecurrentFieldWorldModel:
    saved = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    cfg = load_rfwm_config(saved["config"])
    model = RecurrentFieldWorldModel(cfg).to(device)
    model.load_state_dict(saved["model_state"])
    model.eval()
    return model


def _summarize_rows(cases: list[dict], rows: list[dict]) -> dict:
    by_layout = {}
    for case in cases:
        lrows = [r for r in rows if r["layout"] == case["id"]]
        n = len(lrows)
        by_layout[case["id"]] = {
            "family": case["family"],
            "n": n,
            "success": sum(r["success"] for r in lrows),
            "fall": sum(r["fall"] for r in lrows),
            "collision": sum(r["collision"] for r in lrows),
        }

    def _agg(pred) -> dict:
        sel = [r for r in rows if pred(r)]
        return {
            "n": len(sel),
            "success": sum(r["success"] for r in sel),
            "rate": round(sum(r["success"] for r in sel) / max(len(sel), 1), 4),
            "fall": sum(r["fall"] for r in sel),
            "collision": sum(r["collision"] for r in sel),
        }

    case_by_id = {c["id"]: c for c in cases}
    return {
        "overall": _agg(lambda _r: True),
        "three_bar": _agg(
            lambda r: (
                r["family"] == "bars" and len(case_by_id[r["layout"]]["boxes"]) == 3
            )
        ),
        "four_bar": _agg(
            lambda r: (
                r["family"] == "bars" and len(case_by_id[r["layout"]]["boxes"]) == 4
            )
        ),
        "anchor_flat": _agg(lambda r: r["family"] == "anchor_flat"),
        "anchor_roof": _agg(lambda r: r["family"] == "anchor_roof"),
        "by_layout": by_layout,
    }


def _paired_vs(rows: list[dict], ref_rows: list[dict]) -> dict:
    wins = sum(
        r["success"] and not b["success"]
        for r, b in zip(rows, ref_rows, strict=True)
    )
    losses = sum(
        not r["success"] and b["success"]
        for r, b in zip(rows, ref_rows, strict=True)
    )
    ties = len(rows) - wins - losses
    return {"wins": wins, "losses": losses, "ties": ties}


@torch.inference_mode()
def _evaluate_arm(
    env,
    cases: list[dict],
    teacher,
    reader: CatSensorReader,
    arm: str,
    *,
    count: int,
    eval_seed: int,
    goal_np: np.ndarray,
    reference_initial: dict | None,
    sensor_cfg: OnlineSensorConfig,
    local_grid_cfg: dict,
    rfwm_ckpt: Path | None,
    drift_cfg: SlamDriftConfig,
    scan_period_steps: int,
    blackout_interval: int,
    blackout_steps: int,
    device: str,
) -> tuple[dict, list[dict]]:
    total_envs = count * len(cases)
    dev = torch.device(device)
    torch.manual_seed(eval_seed)
    state = env.cat_state
    for i in range(len(cases)):
        ids = torch.arange(i * count, (i + 1) * count, device=dev)
        state.allowed = (i,)
        env.reset_slots(ids)
    env.unwrapped.sim.sense()
    state.allowed = tuple(range(len(cases)))
    state.push_interval.fill_(100000)
    obs = env.get_observations()
    data = env.unwrapped.sim.data
    initial = dict(
        qpos=data.qpos.detach().cpu().numpy().copy(),
        qvel=data.qvel.detach().cpu().numpy().copy(),
        phase=state.gait.phase.detach().cpu().numpy().copy(),
        scene_ids=state.scene_ids.detach().cpu().numpy().copy(),
        goals=state.goals.detach().cpu().numpy().copy(),
        actor_obs=obs["actor"].detach().cpu().numpy().copy(),
    )
    if reference_initial is not None:
        for key, val in initial.items():
            np.testing.assert_array_equal(
                val, reference_initial[key], err_msg=f"{arm}:{key}"
            )

    drift_inj = SlamDriftInjector(total_envs, dev, drift_cfg)
    adapter: CatRFWMAdapter | None = None
    local_eikonal: FastLocalEikonalField | None = None

    if arm in ("single_frame_mlp", "gru_no_wm", "rfwm_stage_a"):
        if rfwm_ckpt is None:
            raise ValueError(f"Missing checkpoint for arm {arm}.")
        rfwm = _load_rfwm(rfwm_ckpt, device)
        adapter = CatRFWMAdapter(
            rfwm,
            num_envs=total_envs,
            device=dev,
            config=RFWMAdapterConfig(
                max_sensor_age_steps=rfwm.config.max_sensor_age_steps,
                deterministic=True,
            ),
        )
    elif arm == "fast_local_eikonal":
        mapper = OccupancyMapper(
            num_envs=total_envs,
            shape=local_grid_cfg["shape"],
            voxel_size=local_grid_cfg["voxel_size"],
            origin=local_grid_cfg["origin"],
            device=dev,
            backend="warp" if dev.type == "cuda" else "torch",
        )
        local_eikonal = FastLocalEikonalField(
            mapper,
            config=FastLocalEikonalConfig(
                local_xy_cells=61,
                update_period=scan_period_steps * 0.02,
                max_age=max(0.3, scan_period_steps * 0.06),
                field_backend="cuda" if dev.type == "cuda" else "source",
                preprocess=True,
                foot_radius_m=0.30,
                source_interpolation="xyz_weights_v1",
            ),
        )

    prev_xy = _root_pos_xyz(env)[:, :2].clone()
    prev_yaw = _root_yaw(env).clone()
    prev_body_pos = state.last_positions.clone()
    has_prev = torch.zeros(total_envs, dtype=torch.bool, device=dev)
    active = np.ones(total_envs, dtype=bool)
    frames = []
    saved_step = None
    old_refresh = state.refresh

    def refresh(payload, controller, lengths, common):
        nonlocal saved_step
        fresh = state._last_common != common
        valid = active & (~state.initial).cpu().numpy() if fresh else None
        old_refresh(payload, controller, lengths, common)
        if fresh and valid.any():
            centers, radii, _ = payload["foot_cover"]
            heels = (centers[:, :, 0] - radii[None, :]).amin(dim=1)
            saved_step = dict(
                valid=valid.copy(),
                root=payload["root_position"].cpu().numpy().copy(),
                heels=heels.cpu().numpy().copy(),
                flags=torch.stack([state.saved_outcomes[k] for k in FLAGS], 1)
                .cpu()
                .numpy()
                .copy(),
            )

    state.refresh = refresh
    try:
        for step_idx in range(1000):
            state.push_interval.fill_(100000)
            saved_step = None
            curr_xyz = _root_pos_xyz(env)
            curr_xy = curr_xyz[:, :2]
            curr_yaw = _root_yaw(env)
            drift_inj.step(curr_xy)

            is_scan = (step_idx % scan_period_steps) == 0
            if (
                blackout_interval > 0
                and blackout_steps > 0
                and step_idx >= 20
                and ((step_idx - 20) % blackout_interval) < blackout_steps
            ):
                is_scan = False
            sensor_valid = (
                torch.from_numpy(active).to(dev)
                if is_scan
                else torch.zeros(total_envs, dtype=torch.bool, device=dev)
            )

            if adapter is not None:
                step_delta = compute_local_step_delta(
                    prev_xy, prev_yaw, curr_xy, curr_yaw
                )
                if not has_prev.all():
                    ident = torch.tensor(
                        [0.0, 0.0, 0.0, 1.0], dtype=torch.float32, device=dev
                    )
                    step_delta = torch.where(has_prev[:, None], step_delta, ident)
                corrupted_delta = drift_inj.corrupt_step_delta(step_delta)

                lidar_img = None
                if is_scan:
                    ranges, self_h, ground_h = reader.read_lidar_raw()
                    lidar_img = encode_lidar_range_image(
                        ranges,
                        self_hits=self_h,
                        ground_hits=ground_h,
                        max_range=sensor_cfg.max_range,
                    )
                actor_162, _ = adapter.step(
                    obs["actor"],
                    root_pos_xy=curr_xy,
                    root_yaw=curr_yaw,
                    goal_xy=state.goals[:, :2],
                    sensor_image=lidar_img,
                    sensor_valid=sensor_valid,
                    step_delta_override=corrupted_delta,
                )
                policy_obs = TensorDict(
                    {"actor": actor_162, "critic": obs["critic"]},
                    batch_size=[total_envs],
                )
            elif local_eikonal is not None:
                ts = step_idx * 0.02
                if is_scan:
                    world_rays = reader.read()
                    origins_w = env.unwrapped.scene.env_origins[:, None]
                    scene_rays = RayMeasurements(
                        world_rays.origins - origins_w,
                        world_rays.endpoints - origins_w,
                        world_rays.valid_mask,
                        world_rays.hit_mask,
                    )
                    drifted_rays = drift_inj.corrupt_rays(
                        scene_rays, robot_pos_xy=curr_xy
                    )
                    local_eikonal.update(
                        drifted_rays,
                        state.goals,
                        curr_xyz,
                        timestamp=ts,
                        capture_mask=sensor_valid,
                    )
                query_res = local_eikonal.sample(state.last_positions, timestamp=ts)
                raw_gf = query_res.sample.guidance
                raw_bf = query_res.sample.sdf_gradient
                raw_sdf = query_res.sample.sdf
                cmd = state.gait.last_command
                bf_norm = raw_bf / (raw_bf.norm(dim=-1, keepdim=True) + 1e-6)
                gf_norm = (
                    raw_gf
                    * (cmd[:, 0, None, None] > 0.5)
                    / (raw_gf.norm(dim=-1, keepdim=True) + 1e-6)
                )
                if state.risk_guidance is not None:
                    vel = torch.where(
                        has_prev[:, None, None],
                        (state.last_positions - prev_body_pos) / 0.02,
                        torch.zeros_like(state.last_positions),
                    )
                    horizon = state.risk_guidance["horizon_s"]
                    pred_res = local_eikonal.sample(
                        state.last_positions + horizon * vel, timestamp=ts
                    )
                    alpha = risk_weights(
                        raw_sdf,
                        raw_bf,
                        vel,
                        pred_res.sample.sdf,
                        state.risk_guidance,
                    )
                    gf_world = blend_guidance(
                        gf_norm,
                        cmd,
                        alpha,
                        state.risk_guidance,
                        walk_direction=(
                            state.gait.walk_vector if state.stop_transition else None
                        ),
                    )
                else:
                    gf_world = gf_norm
                gf_local = _rotate_to_yaw_frame(gf_world, curr_yaw)
                bf_local = _rotate_to_yaw_frame(bf_norm, curr_yaw)
                field_77 = postprocess_predicted_field(
                    pack_field_features(gf_local, bf_local, raw_sdf)
                )
                actor_162 = torch.cat((obs["actor"][:, :85], field_77), dim=-1)
                policy_obs = TensorDict(
                    {"actor": actor_162, "critic": obs["critic"]},
                    batch_size=[total_envs],
                )
            else:
                policy_obs = obs

            prev_xy = curr_xy.clone()
            prev_yaw = curr_yaw.clone()
            prev_body_pos = state.last_positions.clone()
            has_prev.fill_(True)

            obs, _, done, _ = env.step(teacher.predict(policy_obs))
            assert saved_step is not None
            frames.append(saved_step)
            goal = (
                np.linalg.norm(saved_step["root"][:, :2] - goal_np, axis=1) <= 0.10
            )
            ended = (
                goal
                | saved_step["flags"][:, :5].any(axis=1)
                | done.cpu().numpy().astype(bool)
            )
            active &= ~ended
            if not active.any():
                break
    finally:
        state.refresh = old_refresh

    valid_arr = np.stack([f["valid"] for f in frames])
    root_arr = np.stack([f["root"] for f in frames])
    heel_arr = np.stack([f["heels"] for f in frames])
    flags_arr = np.stack([f["flags"] for f in frames])

    rows = []
    for slot in range(total_envs):
        sid = int(initial["scene_ids"][slot])
        case = cases[sid]
        mask = valid_arr[:, slot]
        roots = root_arr[mask, slot]
        heels = heel_arr[mask, slot]
        flags = flags_arr[mask, slot]
        dist_to_goal = np.linalg.norm(roots[:, :2] - case["goal"], axis=1)
        hit_goal = dist_to_goal <= 0.10
        arrived = bool(hit_goal.any())
        end = int(np.flatnonzero(hit_goal)[0]) + 1 if arrived else len(roots)
        roots, heels, flags = roots[:end], heels[:end], flags[:end]
        collision = bool(flags[:, 1:4].any())
        fall = bool(flags[:, 0].any())
        invalid = bool(flags[:, 4].any())
        passed_all, _ = _pass_case(case, roots, heels)
        success = bool(arrived and passed_all and not (collision or fall or invalid))
        rows.append(
            dict(
                slot=slot,
                layout=case["id"],
                family=case["family"],
                success=success,
                arrived=arrived,
                collision=collision,
                fall=fall,
            )
        )
    return initial, rows


@torch.inference_mode()
def run_latency_benchmark(
    *,
    rfwm_ckpt: Path | None,
    local_grid_cfg: dict,
    device: str,
    repeats: int = 40,
) -> dict:
    """Measure pure decoupled inference latency without simulator overhead."""
    dev = torch.device(device)
    if dev.type != "cuda":
        return {"skipped": "requires CUDA device"}

    results: dict[str, dict[str, float]] = {}
    if rfwm_ckpt is not None:
        model = _load_rfwm(rfwm_ckpt, device)
        state = model.init_state(1, dev)
        proprio = torch.randn(1, 88, device=dev)
        delta = torch.randn(1, 4, device=dev)
        scan = torch.randn(1, 2, 32, 128, device=dev)
        age = torch.zeros(1, device=dev)
        v_true = torch.ones(1, dtype=torch.bool, device=dev)
        v_false = torch.zeros(1, dtype=torch.bool, device=dev)

        for _ in range(5):
            model.step(proprio, delta, scan, v_true, age, state)
            model.step(proprio, delta, None, v_false, age, state)
        torch.cuda.synchronize(dev)

        scan_ms: list[float] = []
        noscan_ms: list[float] = []
        for _ in range(repeats):
            t0 = time.perf_counter()
            model.step(proprio, delta, scan, v_true, age, state)
            torch.cuda.synchronize(dev)
            scan_ms.append((time.perf_counter() - t0) * 1000.0)

            t0 = time.perf_counter()
            model.step(proprio, delta, None, v_false, age, state)
            torch.cuda.synchronize(dev)
            noscan_ms.append((time.perf_counter() - t0) * 1000.0)

        mixed = [
            s if (i % 5 == 0) else n
            for i, (s, n) in enumerate(zip(scan_ms, noscan_ms, strict=True))
        ]
        results["rfwm"] = {
            "scan_p50_ms": round(float(np.percentile(scan_ms, 50)), 3),
            "scan_p95_ms": round(float(np.percentile(scan_ms, 95)), 3),
            "noscan_p50_ms": round(float(np.percentile(noscan_ms, 50)), 3),
            "noscan_p95_ms": round(float(np.percentile(noscan_ms, 95)), 3),
            "mixed_50hz_p50_ms": round(float(np.percentile(mixed, 50)), 3),
            "mixed_50hz_p95_ms": round(float(np.percentile(mixed, 95)), 3),
        }

    mapper = OccupancyMapper(
        num_envs=1,
        shape=local_grid_cfg["shape"],
        voxel_size=local_grid_cfg["voxel_size"],
        origin=local_grid_cfg["origin"],
        device=dev,
        backend="warp",
    )
    local_eik = FastLocalEikonalField(
        mapper,
        config=FastLocalEikonalConfig(
            local_xy_cells=61,
            update_period=0.1,
            max_age=0.3,
            field_backend="cuda",
            preprocess=True,
            foot_radius_m=0.30,
            source_interpolation="xyz_weights_v1",
        ),
    )
    origins = torch.tensor([[[0.0, 0.0, 0.5]]], device=dev)
    ends = torch.tensor([[[1.2, 0.0, 0.5]]], device=dev)
    mask = torch.ones(1, 1, dtype=torch.bool, device=dev)
    rays = RayMeasurements(origins, ends, mask, mask)
    goals = torch.tensor([[2.2, 0.0, 0.8]], device=dev)
    rpos = torch.tensor([[0.0, 0.0, 0.8]], device=dev)
    qpts = torch.zeros(1, 11, 3, device=dev)

    eik_ms: list[float] = []
    for step in range(repeats + 5):
        ts = step * 0.1
        t0 = time.perf_counter()
        local_eik.update(
            rays,
            goals + torch.tensor([[0.0, 0.04 * (step % 2), 0.0]], device=dev),
            rpos,
            timestamp=ts,
        )
        local_eik.sample(qpts, timestamp=ts)
        torch.cuda.synchronize(dev)
        if step >= 5:
            eik_ms.append((time.perf_counter() - t0) * 1000.0)
    results["fast_local_eikonal"] = {
        "build_query_p50_ms": round(float(np.percentile(eik_ms, 50)), 3),
        "build_query_p95_ms": round(float(np.percentile(eik_ms, 95)), 3),
    }
    return results


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--archive",
        type=Path,
        default=CODE / "runs/g1-cat-paired-routes-20261120",
    )
    parser.add_argument("--assets-root", type=Path, required=True)
    parser.add_argument(
        "--split", choices=("dev_v2", "blind", "blind_v2"), required=True
    )
    parser.add_argument("--teacher", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--arms",
        nargs="+",
        choices=SUPPORTED_ARMS,
        default=["oracle_pf", "fast_local_eikonal", "rfwm_stage_a"],
    )
    parser.add_argument("--ckpt-a1", type=Path, default=None)
    parser.add_argument("--ckpt-a2", type=Path, default=None)
    parser.add_argument("--ckpt-m1", type=Path, default=None)
    parser.add_argument("--eval-episodes", type=int, default=16)
    parser.add_argument("--eval-seed", type=int, default=20261250)
    parser.add_argument("--drift-pos", type=float, default=0.0)
    parser.add_argument("--drift-yaw", type=float, default=0.0)
    parser.add_argument("--drift-seed", type=int, default=12345)
    parser.add_argument("--scan-period-steps", type=int, default=5)
    parser.add_argument("--blackout-interval", type=int, default=0)
    parser.add_argument("--blackout-steps", type=int, default=0)
    parser.add_argument("--run-latency-bench", action="store_true")
    parser.add_argument("--device", default="cuda:0")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    t0 = time.perf_counter()
    root, cases = prepare_split_assets(args.archive, args.assets_root, args.split)
    total_envs = args.eval_episodes * len(cases)
    manifest = load_scene_manifest(root / "stages/9/config.json")
    first = manifest.scenes[0]
    local_grid_cfg = {
        "origin": tuple(first.origin),
        "shape": tuple(first.shape),
        "voxel_size": first.voxel_size,
    }
    sensor_cfg = OnlineSensorConfig(
        source="lidar", max_range=5.0, azimuth_count=128, elevation_count=32
    )
    env, protocol = build_split_env(
        root,
        cases,
        num_envs=total_envs,
        seed=args.eval_seed,
        training=False,
        device=args.device,
        aux_sensor=sensor_cfg,
    )
    ckpt_map = {
        "single_frame_mlp": args.ckpt_a1,
        "gru_no_wm": args.ckpt_a2,
        "rfwm_stage_a": args.ckpt_m1,
    }
    drift_cfg = SlamDriftConfig(
        pos_drift_per_m=args.drift_pos,
        yaw_drift_deg_per_m=args.drift_yaw,
        seed=args.drift_seed,
    )

    try:
        teacher = _load_policy_checked(args.teacher, env, protocol, args.device)
        reader = CatSensorReader(env.unwrapped, sensor_cfg)
        goal_np = np.array(
            [
                cases[i]["goal"]
                for i in range(len(cases))
                for _ in range(args.eval_episodes)
            ]
        )

        reference_initial = None
        arm_rows: dict[str, list[dict]] = {}
        arm_summaries: dict[str, dict] = {}
        for arm in args.arms:
            initial, rows = _evaluate_arm(
                env,
                cases,
                teacher,
                reader,
                arm,
                count=args.eval_episodes,
                eval_seed=args.eval_seed,
                goal_np=goal_np,
                reference_initial=reference_initial,
                sensor_cfg=sensor_cfg,
                local_grid_cfg=local_grid_cfg,
                rfwm_ckpt=ckpt_map.get(arm),
                drift_cfg=drift_cfg,
                scan_period_steps=args.scan_period_steps,
                blackout_interval=args.blackout_interval,
                blackout_steps=args.blackout_steps,
                device=args.device,
            )
            if reference_initial is None:
                reference_initial = initial
            arm_rows[arm] = rows
            arm_summaries[arm] = _summarize_rows(cases, rows)
            print(
                f"[eval] split={args.split} arm={arm} "
                f"overall={arm_summaries[arm]['overall']}",
                flush=True,
            )

        for arm in args.arms:
            if "oracle_pf" in arm_rows and arm != "oracle_pf":
                arm_summaries[arm]["vs_oracle_pf"] = _paired_vs(
                    arm_rows[arm], arm_rows["oracle_pf"]
                )
            if "fast_local_eikonal" in arm_rows and arm != "fast_local_eikonal":
                arm_summaries[arm]["vs_fast_local_eikonal"] = _paired_vs(
                    arm_rows[arm], arm_rows["fast_local_eikonal"]
                )

        latency = None
        if args.run_latency_bench:
            latency = run_latency_benchmark(
                rfwm_ckpt=args.ckpt_m1 or args.ckpt_a2 or args.ckpt_a1,
                local_grid_cfg=local_grid_cfg,
                device=args.device,
            )

        report = {
            "split": args.split,
            "eval_episodes_per_layout": args.eval_episodes,
            "total_episodes_per_arm": total_envs,
            "exact_initial_state_matched": True,
            "teacher_sha256": sha256(args.teacher),
            "stress_config": {
                "drift_pos_per_m": args.drift_pos,
                "drift_yaw_deg_per_m": args.drift_yaw,
                "scan_period_steps": args.scan_period_steps,
                "blackout_interval": args.blackout_interval,
                "blackout_steps": args.blackout_steps,
            },
            "arms": arm_summaries,
            "latency_benchmark": latency,
            "wall_s": round(time.perf_counter() - t0, 2),
        }
        write_json(args.output, report)
        print(json.dumps(report, indent=2), flush=True)
    finally:
        env.close()


if __name__ == "__main__":
    main()
