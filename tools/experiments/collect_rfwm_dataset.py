"""Collect sparse-scan sequence datasets for RFWM Stage A & DAgger rounds."""

# ruff: noqa: E402
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

import torch
from tensordict import TensorDict

CODE = Path(__file__).resolve().parents[2]
for extra in (CODE / "src", CODE / "tools/experiments"):
    if str(extra) not in sys.path:
        sys.path.insert(0, str(extra))

from train_cat_curriculum import sha256, write_json
from train_p2a_hurdle_expert import (
    _load_policy_checked,
    build_split_env,
    prepare_split_assets,
)
from train_rfwm_stage_a import atomic_torch_save

from embodied_learning.perception.local_sensor_encoding import (
    compute_local_goal_features,
    compute_local_step_delta,
    encode_lidar_range_image,
)
from embodied_learning.policies.field_world_model import (
    DEFAULT_MAX_SENSOR_AGE_STEPS,
    RecurrentFieldWorldModel,
    load_rfwm_config,
)
from embodied_learning.simulators.mjlab.cat_sensors import (
    CatSensorReader,
    OnlineSensorConfig,
)
from embodied_learning.tasks.cat_rfwm_adapter import (
    CatRFWMAdapter,
    RFWMAdapterConfig,
)


def _git_sha() -> str:
    try:
        return (
            subprocess.check_output(
                ["git", "-C", str(CODE), "rev-parse", "--short", "HEAD"],
                stderr=subprocess.DEVNULL,
            )
            .decode()
            .strip()
        )
    except Exception:
        return "unknown"


def _root_yaw(env) -> torch.Tensor:
    from mjlab.utils.lab_api.math import matrix_from_quat

    robot = env.unwrapped.scene["robot"]
    site_idx = robot.site_names.index("imu_in_pelvis")
    pelvis_rot = matrix_from_quat(robot.data.site_pose_w[:, site_idx, 3:7])
    return torch.atan2(pelvis_rot[:, 1, 0], pelvis_rot[:, 0, 0])


def _root_pos_xy(env) -> torch.Tensor:
    robot = env.unwrapped.scene["robot"]
    return (robot.data.root_link_pos_w - env.unwrapped.scene.env_origins)[:, :2]


def _load_rfwm(ckpt_path: Path, device: str) -> RecurrentFieldWorldModel:
    saved = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    cfg = load_rfwm_config(saved["config"])
    model = RecurrentFieldWorldModel(cfg).to(device)
    model.load_state_dict(saved["model_state"])
    model.eval()
    return model


def _sample_interval(
    low: int, high: int, shape: tuple[int, ...], device: torch.device
) -> torch.Tensor:
    if low >= high:
        return torch.full(shape, low, dtype=torch.long, device=device)
    return torch.randint(low, high + 1, shape, dtype=torch.long, device=device)


def advance_scan_schedule(
    *,
    has_prev: torch.Tensor,
    ticks_to_next_scan: torch.Tensor,
    blackout_remaining: torch.Tensor,
    steps_since_scan: torch.Tensor,
    scan_period_min: int,
    scan_period_max: int,
    scan_drop_prob: float,
    blackout_prob: float,
    blackout_min_steps: int,
    blackout_max_steps: int,
    max_sensor_age_steps: int,
) -> tuple[
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
]:
    """Advance 50 Hz lidar timing with true full-period drops and blackouts."""
    dev = has_prev.device
    n_envs = has_prev.shape[0]
    due = (~has_prev) | (ticks_to_next_scan <= 0)

    if blackout_prob > 0.0:
        can_blackout = due & has_prev & (blackout_remaining <= 0)
        if can_blackout.any():
            trig = can_blackout & (torch.rand(n_envs, device=dev) < blackout_prob)
            if trig.any():
                sampled_bo = _sample_interval(
                    blackout_min_steps,
                    blackout_max_steps,
                    (n_envs,),
                    dev,
                )
                blackout_remaining = torch.where(
                    trig, sampled_bo, blackout_remaining
                )

    if scan_drop_prob > 0.0:
        drop = (
            due
            & has_prev
            & (blackout_remaining <= 0)
            & (torch.rand(n_envs, device=dev) < scan_drop_prob)
        )
    else:
        drop = torch.zeros(n_envs, dtype=torch.bool, device=dev)

    sensor_valid = due & (~drop) & (blackout_remaining <= 0)
    next_wait = (
        _sample_interval(scan_period_min, scan_period_max, (n_envs,), dev) - 1
    ).clamp_min(0)
    ticks_to_next_scan = torch.where(
        due, next_wait, (ticks_to_next_scan - 1).clamp_min(0)
    )
    steps_since_scan = torch.where(
        sensor_valid,
        torch.zeros_like(steps_since_scan),
        steps_since_scan + 1,
    )
    sensor_age = (steps_since_scan.float() / float(max_sensor_age_steps)).clamp(
        0.0, 1.0
    )
    blackout_remaining = (blackout_remaining - 1).clamp_min(0)
    return (
        sensor_valid,
        sensor_age,
        steps_since_scan,
        ticks_to_next_scan,
        blackout_remaining,
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--archive",
        type=Path,
        default=CODE / "runs/g1-cat-paired-routes-20261120",
    )
    parser.add_argument("--assets-root", type=Path, required=True)
    parser.add_argument("--split", choices=("train_v2", "dev_v2"), required=True)
    parser.add_argument("--teacher", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--num-envs", type=int, default=32)
    parser.add_argument("--episodes", type=int, default=640)
    parser.add_argument("--max-steps", type=int, default=800)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--seed", type=int, default=20261217)
    parser.add_argument("--scan-period-min", type=int, default=4)
    parser.add_argument("--scan-period-max", type=int, default=10)
    parser.add_argument("--scan-drop-prob", type=float, default=0.10)
    parser.add_argument("--blackout-prob", type=float, default=0.0)
    parser.add_argument("--blackout-min-steps", type=int, default=10)
    parser.add_argument("--blackout-max-steps", type=int, default=16)
    parser.add_argument(
        "--max-sensor-age-steps",
        type=int,
        default=DEFAULT_MAX_SENSOR_AGE_STEPS,
    )
    parser.add_argument("--min-free-gb", type=float, default=2.0)
    parser.add_argument("--max-range", type=float, default=5.0)
    parser.add_argument("--rfwm-checkpoint", type=Path, default=None)
    parser.add_argument("--beta", type=float, default=1.0)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    t0 = time.perf_counter()
    torch.manual_seed(args.seed)

    root, cases = prepare_split_assets(args.archive, args.assets_root, args.split)
    sensor_cfg = OnlineSensorConfig(
        source="lidar",
        max_range=args.max_range,
        azimuth_count=128,
        elevation_count=32,
    )
    env, protocol = build_split_env(
        root,
        cases,
        num_envs=args.num_envs,
        seed=args.seed,
        training=False,
        device=args.device,
        aux_sensor=sensor_cfg,
    )
    try:
        teacher = _load_policy_checked(args.teacher, env, protocol, args.device)
        reader = CatSensorReader(env.unwrapped, sensor_cfg)

        adapter: CatRFWMAdapter | None = None
        if args.rfwm_checkpoint is not None:
            rfwm = _load_rfwm(args.rfwm_checkpoint, args.device)
            adapter = CatRFWMAdapter(
                rfwm,
                num_envs=args.num_envs,
                device=args.device,
                config=RFWMAdapterConfig(
                    max_sensor_age_steps=rfwm.config.max_sensor_age_steps,
                    deterministic=True,
                ),
            )

        state = env.cat_state
        state.allowed = tuple(range(len(cases)))
        env.reset_slots(torch.arange(args.num_envs, device=env.device))
        env.unwrapped.sim.sense()
        state.push_interval.fill_(100000)
        obs = env.get_observations()

        dev = torch.device(args.device)
        n_envs = args.num_envs
        max_t = args.max_steps

        buf_proprio = torch.zeros(n_envs, max_t, 88, dtype=torch.float32)
        buf_delta = torch.zeros(n_envs, max_t, 4, dtype=torch.float32)
        buf_act = torch.zeros(n_envs, max_t, 12, dtype=torch.float32)
        buf_field = torch.zeros(n_envs, max_t, 77, dtype=torch.float32)
        buf_vel = torch.zeros(n_envs, max_t, 3, dtype=torch.float32)
        buf_contact = torch.zeros(n_envs, max_t, 2, dtype=torch.float32)
        buf_done = torch.zeros(n_envs, max_t, dtype=torch.bool)
        buf_svalid = torch.zeros(n_envs, max_t, dtype=torch.bool)
        buf_sage = torch.zeros(n_envs, max_t, dtype=torch.float32)
        buf_sidx = torch.full((n_envs, max_t), -1, dtype=torch.int32)

        ep_len = [0] * n_envs
        prev_xy = _root_pos_xy(env).clone()
        prev_yaw = _root_yaw(env).clone()
        has_prev = torch.zeros(n_envs, dtype=torch.bool, device=dev)
        steps_since_scan = torch.full(
            (n_envs,), args.max_sensor_age_steps, dtype=torch.long, device=dev
        )
        ticks_to_next_scan = torch.zeros(n_envs, dtype=torch.long, device=dev)
        blackout_remaining = torch.zeros(n_envs, dtype=torch.long, device=dev)
        use_oracle = torch.rand(n_envs, device=dev) < args.beta

        scan_frames: list[torch.Tensor] = []
        completed: list[dict[str, torch.Tensor]] = []
        completed_layouts: list[str] = []
        total_scans = 0
        total_steps = 0

        with torch.no_grad():
            while len(completed) < args.episodes:
                state.push_interval.fill_(100000)
                curr_xy = _root_pos_xy(env)
                curr_yaw = _root_yaw(env)
                goal_xy = state.goals[:, :2]

                step_delta = compute_local_step_delta(
                    prev_xy, prev_yaw, curr_xy, curr_yaw
                )
                if not has_prev.all():
                    ident = torch.tensor(
                        [0.0, 0.0, 0.0, 1.0], dtype=torch.float32, device=dev
                    )
                    step_delta = torch.where(has_prev[:, None], step_delta, ident)

                goal_feats = compute_local_goal_features(
                    curr_xy, curr_yaw, goal_xy, max_dist=5.0
                )
                actor_162 = obs["actor"]
                critic_250 = obs["critic"]
                proprio = torch.cat((actor_162[:, :85], goal_feats), dim=-1)

                (
                    sensor_valid,
                    sensor_age,
                    steps_since_scan,
                    ticks_to_next_scan,
                    blackout_remaining,
                ) = advance_scan_schedule(
                    has_prev=has_prev,
                    ticks_to_next_scan=ticks_to_next_scan,
                    blackout_remaining=blackout_remaining,
                    steps_since_scan=steps_since_scan,
                    scan_period_min=args.scan_period_min,
                    scan_period_max=args.scan_period_max,
                    scan_drop_prob=args.scan_drop_prob,
                    blackout_prob=args.blackout_prob,
                    blackout_min_steps=args.blackout_min_steps,
                    blackout_max_steps=args.blackout_max_steps,
                    max_sensor_age_steps=args.max_sensor_age_steps,
                )

                lidar_img: torch.Tensor | None = None
                step_scan_idx = torch.full((n_envs,), -1, dtype=torch.int32)
                if sensor_valid.any():
                    ranges, self_h, ground_h = reader.read_lidar_raw()
                    lidar_img = encode_lidar_range_image(
                        ranges,
                        self_hits=self_h,
                        ground_hits=ground_h,
                        max_range=args.max_range,
                    )
                    valid_slots = torch.nonzero(sensor_valid, as_tuple=True)[0]
                    frames_cpu = lidar_img[valid_slots].to(
                        dtype=torch.float16, device="cpu"
                    )
                    base_idx = len(scan_frames)
                    for offset, slot in enumerate(valid_slots.tolist()):
                        scan_frames.append(frames_cpu[offset])
                        step_scan_idx[slot] = base_idx + offset
                    total_scans += len(valid_slots)

                if adapter is not None:
                    pred_actor_162, _ = adapter.step(
                        actor_162,
                        root_pos_xy=curr_xy,
                        root_yaw=curr_yaw,
                        goal_xy=goal_xy,
                        sensor_image=lidar_img,
                        sensor_valid=sensor_valid,
                    )
                    policy_actor = torch.where(
                        use_oracle[:, None], actor_162, pred_actor_162
                    )
                    policy_obs = TensorDict(
                        {"actor": policy_actor, "critic": critic_250},
                        batch_size=[n_envs],
                    )
                else:
                    policy_obs = obs

                pre_scene_ids = state.scene_ids.cpu().tolist()
                actions = teacher.predict(policy_obs)
                next_obs, _, done, _ = env.step(actions)
                goal_hit = (curr_xy - goal_xy).norm(dim=-1) <= 0.10
                done_b = done.to(torch.bool)

                proprio_c = proprio.cpu()
                delta_c = step_delta.cpu()
                act_c = actions.cpu()
                field_c = actor_162[:, 85:162].cpu()
                vel_c = critic_250[:, 85:88].cpu()
                contact_c = critic_250[:, 217:219].cpu()
                svalid_c = sensor_valid.cpu()
                sage_c = sensor_age.cpu()

                manual_reset_slots: list[int] = []
                finished_slots: list[int] = []
                for i in range(n_envs):
                    t_idx = ep_len[i]
                    buf_proprio[i, t_idx] = proprio_c[i]
                    buf_delta[i, t_idx] = delta_c[i]
                    buf_act[i, t_idx] = act_c[i]
                    buf_field[i, t_idx] = field_c[i]
                    buf_vel[i, t_idx] = vel_c[i]
                    buf_contact[i, t_idx] = contact_c[i]
                    buf_svalid[i, t_idx] = svalid_c[i]
                    buf_sage[i, t_idx] = sage_c[i]
                    buf_sidx[i, t_idx] = step_scan_idx[i]

                    is_done = bool(done_b[i].item())
                    hit_goal = bool(goal_hit[i].item())
                    ep_len[i] += 1
                    total_steps += 1
                    at_cap = ep_len[i] >= max_t
                    buf_done[i, t_idx] = is_done or hit_goal or at_cap

                    if is_done or hit_goal or at_cap:
                        length = ep_len[i]
                        completed.append(
                            {
                                "proprio": buf_proprio[i, :length].clone(),
                                "step_delta": buf_delta[i, :length].clone(),
                                "actions": buf_act[i, :length].clone(),
                                "field_77": buf_field[i, :length].clone(),
                                "root_vel": buf_vel[i, :length].clone(),
                                "feet_contact": buf_contact[i, :length].clone(),
                                "dones": buf_done[i, :length].clone(),
                                "sensor_valid": buf_svalid[i, :length].clone(),
                                "sensor_age": buf_sage[i, :length].clone(),
                                "scan_frame_idx": buf_sidx[i, :length].clone(),
                            }
                        )
                        completed_layouts.append(cases[pre_scene_ids[i]]["id"])
                        ep_len[i] = 0
                        finished_slots.append(i)
                        if not is_done:
                            manual_reset_slots.append(i)

                prev_xy = curr_xy.clone()
                prev_yaw = curr_yaw.clone()
                has_prev.fill_(True)
                obs = next_obs

                if manual_reset_slots:
                    m_ids = torch.tensor(
                        manual_reset_slots, dtype=torch.long, device=dev
                    )
                    env.reset_slots(m_ids)
                    env.unwrapped.sim.sense()
                    obs = env.get_observations()
                if finished_slots:
                    f_ids = torch.tensor(
                        finished_slots, dtype=torch.long, device=dev
                    )
                    has_prev[f_ids] = False
                    steps_since_scan[f_ids] = args.max_sensor_age_steps
                    ticks_to_next_scan[f_ids] = 0
                    blackout_remaining[f_ids] = 0
                    use_oracle[f_ids] = (
                        torch.rand(len(f_ids), device=dev) < args.beta
                    )
                    if adapter is not None:
                        adapter.reset(f_ids)

        completed = completed[: args.episodes]
        completed_layouts = completed_layouts[: args.episodes]
        layout_counts: dict[str, int] = {}
        for layout_id in completed_layouts:
            layout_counts[layout_id] = layout_counts.get(layout_id, 0) + 1
        n_ep = len(completed)
        t_pad = max(ep["proprio"].shape[0] for ep in completed)

        def _pad(
            key: str, dtype: torch.dtype, fill: float | int = 0
        ) -> torch.Tensor:
            sample = completed[0][key]
            out = torch.full((n_ep, t_pad, *sample.shape[1:]), fill, dtype=dtype)
            for idx, ep in enumerate(completed):
                length = ep[key].shape[0]
                out[idx, :length] = ep[key]
            return out

        valid_mask = torch.zeros(n_ep, t_pad, dtype=torch.bool)
        for idx, ep in enumerate(completed):
            valid_mask[idx, : ep["proprio"].shape[0]] = True

        scan_stack = (
            torch.stack(scan_frames, dim=0)
            if scan_frames
            else torch.empty(0, 2, 32, 128, dtype=torch.float16)
        )
        metadata = {
            "git_sha": _git_sha(),
            "split": args.split,
            "teacher_sha256": sha256(args.teacher),
            "rfwm_checkpoint": str(args.rfwm_checkpoint)
            if args.rfwm_checkpoint
            else None,
            "beta": args.beta,
            "num_episodes": n_ep,
            "max_episode_len": t_pad,
            "total_valid_steps": int(valid_mask.sum().item()),
            "total_scan_frames": len(scan_frames),
            "scan_period_range": [args.scan_period_min, args.scan_period_max],
            "scan_drop_prob": args.scan_drop_prob,
            "blackout_prob": args.blackout_prob,
            "blackout_steps_range": [
                args.blackout_min_steps,
                args.blackout_max_steps,
            ],
            "max_sensor_age_steps": args.max_sensor_age_steps,
            "layout_counts": layout_counts,
            "wall_s": round(time.perf_counter() - t0, 2),
        }
        payload = {
            "proprio": _pad("proprio", torch.float32),
            "step_delta": _pad("step_delta", torch.float32),
            "actions": _pad("actions", torch.float32),
            "field_77": _pad("field_77", torch.float32),
            "root_vel": _pad("root_vel", torch.float32),
            "feet_contact": _pad("feet_contact", torch.float32),
            "dones": _pad("dones", torch.bool, True),
            "valid_mask": valid_mask,
            "sensor_valid": _pad("sensor_valid", torch.bool),
            "sensor_age": _pad("sensor_age", torch.float32, 1.0),
            "scan_frame_idx": _pad("scan_frame_idx", torch.int32, -1),
            "scan_frames": scan_stack,
            "metadata": metadata,
        }
        atomic_torch_save(payload, args.output, min_free_gb=args.min_free_gb)
        write_json(args.output.with_suffix(".json"), metadata)
        print(json.dumps(metadata, indent=2), flush=True)
    finally:
        env.close()


if __name__ == "__main__":
    main()
