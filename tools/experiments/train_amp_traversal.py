"""Phase 1.5 smoke and Phase 2 low-roof + low-hurdle 29-DoF AMP training script."""

# ruff: noqa: E402
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from contextlib import ExitStack
from functools import partial
from pathlib import Path

import torch

CODE = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(CODE / "src"))

from embodied_learning.algorithms.amp import AmpConfig
from embodied_learning.algorithms.amp_metrics import write_scalars
from embodied_learning.algorithms.amp_ppo import (
    AmpPpoConfig,
    load_amp_policy,
    train_amp_ppo,
)
from embodied_learning.data.amp_motion_bank import AmpMotionBank
from embodied_learning.data.field_scenes import load_scene_manifest
from embodied_learning.simulators.mjlab.cat_amp_env import (
    CatAmpEnv,
    CatAmpEnvOptions,
)
from embodied_learning.tasks.field_assets import load_field_cache, prepare_fields


def _git_head() -> str:
    return (
        subprocess.check_output(["git", "-C", str(CODE), "rev-parse", "HEAD"])
        .decode("utf-8")
        .strip()
    )


def _box(
    x: float,
    y: float,
    bottom: float,
    length: float,
    width: float,
    height: float,
) -> dict:
    return {
        "center": [x, y, bottom + height / 2.0],
        "half_size": [length / 2.0, width / 2.0, height / 2.0],
    }


def _scene_record(scene_id: str, boxes: list[dict]) -> dict:
    return {
        "id": scene_id,
        "origin": [-3.0, -1.6, 0.0],
        "shape": [121, 65, 45],
        "voxel_size": 0.05,
        "starts": [[-2.2, 0.0, 0.8]],
        "goals": [[2.2, 0.0, 0.8]],
        "boxes": boxes,
    }


def _roof_scene(scene_id: str, bottom_z: float) -> dict:
    return _scene_record(
        scene_id,
        [_box(0.0, 0.0, bottom_z, 1.30, 3.20, 0.20)],
    )


def _hurdle_scene(scene_id: str, heights: tuple[float, ...]) -> dict:
    xs = [-0.8, 0.0, 0.8] if len(heights) == 3 else [0.0]
    boxes = [_box(xs[i], 0.0, 0.0, 0.16, 3.20, h) for i, h in enumerate(heights)]
    return _scene_record(scene_id, boxes)


def _step_scene(scene_id: str, height: float) -> dict:
    return _scene_record(scene_id, [_box(0.0, 0.0, 0.0, 1.00, 3.20, height)])


def build_phase2_manifest(
    output_path: Path, split: str, specialist: str = "all"
) -> Path:
    """Write strictly separated train/blind scene manifests by specialist."""
    flat = _scene_record("flat_anchor", [])
    if split == "train":
        if specialist == "roof":
            scenes = [
                flat,
                _roof_scene("roof_135", 1.35),
                _roof_scene("roof_125", 1.25),
                _roof_scene("roof_120", 1.20),
                _roof_scene("roof_115", 1.15),
            ]
        elif specialist == "hurdle_step":
            scenes = [
                flat,
                _hurdle_scene("bar_04", (0.04,)),
                _hurdle_scene("bar_07", (0.07,)),
                _hurdle_scene("bar_10", (0.10,)),
                _hurdle_scene("bar_13", (0.13,)),
                _hurdle_scene("bar_16", (0.16,)),
                _hurdle_scene("bars3_08_10_08", (0.08, 0.10, 0.08)),
                _hurdle_scene("bars3_10_12_10", (0.10, 0.12, 0.10)),
                _step_scene("step_06", 0.06),
                _step_scene("step_09", 0.09),
                _step_scene("step_13", 0.13),
                _step_scene("step_16", 0.16),
            ]
        else:
            scenes = [
                flat,
                _roof_scene("roof_135", 1.35),
                _roof_scene("roof_125", 1.25),
                _roof_scene("roof_120", 1.20),
                _roof_scene("roof_115", 1.15),
                _hurdle_scene("bar_10", (0.10,)),
                _hurdle_scene("bar_14", (0.14,)),
                _hurdle_scene("bars3_10_12_10", (0.10, 0.12, 0.10)),
                _step_scene("step_12", 0.12),
            ]
    elif split == "blind":
        if specialist == "roof":
            scenes = [
                flat,
                _roof_scene("blind_roof_130", 1.30),
                _roof_scene("blind_roof_118", 1.18),
            ]
        elif specialist == "hurdle_step":
            scenes = [
                flat,
                _hurdle_scene("blind_bar_12", (0.12,)),
                _hurdle_scene("blind_bars3_11_12_11", (0.11, 0.12, 0.11)),
                _step_scene("blind_step_12", 0.12),
            ]
        else:
            scenes = [
                flat,
                _roof_scene("blind_roof_130", 1.30),
                _roof_scene("blind_roof_118", 1.18),
                _hurdle_scene("blind_bar_12", (0.12,)),
                _hurdle_scene("blind_bars3_11_12_11", (0.11, 0.12, 0.11)),
                _step_scene("blind_step_12", 0.12),
            ]
    else:
        raise ValueError(f"Unknown split: {split}")

    payload = {"scenes": scenes}
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return output_path


def evaluate_policy(
    checkpoint: Path,
    manifest_path: Path,
    field_cache_dir: Path,
    *,
    num_episodes_per_scene: int = 16,
    device: str = "cuda:0",
    seed: int = 20261217,
) -> dict:
    """Evaluate a trained 29-DoF AMP policy under nominal physics conditions."""
    manifest = load_scene_manifest(manifest_path)
    cache_manifest = prepare_fields(manifest, field_cache_dir)
    bank = load_field_cache(cache_manifest.path, manifest, device=device)
    ac, ckpt = load_amp_policy(checkpoint, device=device)

    results: dict[str, dict] = {}
    for scene_id, scene in enumerate(manifest.scenes):
        opts = CatAmpEnvOptions(
            num_envs=num_episodes_per_scene,
            seed=seed + scene_id,
            episode_length_s=16.0,
            stand_hold_steps=150,
            fall_pelvis_z_m=0.50,
            random_pd=False,
            random_rfi=False,
            rfi_amplitude_multiplier=0.0,
            noise_level=0.0,
        )
        env = CatAmpEnv(
            manifest, bank, allowed_scenes=(scene_id,), options=opts, device=device
        )
        try:
            obs = env.reset()
            x0 = (
                env.robot.data.root_link_pos_w[:, 0]
                - env.native.scene.env_origins[:, 0]
            ).clone()
            max_x = x0.clone()
            done_ever = torch.zeros(
                num_episodes_per_scene, dtype=torch.bool, device=device
            )
            reached_once = torch.zeros_like(done_ever)
            settled_stand_2s = torch.zeros_like(done_ever)
            consec_strict = torch.zeros(
                num_episodes_per_scene, dtype=torch.int64, device=device
            )
            collided = torch.zeros_like(done_ever)
            fell = torch.zeros_like(done_ever)
            min_head_z = torch.full((num_episodes_per_scene,), 9.9, device=device)
            max_foot_z = torch.zeros(num_episodes_per_scene, device=device)
            max_abs_y = torch.zeros(num_episodes_per_scene, device=device)
            y_at_obs = torch.full(
                (num_episodes_per_scene,), float("nan"), device=device
            )
            foot_pitch_samples: list[torch.Tensor] = []

            for _ in range(env.max_steps):
                act = ac.act_deterministic(obs)
                obs, _, dones, infos = env.step(act)
                active = ~done_ever
                if active.any():
                    fq = env.robot.data.body_link_quat_w[active][
                        :, env.foot_body_ids
                    ]
                    fw, fx, fy, fz = fq.unbind(-1)
                    sinp = (2.0 * (fw * fy - fz * fx)).clamp(-1.0, 1.0)
                    foot_pitch_samples.append(
                        torch.rad2deg(torch.asin(sinp).abs()).reshape(-1)
                    )
                xy_now = (
                    env.robot.data.root_link_pos_w[:, :2]
                    - env.native.scene.env_origins[:, :2]
                )
                x_now = xy_now[:, 0]
                y_now = xy_now[:, 1]
                max_x = torch.where(active, torch.maximum(max_x, x_now), max_x)
                max_abs_y = torch.where(
                    active, torch.maximum(max_abs_y, y_now.abs()), max_abs_y
                )
                crossing = active & (x_now.abs() < 0.15) & torch.isnan(y_at_obs)
                y_at_obs = torch.where(crossing, y_now.abs(), y_at_obs)
                collided |= active & infos["obstacle_collision"]
                fell |= active & infos["fall"]
                reached_once |= active & infos["reached_goal_once"]
                consec_strict = torch.where(
                    active & infos["strict_settled_now"],
                    consec_strict + 1,
                    torch.where(
                        active, torch.zeros_like(consec_strict), consec_strict
                    ),
                )
                settled_stand_2s |= active & (consec_strict >= 100)
                min_head_z = torch.where(
                    active, torch.minimum(min_head_z, infos["head_z"]), min_head_z
                )
                max_foot_z = torch.where(
                    active,
                    torch.maximum(max_foot_z, infos["feet_z"].amax(dim=-1)),
                    max_foot_z,
                )
                done_ever |= dones
                if done_ever.all():
                    break

            safe_success = settled_stand_2s & (~collided) & (~fell)
            foot_pitch_med = (
                float(torch.cat(foot_pitch_samples).median().item())
                if foot_pitch_samples
                else 0.0
            )
            valid_y_obs = y_at_obs[~torch.isnan(y_at_obs)]
            y_at_obs_med = (
                float(valid_y_obs.median().item())
                if valid_y_obs.numel() > 0
                else None
            )
            results[scene.id] = {
                "n": num_episodes_per_scene,
                "safe_success": int(safe_success.sum().item()),
                "reached_goal_once": int(reached_once.sum().item()),
                "settled_stand": int(settled_stand_2s.sum().item()),
                "collision": int(collided.sum().item()),
                "fall": int(fell.sum().item()),
                "forward_dx_median": float((max_x - x0).median().item()),
                "max_abs_y_median": float(max_abs_y.median().item()),
                "y_at_obstacle": y_at_obs_med,
                "min_head_z_median": float(min_head_z.median().item()),
                "max_foot_z_median": float(max_foot_z.median().item()),
                "foot_pitch_abs_median": foot_pitch_med,
            }
        finally:
            env.close()

    return {
        "checkpoint": str(checkpoint),
        "git_head": ckpt.get("git_head", ""),
        "nominal_conditions": {
            "noise_level": 0.0,
            "random_pd": False,
            "random_rfi": False,
        },
        "scenes": results,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("smoke", "train", "eval"), required=True)
    parser.add_argument(
        "--specialist", choices=("all", "roof", "hurdle_step"), default="all"
    )
    parser.add_argument("--motion-manifest", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--device", type=str, default="cuda:0")
    parser.add_argument("--num-envs", type=int, default=256)
    parser.add_argument("--iterations", type=int, default=300)
    parser.add_argument("--checkpoint", type=Path, default=None)
    parser.add_argument("--resume", type=Path, default=None)
    parser.add_argument("--init-from", type=Path, default=None)
    parser.add_argument("--learning-rate", type=float, default=3e-4)
    parser.add_argument("--terminate-on-collision", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--no-tensorboard", action="store_true")
    args = parser.parse_args()

    out = args.output_dir
    out.mkdir(parents=True, exist_ok=True)

    if args.mode == "eval":
        if args.checkpoint is None:
            raise ValueError("--checkpoint is required in eval mode.")
        blind_manifest = build_phase2_manifest(
            out / "blind_scenes.json", "blind", specialist=args.specialist
        )
        summary = evaluate_policy(
            args.checkpoint,
            blind_manifest,
            out / "blind_field_cache",
            device=args.device,
        )
        (out / "eval_blind.json").write_text(
            json.dumps(summary, indent=2) + "\n", encoding="utf-8"
        )
        print(json.dumps(summary, indent=2))
        return

    train_manifest_path = build_phase2_manifest(
        out / "train_scenes.json", "train", specialist=args.specialist
    )
    manifest = load_scene_manifest(train_manifest_path)
    cache_dir = out / "train_field_cache"
    cache_manifest = prepare_fields(manifest, cache_dir)
    bank = load_field_cache(cache_manifest.path, manifest, device=args.device)
    exclude_prefixes: tuple[str, ...] = ()
    if args.specialist == "roof":
        cat_weights = {"locomotion": 0.57, "overhead": 0.35, "stand": 0.08}
        rsi_weights: tuple[tuple[str, float], ...] = (
            ("locomotion", 0.65),
            ("overhead", 0.35),
        )
        style_w, task_w = 0.65, 0.35
    elif args.specialist == "hurdle_step":
        exclude_prefixes = ("jumps",)
        cat_weights = {"locomotion": 0.57, "low_obstacle": 0.35, "stand": 0.08}
        rsi_weights = (("locomotion", 0.65), ("low_obstacle", 0.35))
        style_w, task_w = 0.65, 0.35
    else:
        cat_weights = {
            "low_obstacle": 0.45,
            "locomotion": 0.30,
            "overhead": 0.15,
            "dodge": 0.10,
        }
        rsi_weights = (
            ("locomotion", 0.45),
            ("low_obstacle", 0.35),
            ("overhead", 0.20),
        )
        style_w, task_w = 0.65, 0.35

    motion_bank = AmpMotionBank.from_manifest(
        args.motion_manifest,
        device=args.device,
        exclude_clip_prefixes=exclude_prefixes,
    )

    iters = 30 if args.mode == "smoke" else args.iterations
    save_int = 15 if args.mode == "smoke" else 50
    fall_pelvis_z = 0.55 if args.specialist == "hurdle_step" else 0.50
    opts = CatAmpEnvOptions(
        num_envs=args.num_envs,
        seed=args.seed,
        episode_length_s=16.0,
        stand_hold_steps=150,
        fall_pelvis_z_m=fall_pelvis_z,
        terminate_on_collision=args.terminate_on_collision,
        random_pd=False,
        random_rfi=False,
        rfi_amplitude_multiplier=0.0,
        noise_level=0.0,
        rsi_prob=0.5,
        rsi_category_weights=rsi_weights,
    )
    env = CatAmpEnv(
        manifest, bank, options=opts, motion_bank=motion_bank, device=args.device
    )
    cfg = AmpPpoConfig(
        iterations=iters,
        rollout_steps=32,
        epochs=5,
        mini_batches=8,
        learning_rate=args.learning_rate,
        save_interval=save_int,
        seed=args.seed,
        amp=AmpConfig(
            style_reward_weight=style_w,
            task_reward_weight=task_w,
            discriminator_lr=5e-5,
            grad_penalty_weight=10.0,
            disc_hidden_dims=(512, 256),
            input_noise_std=0.02,
            disc_batch_size=1024,
            disc_updates_per_iter=2,
            category_weights=cat_weights,
        ),
    )
    with ExitStack() as stack:
        stack.callback(env.close)
        on_metrics = None
        if not args.no_tensorboard:
            from torch.utils.tensorboard import SummaryWriter

            log_dir = out / "train" / "tensorboard"
            writer = stack.enter_context(SummaryWriter(str(log_dir), flush_secs=10))
            on_metrics = partial(write_scalars, writer)
            print(f"TensorBoard: {log_dir}", flush=True)
        latest = train_amp_ppo(
            env,
            motion_bank,
            cfg,
            out / "train",
            on_metrics=on_metrics,
            resume=args.resume,
            init_from=args.init_from,
            git_head=_git_head(),
            extra_metadata={
                "mode": args.mode,
                "specialist": args.specialist,
                "init_from": str(args.init_from) if args.init_from else None,
                "terminate_on_collision": args.terminate_on_collision,
                "env_options": vars(opts),
            },
        )
        print(f"Training finished -> {latest}")


if __name__ == "__main__":
    main()
