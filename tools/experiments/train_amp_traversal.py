"""Train or evaluate 29-DoF AMP policies with legacy or paired v6 scenes."""

# ruff: noqa: E402
from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
import zipfile
from contextlib import ExitStack
from functools import partial
from pathlib import Path

import torch

CODE = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(CODE / "src"))

from embodied_learning.algorithms.amp import AmpConfig
from embodied_learning.algorithms.amp_cloning import ActionCloning
from embodied_learning.algorithms.amp_metrics import write_scalars
from embodied_learning.algorithms.amp_ppo import (
    AmpPpoConfig,
    load_amp_policy,
    train_amp_ppo,
)
from embodied_learning.data.amp_groups import extra_records
from embodied_learning.data.amp_guidance import GuidedBank
from embodied_learning.data.amp_motion_bank import AmpMotionBank, manifest_sha256
from embodied_learning.data.amp_random_scenes import randomized_records
from embodied_learning.data.field_scenes import SceneManifest, load_scene_manifest
from embodied_learning.simulators.mjlab.cat_amp_env import (
    CatAmpEnv,
    CatAmpEnvOptions,
)
from embodied_learning.tasks.amp_evaluation import (
    TraversalEvents,
    checkpoint_v6,
    traversal_timing,
)
from embodied_learning.tasks.amp_randomization import DR_PROFILES
from embodied_learning.tasks.field_assets import (
    FieldBank,
    load_field_cache,
    prepare_fields,
)


def _git_head() -> str:
    """Identify the source checkout or the immutable git-archive ZIP in use."""
    if CODE.is_file() and zipfile.is_zipfile(CODE):
        with zipfile.ZipFile(CODE) as archive:
            revision = archive.comment.decode("ascii")
        if len(revision) != 40 or any(c not in "0123456789abcdef" for c in revision):
            raise ValueError("Expected a commit ID in the Git archive comment.")
        return revision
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


def _v6_scenes(split: str, specialist: str, include_steps: bool) -> list[dict]:
    """Vary approach, exit and obstacle geometry independently of flat controls."""
    # All geometries in a split use the same Cartesian product of starts and
    # goals. Reset samples those independently. Dev and blind share no layouts.
    if split == "train":
        starts, goals = (-2.55, -2.35, -2.30, -2.10), (2.10, 2.45)
        centers = (-0.30, 0.30)
        roofs = (
            (115, 1.0),
            (120, 1.30),
            (125, 1.60),
            (135, 1.30),
            (120, 1.60),
            (125, 1.0),
        )
        bars = (4, 7, 10, 13, 16)
        triple = (8, 10, 8)
        spacing = 0.80
    elif split == "dev":
        starts = (-2.45, -2.25, -2.15, -2.00)
        goals = (2.05, 2.20, 2.35, 2.55)
        centers = (-0.20, 0.25)
        roofs = ((117, 1.10), (123, 1.45), (132, 1.25))
        bars, triple, spacing = (6, 11, 14), (9, 11, 9), 0.75
    elif split == "blind":
        starts = (-2.50, -2.40, -2.20, -2.05)
        goals = (2.00, 2.15, 2.30, 2.50)
        centers = (-0.15, 0.10)
        roofs = ((118, 1.20), (122, 1.50), (130, 1.40))
        bars, triple, spacing = (5, 12, 15), (11, 12, 11), 0.85
    else:
        raise ValueError(f"Unknown split: {split}")
    scenes = [_scene_record(f"{split}_flat_anchor", [])]
    for index, x in enumerate(centers):
        prefix = f"{split}_{index}"
        if specialist in ("roof", "all"):
            for h, length in roofs:
                name = f"{prefix}_roof_{h}_{round(100 * length)}"
                box = _box(x, 0.0, h / 100, length, 3.20, 0.20)
                scenes.append(_scene_record(name, [box]))
        if specialist in ("hurdle_step", "all"):
            for h in bars:
                box = _box(x, 0.0, 0.0, 0.16, 3.20, h / 100)
                scenes.append(_scene_record(f"{prefix}_bar_{h:02}", [box]))
            boxes = [
                _box(x + (i - 1) * spacing, 0.0, 0.0, 0.16, 3.20, h / 100)
                for i, h in enumerate(triple)
            ]
            scenes.append(_scene_record(f"{prefix}_bars3", boxes))
            if include_steps:
                for h in bars[1:]:
                    box = _box(x, 0.0, 0.0, 1.0, 3.20, h / 100)
                    scenes.append(_scene_record(f"{prefix}_step_{h:02}", [box]))
    for scene in scenes:
        scene["starts"] = [[x, 0.0, 0.8] for x in starts]
        scene["goals"] = [[x, 0.0, 0.8] for x in goals]
    return scenes


def build_phase2_manifest(
    output_path: Path,
    split: str,
    specialist: str = "all",
    *,
    v6: bool = False,
    include_steps: bool = False,
    grouped: bool = False,
    random_scenes: int = 0,
    random_seed: int = 20261228,
) -> Path:
    """Write paired train/dev/blind scenes or the original legacy layouts."""
    if specialist not in ("all", "hurdle_step", "roof"):
        raise ValueError(f"Unknown specialist: {specialist}")
    if include_steps and (not v6 or specialist == "roof"):
        raise ValueError("--include-steps applies to v6 hurdle_step or all.")
    flat = _scene_record("flat_anchor", [])
    if v6:
        scenes = _v6_scenes(split, specialist, include_steps)
    elif split == "train":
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

    if grouped:
        if not v6 or split != "train" or specialist != "all" or include_steps:
            raise ValueError("Grouped layouts require joint v6 training.")
        scenes.extend(extra_records())
        if random_scenes > 0:
            scenes.extend(
                randomized_records("train", random_scenes, seed=random_seed)
            )
    elif random_scenes > 0:
        raise ValueError("--random-scenes requires --grouped training.")
    payload = {"scenes": scenes}
    output_path.parent.mkdir(parents=True, exist_ok=True)
    if output_path.exists():
        if json.loads(output_path.read_text(encoding="utf-8")) != payload:
            raise ValueError(
                f"Scene layout changed. Use a new directory: {output_path}"
            )
        return output_path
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
    v6: bool | None = None,
) -> dict:
    """Evaluate a trained 29-DoF AMP policy under nominal physics conditions."""
    if num_episodes_per_scene < 1:
        raise ValueError("Expected at least one evaluation episode per scene.")
    ac, ckpt = load_amp_policy(checkpoint, device=device)
    v6 = checkpoint_v6(ckpt, expected=v6)
    saved_env = ckpt.get("extra_metadata", {}).get("env_options", {})
    manifest = load_scene_manifest(manifest_path)
    cache_manifest = prepare_fields(manifest, field_cache_dir)
    bank = load_field_cache(cache_manifest.path, manifest, device=device)

    results: dict[str, dict] = {}
    paired_x = None
    for scene_id, scene in enumerate(manifest.scenes):
        opts = CatAmpEnvOptions(
            v6=v6,
            balanced_starts=v6,
            compact_obs=_observation_mode(None, ckpt),
            project_foot_guidance=saved_env.get("project_foot_guidance", False),
            hurdle_fall_pelvis_z_m=saved_env.get("hurdle_fall_pelvis_z_m"),
            terminal_balance=saved_env.get("terminal_balance", False),
            parking_strength=saved_env.get("parking_strength", 1.0),
            terminate_on_collision=False,
            num_envs=num_episodes_per_scene,
            seed=seed if v6 else seed + scene_id,
            **traversal_timing(v6),
            stand_hold_steps=150,
            fall_pelvis_z_m=saved_env.get("fall_pelvis_z_m", 0.50) if v6 else 0.50,
            random_pd=False,
            random_rfi=False,
            rfi_amplitude_multiplier=0.0,
            noise_level=0.0,
        )
        # V6 uses one layout per evaluation batch. Build and query only that
        # layout's fields and contact geometry, keeping legacy worlds unchanged.
        if v6:
            local = SceneManifest((scene,))
            fields = FieldBank((bank.fields[scene_id],), local.identity, (scene.id,))
            env = CatAmpEnv(local, fields, options=opts, device=device)
        else:
            env = CatAmpEnv(
                manifest,
                bank,
                allowed_scenes=(scene_id,),
                options=opts,
                device=device,
            )
        try:
            obs = env.reset()
            x0 = (
                env.robot.data.root_link_pos_w[:, 0]
                - env.native.scene.env_origins[:, 0]
            ).clone()
            events = TraversalEvents(x0, flat=not scene.boxes)
            if v6:
                actual_x = torch.stack((x0, env.state.goals[:, 0]), dim=-1)
                if paired_x is not None and not torch.equal(paired_x, actual_x):
                    raise RuntimeError("Paired v6 starts and goals do not match.")
                paired_x = actual_x
            obstacle_x = scene.boxes[0].center[0] if v6 and scene.boxes else 0.0
            max_x = x0.clone()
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
                active = ~events.done
                live = active & ~dones
                if live.any():
                    fq = env.robot.data.body_link_quat_w[live][:, env.foot_body_ids]
                    fw, fx, fy, fz = fq.unbind(-1)
                    sinp = (2.0 * (fw * fy - fz * fx)).clamp(-1.0, 1.0)
                    foot_pitch_samples.append(
                        torch.rad2deg(torch.asin(sinp).abs()).reshape(-1)
                    )
                xy_now = infos["root_xy"]
                x_now = xy_now[:, 0]
                y_now = xy_now[:, 1]
                max_x = torch.where(active, torch.maximum(max_x, x_now), max_x)
                max_abs_y = torch.where(
                    active, torch.maximum(max_abs_y, y_now.abs()), max_abs_y
                )
                crossing = (
                    active
                    & ((x_now - obstacle_x).abs() < 0.15)
                    & torch.isnan(y_at_obs)
                )
                y_at_obs = torch.where(crossing, y_now.abs(), y_at_obs)
                events.update(infos, dones)
                min_head_z = torch.where(
                    active, torch.minimum(min_head_z, infos["head_z"]), min_head_z
                )
                max_foot_z = torch.where(
                    active,
                    torch.maximum(max_foot_z, infos["feet_z"].amax(dim=-1)),
                    max_foot_z,
                )
                if events.done.all():
                    break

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
                **events.summary(require_clear=v6),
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
        "v6": v6,
        "scene_identity": manifest.identity,
        "seed": seed,
        "paired_start_goal_x": paired_x.tolist() if paired_x is not None else None,
        "nominal_conditions": {
            "noise_level": 0.0,
            "random_pd": False,
            "random_rfi": False,
            "kp_scale": 1.0,
            "kd_scale": 1.0,
            "external_pushes": False,
            "rsi_prob": 0.0,
            "balanced_starts": v6,
            "terminate_on_collision": False,
            **traversal_timing(v6),
            "fall_pelvis_z_m": opts.fall_pelvis_z_m,
        },
        "scenes": results,
    }


def _training_version(path: Path, requested: bool | None) -> bool:
    clips = json.loads(path.read_text(encoding="utf-8"))["clips"]
    sources = {clip.get("source") for clip in clips}
    v6 = "g1_scene_v6" in sources if requested is None else requested
    if v6 and sources != {"g1_scene_v6"}:
        raise ValueError("V6 requires exclusively g1_scene_v6 motion clips.")
    return v6


def _collision_termination(
    v6: bool, override: bool | None, resume_meta: dict
) -> bool:
    if override is not None:
        return override
    saved = resume_meta.get("env_options", {})
    return saved.get(
        "terminate_on_collision", resume_meta.get("terminate_on_collision", v6)
    )


def _rollout_and_capacity(v6: bool, num_envs: int) -> tuple[int, int]:
    """Retain at least one v6 rollout even if every transition is valid."""
    steps = 64 if v6 else 32
    return steps, max(200_000, num_envs * steps) if v6 else 200_000


def _check_v6_bank(
    bank: AmpMotionBank, specialist: str, include_steps: bool
) -> None:
    required = {0, 3}
    if specialist != "roof":
        required.add(2)
    if specialist != "hurdle_step":
        required.add(1)
    missing = required.difference(bank.available_contexts)
    if missing:
        raise ValueError(f"Missing v6 expert contexts: {sorted(missing)}")
    if not bank.num_valid_rsi:
        raise ValueError("No valid locomotion RSI frames in the v6 motion bank.")
    if include_steps and 4 not in bank.available_contexts:
        print("No step demonstrations. Step contexts will use locomotion.")


def _observation_mode(requested: bool | None, ckpt: dict | None) -> bool:
    """Keep the checkpoint's input contract on evaluation and training restarts."""
    if ckpt is None:
        return bool(requested)
    opts = ckpt.get("extra_metadata", {}).get("env_options", {})
    compact = opts.get("compact_obs", False)
    width = CatAmpEnvOptions(compact_obs=compact).obs_dim
    if ckpt.get("obs_dim", width) != width:
        raise ValueError("Checkpoint observation width disagrees with metadata.")
    if requested is not None and compact != requested:
        raise ValueError(
            "Cannot change the observation layout of an existing model."
        )
    return compact


def _check_resume(
    path: Path,
    v6: bool,
    motion_path: Path,
    specialist: str,
    include_steps: bool,
    compact_obs: bool | None = None,
) -> dict:
    ckpt = torch.load(path, map_location="cpu", weights_only=True)
    checkpoint_v6(ckpt, expected=v6)
    _observation_mode(compact_obs, ckpt)
    meta = ckpt.get("extra_metadata", {})
    if (
        meta.get("specialist", specialist) != specialist
        or meta.get("include_steps", False) != include_steps
        or ckpt.get("manifest_digest") != manifest_sha256(motion_path)
    ):
        raise ValueError("Resume requires the original specialist, scenes and bank.")
    if "amp" in ckpt.get("config", {}):
        return {
            **meta,
            "saved_amp": ckpt["config"]["amp"],
            "saved_mirror_weight": ckpt["config"].get("mirror_weight", 0.0),
            "saved_mirror_augment": ckpt["config"].get("mirror_augment", False),
            "saved_dr_ramp_iters": ckpt["config"].get("dr_ramp_iters", 0),
            "saved_entropy_coef": ckpt["config"].get("entropy_coef", 0.005),
        }
    return meta


def _stage_settings(
    args: argparse.Namespace,
    meta: dict,
    grouped: bool,
    parser: argparse.ArgumentParser,
) -> tuple[bool, bool, bool, bool, bool, float]:
    """Keep resume sampling, reward and symmetry choices tied to the checkpoint."""
    opts = meta.get("env_options", {})

    def flag(key: str, *, prior: bool | None = None) -> bool:
        saved = opts.get(key, False) if prior is None else prior
        value = getattr(args, key, None)
        if value is None:
            return saved
        if args.resume and value != saved:
            parser.error(f"Cannot change {key} on resume.")
        return value

    staged = flag("stage_sampling")
    refined = flag("refined_rewards")
    narrow = flag("narrow_hurdle")
    anti_drag = flag("anti_drag")
    augment = flag("mirror_augment", prior=meta.get("saved_mirror_augment", False))
    prior = meta.get("saved_mirror_weight", 0.0)
    weight = args.mirror_weight
    if weight is None:
        if args.resume:
            weight = prior
        elif augment:
            weight = 0.20
        elif staged:
            weight = 0.05
        else:
            weight = 0.0
    if args.resume and weight != prior:
        parser.error("Cannot change mirror weight on resume.")
    if not (0.0 <= weight < float("inf")):
        parser.error("Mirror weight must be finite and nonnegative.")
    if staged and not grouped:
        parser.error("Stage training requires --grouped.")
    if staged and not augment and weight <= 0.0:
        parser.error(
            "Stage training requires --mirror-augment or positive mirror weight."
        )
    if not staged and (refined or narrow or anti_drag or augment or weight != 0):
        parser.error("Refined rewards and symmetry require --stage-sampling.")
    if refined and narrow:
        parser.error("Cannot combine --refined-rewards with --narrow-hurdle.")
    if refined and anti_drag:
        parser.error("Cannot combine --refined-rewards with --anti-drag.")
    return staged, refined, narrow, anti_drag, augment, weight


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("smoke", "train", "eval"), required=True)
    parser.add_argument("--specialist", choices=("all", "roof", "hurdle_step"))
    parser.add_argument("--motion-manifest", type=Path)
    parser.add_argument(
        "--v6",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Infer version from the motion bank or evaluation checkpoint.",
    )
    parser.add_argument(
        "--include-steps", action="store_true", help="Add step platforms to v6."
    )
    parser.add_argument(
        "--progress-control",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Train v6 with progress rewards and a low-noise PPO cohort.",
    )
    parser.add_argument(
        "--guided-bank",
        type=Path,
        help="Train-layout control bank for phase resets and BC.",
    )
    parser.add_argument(
        "--compact-obs",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Use the first 175 inputs only. Infer from saved models on restart.",
    )
    parser.add_argument(
        "--grouped",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Route one joint policy across four fixed training groups.",
    )
    parser.add_argument(
        "--stage-sampling",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Redraw entry, walking, skill or recovery starts on every reset.",
    )
    parser.add_argument(
        "--mirror-weight",
        type=float,
        help="PPO mean-action symmetry loss coefficient (stage training only).",
    )
    parser.add_argument(
        "--mirror-augment",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Augment PPO and AMP updates with sagittally reflected transitions.",
    )
    parser.add_argument(
        "--refined-rewards",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Use the transfer, torso and foot costs in stage training.",
    )
    parser.add_argument(
        "--narrow-hurdle",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Soften/narrow the hurdle window with in-window lift and swing cap.",
    )
    parser.add_argument(
        "--anti-drag",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Add calibrated swing-foot clearance (6/4 cm) and contact slip costs.",
    )
    parser.add_argument(
        "--random-scenes",
        type=int,
        default=None,
        help="Append N procedural tilted/gapped/narrow/corridor training scenes.",
    )
    parser.add_argument(
        "--dr-profile",
        choices=DR_PROFILES,
        default=None,
        help="Stage 2 domain randomization preset (none, teacher, or deploy).",
    )
    parser.add_argument(
        "--dr-ramp-iters",
        type=int,
        default=None,
        help="Linearly ramp DR strength from 0 to 1 over this many PPO iters.",
    )
    parser.add_argument(
        "--init-critic",
        action="store_true",
        help="Also warm-start the critic and freeze obs normalizer on --init-from.",
    )
    parser.add_argument(
        "--amp-style-weight",
        type=float,
        help="Set AMP weight in [0, 1] and use the remainder for task reward.",
    )
    parser.add_argument(
        "--amp-softplus-tau",
        type=float,
        help="Smooth the AMP reward floor (zero preserves hard clipping).",
    )
    parser.add_argument(
        "--entropy-coef",
        type=float,
        default=None,
        help="PPO entropy bonus coefficient (default 0.005).",
    )
    parser.add_argument(
        "--amp-input-noise",
        type=float,
        default=None,
        help="Gaussian instance noise std on normalized AMP disc inputs.",
    )
    parser.add_argument(
        "--amp-disc-target-loss",
        type=float,
        default=None,
        help="Soft-gate adversarial AMP loss below this threshold (0 disables).",
    )
    parser.add_argument(
        "--amp-replay-size",
        type=int,
        default=None,
        help="Override AMP discriminator replay buffer capacity.",
    )
    parser.add_argument("--bc-steps", type=int, default=None)
    parser.add_argument(
        "--stand-fraction",
        type=float,
        default=None,
        help="Reserve a fraction of guided slots for terminal balance on resume.",
    )
    parser.add_argument("--eval-split", choices=("dev", "blind"))
    parser.add_argument("--episodes-per-scene", type=int, default=16)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--device", type=str, default="cuda:0")
    parser.add_argument("--num-envs", type=int, default=256)
    parser.add_argument("--iterations", type=int, default=300)
    parser.add_argument("--checkpoint", type=Path, default=None)
    parser.add_argument("--resume", type=Path, default=None)
    parser.add_argument("--init-from", type=Path, default=None)
    parser.add_argument("--learning-rate", type=float, default=3e-4)
    parser.add_argument(
        "--terminate-on-collision",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Training only. Defaults to on for v6, off for v5, saved on resume.",
    )
    parser.add_argument("--seed", type=int)
    parser.add_argument("--no-tensorboard", action="store_true")
    args = parser.parse_args()

    out = args.output_dir
    out.mkdir(parents=True, exist_ok=True)

    if args.mode == "eval":
        if (
            args.amp_style_weight is not None
            or args.amp_softplus_tau is not None
            or args.entropy_coef is not None
            or args.amp_input_noise is not None
            or args.amp_disc_target_loss is not None
            or args.amp_replay_size is not None
        ):
            parser.error("AMP reward settings are training options only.")
        if (
            args.guided_bank
            or args.bc_steps is not None
            or args.stand_fraction is not None
            or args.grouped
            or args.stage_sampling is not None
            or args.refined_rewards is not None
            or args.narrow_hurdle is not None
            or args.anti_drag is not None
            or args.mirror_augment is not None
            or args.mirror_weight is not None
            or args.random_scenes is not None
            or args.dr_profile is not None
            or args.dr_ramp_iters is not None
            or args.init_critic
        ):
            parser.error("Guidance is training-only.")
        if args.progress_control is not None:
            parser.error("Progress control is a training option only.")
        if args.checkpoint is None:
            raise ValueError("--checkpoint is required in eval mode.")
        ckpt = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
        _observation_mode(args.compact_obs, ckpt)
        v6 = checkpoint_v6(ckpt, expected=args.v6)
        meta = ckpt.get("extra_metadata", {})
        split = args.eval_split or ("dev" if v6 else "blind")
        if not v6 and split == "dev":
            raise ValueError("Legacy scenes have only a blind evaluation split.")
        specialist = args.specialist or (
            meta.get("specialist", "all") if v6 else "all"
        )
        eval_manifest = build_phase2_manifest(
            out / f"{split}_scenes.json",
            split,
            specialist=specialist,
            v6=v6,
            include_steps=args.include_steps
            or (specialist != "roof" and meta.get("include_steps", False)),
        )
        summary = evaluate_policy(
            args.checkpoint,
            eval_manifest,
            out / f"{split}_field_cache",
            device=args.device,
            seed=20261217 if args.seed is None else args.seed,
            num_episodes_per_scene=args.episodes_per_scene,
            v6=v6,
        )
        summary["split"] = split
        (out / f"eval_{split}.json").write_text(
            json.dumps(summary, indent=2) + "\n", encoding="utf-8"
        )
        print(json.dumps(summary, indent=2))
        return

    if args.motion_manifest is None:
        parser.error("--motion-manifest is required for training.")
    if args.resume and args.init_from:
        parser.error("Choose either --resume or --init-from.")
    args.specialist = args.specialist or "all"
    args.seed = 42 if args.seed is None else args.seed
    v6 = _training_version(args.motion_manifest, args.v6)
    # Old policies and their normalization statistics saw zero at contact.
    project_feet = v6
    if args.init_from:
        initial = torch.load(args.init_from, map_location="cpu", weights_only=True)
        checkpoint_v6(initial, expected=v6)
        args.compact_obs = _observation_mode(args.compact_obs, initial)
        project_feet = (
            initial.get("extra_metadata", {})
            .get("env_options", {})
            .get("project_foot_guidance", False)
        )
        del initial
    resume_meta = (
        _check_resume(
            args.resume,
            v6,
            args.motion_manifest,
            args.specialist,
            args.include_steps,
            args.compact_obs,
        )
        if args.resume
        else {}
    )
    saved_amp = resume_meta.get("saved_amp", {})
    style_weight = args.amp_style_weight
    tau = args.amp_softplus_tau
    entropy_coef = args.entropy_coef
    amp_input_noise = args.amp_input_noise
    disc_target_loss = args.amp_disc_target_loss
    amp_replay_size = args.amp_replay_size
    if args.resume:
        if style_weight is not None and style_weight != saved_amp.get(
            "style_reward_weight"
        ):
            parser.error("Cannot change AMP reward weights on resume.")
        if tau is not None and tau != saved_amp.get("style_softplus_tau", 0.0):
            parser.error("Cannot change AMP reward smoothing on resume.")
        saved_ent = resume_meta.get("saved_entropy_coef", 0.005)
        if entropy_coef is not None and entropy_coef != saved_ent:
            parser.error("Cannot change --entropy-coef on resume.")
        saved_noise = saved_amp.get("input_noise_std", 0.02)
        if amp_input_noise is not None and amp_input_noise != saved_noise:
            parser.error("Cannot change --amp-input-noise on resume.")
        saved_target = saved_amp.get("disc_target_loss", 0.0)
        if disc_target_loss is not None and disc_target_loss != saved_target:
            parser.error("Cannot change --amp-disc-target-loss on resume.")
        saved_replay = saved_amp.get("replay_buffer_size")
        if (
            amp_replay_size is not None
            and saved_replay is not None
            and amp_replay_size != saved_replay
        ):
            parser.error("Cannot change --amp-replay-size on resume.")
        style_weight = saved_amp.get("style_reward_weight")
        tau = saved_amp.get("style_softplus_tau", 0.0)
        entropy_coef = saved_ent
        amp_input_noise = saved_noise
        disc_target_loss = saved_target
        amp_replay_size = saved_replay
    if entropy_coef is None:
        entropy_coef = 0.005
    if amp_input_noise is None:
        amp_input_noise = 0.02
    if disc_target_loss is None:
        disc_target_loss = 0.0
    if style_weight is not None and not 0 <= style_weight <= 1:
        parser.error("--amp-style-weight must be in [0, 1].")
    if tau is not None and not 0 <= tau < float("inf"):
        parser.error("--amp-softplus-tau must be finite and nonnegative.")
    if not 0 <= entropy_coef < float("inf"):
        parser.error("--entropy-coef must be finite and nonnegative.")
    if not 0 <= amp_input_noise < float("inf"):
        parser.error("--amp-input-noise must be finite and nonnegative.")
    if not 0 <= disc_target_loss < float("inf"):
        parser.error("--amp-disc-target-loss must be finite and nonnegative.")
    if amp_replay_size is not None and amp_replay_size < 1:
        parser.error("--amp-replay-size must be positive.")
    saved_progress = resume_meta.get("env_options", {}).get(
        "progress_control", False
    )
    progress = (
        saved_progress if args.progress_control is None else args.progress_control
    )
    if args.init_critic and not args.init_from:
        parser.error("--init-critic requires --init-from.")
    guided = args.guided_bank is not None
    if guided:
        if args.progress_control is False:
            parser.error("Guided training requires progress control.")
        if args.init_from and args.bc_steps not in (None, 0):
            parser.error("Cannot run BC warm-start together with --init-from.")
        progress = True
    elif args.bc_steps is not None:
        parser.error("BC requires --guided-bank.")
    if args.init_from:
        bc_steps = 0
    else:
        bc_steps = (
            (
                args.bc_steps
                if args.bc_steps is not None
                else resume_meta.get("bc_steps", 3000)
            )
            if guided
            else 0
        )
    old_opts = resume_meta.get("env_options", {})
    if args.resume:
        project_feet = old_opts.get("project_foot_guidance", False)
    saved_random = old_opts.get("random_scenes", 0)
    random_scenes = (
        saved_random if args.random_scenes is None else args.random_scenes
    )
    if args.resume and random_scenes != saved_random:
        parser.error("Cannot change --random-scenes on resume.")
    if random_scenes < 0:
        parser.error("--random-scenes must be nonnegative.")
    saved_dr = old_opts.get("dr_profile", "none")
    dr_profile = saved_dr if args.dr_profile is None else args.dr_profile
    if args.resume and dr_profile != saved_dr:
        parser.error("Cannot change --dr-profile on resume.")
    saved_ramp = resume_meta.get("saved_dr_ramp_iters", 0)
    dr_ramp_iters = saved_ramp if args.dr_ramp_iters is None else args.dr_ramp_iters
    if args.resume and dr_ramp_iters != saved_ramp:
        parser.error("Cannot change --dr-ramp-iters on resume.")
    if dr_ramp_iters < 0:
        parser.error("--dr-ramp-iters must be nonnegative.")
    compact_obs = (
        old_opts.get("compact_obs", False) if args.resume else bool(args.compact_obs)
    )
    stand_fraction = (
        old_opts.get("stand_fraction", 0.0)
        if args.stand_fraction is None
        else args.stand_fraction
    )
    grouped = (
        old_opts.get("grouped", False) if args.grouped is None else args.grouped
    )
    if args.resume and grouped != old_opts.get("grouped", False):
        parser.error("Cannot change environment groups on resume.")
    (
        stage_sampling,
        refined,
        narrow_hurdle,
        anti_drag,
        mirror_augment,
        mirror_weight,
    ) = _stage_settings(args, resume_meta, grouped, parser)
    if grouped:
        if not (
            guided
            and v6
            and args.specialist == "all"
            and compact_obs
            and project_feet
            and args.num_envs >= 32
            and args.num_envs % 32 == 0
        ):
            parser.error(
                "Groups require joint compact guided v6 with batches of 32."
            )
        stand_fraction = 0.15 if stage_sampling else 0.125
        if args.stand_fraction not in (None, stand_fraction):
            parser.error("Unexpected recovery fraction for this training mode.")
    if not 0 <= stand_fraction < 1 or (
        stand_fraction
        and (
            not guided
            or (not grouped and not args.resume)
            or int(args.num_envs * stand_fraction) == 0
        )
    ):
        parser.error("Standing practice requires a subset of guided resume slots.")
    if old_opts.get("terminal_balance") and not stand_fraction:
        parser.error("Cannot discard terminal control on resume.")
    if guided and not args.init_from and bc_steps < 1:
        parser.error("Use positive BC steps.")
    if args.resume and progress != saved_progress:
        parser.error("Cannot change progress control on resume.")
    if progress and (not v6 or args.include_steps):
        parser.error("Progress control requires v6 without steps.")
    joint = progress and args.specialist == "all"
    if joint and not guided:
        parser.error("Joint progress control requires the combined guided bank.")
    terminate_on_collision = _collision_termination(
        v6, args.terminate_on_collision, resume_meta
    )
    rollout_steps, replay_capacity = _rollout_and_capacity(v6, args.num_envs)
    train_manifest_path = build_phase2_manifest(
        out / "train_scenes.json",
        "train",
        specialist=args.specialist,
        v6=v6,
        include_steps=args.include_steps,
        grouped=grouped,
        random_scenes=random_scenes,
    )
    manifest = load_scene_manifest(train_manifest_path)
    if resume_meta.get("scene_identity", manifest.identity) != manifest.identity:
        raise ValueError("Resume scene identity mismatch.")
    # The verified control library covers only the unchanged prefix. The new
    # layouts are never paired with controls or states from another scene.
    extra_count = len(extra_records()) + random_scenes
    expert_manifest = (
        SceneManifest(manifest.scenes[:-extra_count]) if grouped else manifest
    )
    labels = (
        GuidedBank(args.guided_bank, expert_manifest, args.device)
        if guided
        else None
    )
    control_digest = labels.digest if labels else None
    if args.resume and resume_meta.get("control_digest") != control_digest:
        parser.error("Cannot change the guided control bank on resume.")
    exclude_prefixes: tuple[str, ...] = ()
    if v6:
        cat_weights = None
        style_w, task_w = 0.50, 0.50
    elif args.specialist == "roof":
        cat_weights = {"locomotion": 0.57, "overhead": 0.35, "stand": 0.08}
        style_w, task_w = 0.65, 0.35
    elif args.specialist == "hurdle_step":
        exclude_prefixes = ("jumps",)
        cat_weights = {"locomotion": 0.57, "low_obstacle": 0.35, "stand": 0.08}
        style_w, task_w = 0.65, 0.35
    else:
        cat_weights = {
            "low_obstacle": 0.45,
            "locomotion": 0.30,
            "overhead": 0.15,
            "dodge": 0.10,
        }
        style_w, task_w = 0.65, 0.35

    motion_bank = AmpMotionBank.from_manifest(
        args.motion_manifest,
        device=args.device,
        exclude_clip_prefixes=exclude_prefixes,
    )
    if v6:
        _check_v6_bank(motion_bank, args.specialist, args.include_steps)
    cache_manifest = prepare_fields(manifest, out / "train_field_cache")
    bank = load_field_cache(cache_manifest.path, manifest, device=args.device)

    iters = 30 if args.mode == "smoke" else args.iterations
    save_int = 15 if args.mode == "smoke" else 50
    fall_pelvis_z = 0.55 if args.specialist == "hurdle_step" else 0.50
    opts = CatAmpEnvOptions(
        v6=v6,
        num_envs=args.num_envs,
        seed=args.seed,
        **traversal_timing(v6),
        stand_hold_steps=150,
        fall_pelvis_z_m=fall_pelvis_z,
        hurdle_fall_pelvis_z_m=0.55 if joint else None,
        compact_obs=compact_obs,
        batched_fields=joint,
        project_foot_guidance=project_feet,
        terminate_on_collision=terminate_on_collision,
        random_pd=False,
        random_rfi=False,
        rfi_amplitude_multiplier=0.0,
        noise_level=0.0,
        progress_control=progress,
        terminal_balance=bool(stand_fraction),
        parking_strength=old_opts.get("parking_strength", 0.0)
        if stand_fraction
        else 1.0,
        stand_fraction=stand_fraction,
        grouped=grouped,
        stage_sampling=stage_sampling,
        refined_rewards=refined,
        narrow_hurdle=narrow_hurdle,
        anti_drag=anti_drag,
        dr_profile=dr_profile,
        random_scenes=random_scenes,
        rsi_prob=0.5,
        rsi_category_weights=(("locomotion", 1.0),),
    )
    # Reset draws uniformly from this list. Give flat counterexamples about 1/4 of
    # initializations without duplicating identical potential fields on GPU.
    allowed = None
    if v6 and not grouped:
        n = len(manifest.scenes)
        allowed = (0,) * ((n + 1) // 3) + tuple(range(1, n))
    print("AMP training", vars(opts), "kp_scale=kd_scale=1, no pushes", flush=True)
    env = CatAmpEnv(
        manifest,
        bank,
        options=opts,
        motion_bank=motion_bank,
        device=args.device,
        allowed_scenes=allowed,
        guided_bank=labels,
    )
    if progress:
        style_w, task_w = 0.30, 0.70
    if style_weight is not None:
        style_w = style_weight
        task_w = saved_amp.get("task_reward_weight", 1.0 - style_weight)
    cfg = AmpPpoConfig(
        iterations=iters,
        mirror_weight=mirror_weight,
        mirror_augment=mirror_augment,
        dr_ramp_iters=dr_ramp_iters,
        init_load_critic=args.init_critic,
        bc_steps=bc_steps,
        init_noise_std=0.2 if guided else 0.8,
        min_learning_rate=1e-5 if guided else 5e-5,
        max_learning_rate=1e-4 if guided else 3e-3,
        rollout_steps=rollout_steps,
        epochs=5,
        mini_batches=8,
        learning_rate=args.learning_rate,
        entropy_coef=entropy_coef,
        save_interval=save_int,
        seed=args.seed,
        low_noise_cohort=progress,
        amp=AmpConfig(
            contextual=v6,
            replay_buffer_size=(
                replay_capacity if amp_replay_size is None else amp_replay_size
            ),
            style_reward_weight=style_w,
            style_softplus_tau=0.0 if tau is None else tau,
            disc_target_loss=disc_target_loss,
            task_reward_weight=task_w,
            discriminator_lr=5e-5,
            grad_penalty_weight=10.0,
            disc_hidden_dims=(512, 256),
            input_noise_std=amp_input_noise,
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
        cloning = None
        if labels is not None and bc_steps > 0:
            print("Building train-only BC observations", labels.digest, flush=True)
            env.reset()
            cloning = ActionCloning(
                labels.observations(env),
                labels.frames[:, 71:],
                labels.phase,
                stage=labels.bc_stage() if stage_sampling else None,
                skill_kind=labels.recovery_source if stage_sampling else None,
            )
        source = {}
        if stand_fraction and args.resume:
            source = {
                "resume": str(args.resume),
                **(
                    {"stand_origin": resume_meta["stand_origin"]}
                    if "stand_origin" in resume_meta
                    else {}
                ),
                "resume_sha256": hashlib.sha256(
                    args.resume.read_bytes()
                ).hexdigest(),
            }
            print(
                "Standing practice",
                source,
                "slots",
                int(env.stand_slots.sum()),
                flush=True,
            )
        latest = train_amp_ppo(
            env,
            motion_bank,
            cfg,
            out / "train",
            on_metrics=on_metrics,
            cloning=cloning,
            resume=args.resume,
            init_from=args.init_from,
            git_head=_git_head(),
            extra_metadata={
                **source,
                "mode": args.mode,
                "specialist": args.specialist,
                "scene_identity": manifest.identity,
                "include_steps": args.include_steps,
                "allowed_scenes": allowed,
                **(
                    {"training_groups": env.state.groups.describe()}
                    if grouped
                    else {}
                ),
                "control_digest": control_digest,
                "bc_steps": bc_steps,
                "kp_scale": 1.0,
                "kd_scale": 1.0,
                "external_pushes": bool(env.dr_cfg.push_vel_xy_m_s > 0.0),
                "dr_profile": dr_profile,
                "init_from": str(args.init_from) if args.init_from else None,
                "terminate_on_collision": terminate_on_collision,
                "env_options": vars(opts),
            },
        )
        print(f"Training finished -> {latest}")


if __name__ == "__main__":
    main()
