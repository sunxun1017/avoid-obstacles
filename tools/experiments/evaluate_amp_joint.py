"""Replay one G1 policy on both frozen v6 CPU development suites."""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import multiprocessing
import sys
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, replace
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "src"), str(ROOT)]

from embodied_learning.algorithms.amp_ppo import AmpActorCritic  # noqa: E402
from embodied_learning.data.field_scenes import (  # noqa: E402
    FieldScene,
    SceneManifest,
    load_scene_manifest,
)
from embodied_learning.robots.g1 import CAT_JOINT_NAMES  # noqa: E402
from embodied_learning.simulators.mjlab.cat_amp_env import (  # noqa: E402
    CatAmpEnv,
    CatAmpEnvOptions,
)
from embodied_learning.tasks.amp_evaluation import (  # noqa: E402
    TraversalEvents,
    checkpoint_v6,
    traversal_timing,
)
from embodied_learning.tasks.field_assets import (  # noqa: E402
    load_field_cache,
    prepare_fields,
)
from tools.experiments.train_amp_traversal import (  # noqa: E402
    _git_head,
    build_phase2_manifest,
)

BASE = Path("runs/g1-amp-v6-stand-20261225/reports")
N = 16
SCENES = {
    "hurdle_step": (
        "dev_flat_anchor",
        "dev_0_bar_06",
        "dev_1_bar_14",
        "dev_0_bars3",
    ),
    "roof": (
        "dev_flat_anchor",
        "dev_0_roof_132_125",
        "dev_1_roof_117_110",
        "dev_0_roof_123_145",
    ),
}
COUNTS = (
    "n",
    "safe_success",
    "balanced_finish",
    "safe_arrival",
    "reached_goal_once",
    "entered_roof",
    "cleared_first_obstacle",
    "cleared_obstacle",
    "collision",
    "fall",
    "fall_after_reach",
    "flat_false_crouch",
)


def _hash_tensor(value: torch.Tensor) -> str:
    return hashlib.sha256(value.cpu().numpy().tobytes()).hexdigest()


def _observation_hashes(env: CatAmpEnv, obs: torch.Tensor, expected: str) -> dict:
    # Recover full inputs for auditing only. The archived baseline sampled
    # unprojected foot sites and hashed all 262 columns, including heightmaps.
    original = env.options
    full = obs
    try:
        if original.compact_obs:
            env.options = replace(original, compact_obs=False)
            full, _ = env._query_field_and_obs(update_latch=False)
            if not torch.equal(obs, full[:, :175]):
                raise ValueError("Mismatch in common 175 input columns.")
        legacy = full
        if original.project_foot_guidance:
            env.options = replace(env.options, project_foot_guidance=False)
            legacy, _ = env._query_field_and_obs(update_latch=False)
    finally:
        env.options = original
    if legacy.shape != (N, 262) or _hash_tensor(legacy) != expected:
        raise ValueError("Reset observation differs from the frozen baseline.")
    if not torch.equal(full[:, :102], legacy[:, :102]) or not torch.equal(
        full[:, 108:], legacy[:, 108:]
    ):
        raise ValueError(
            "Observation changed outside foot guidance columns 102:108."
        )
    delta = (full[:, 102:108] - legacy[:, 102:108]).abs()
    if not torch.isfinite(delta).all():
        raise ValueError("Non-finite foot guidance.")
    return dict(
        initial_observation_sha256=_hash_tensor(obs),
        initial_common_175_sha256=_hash_tensor(obs[:, :175]),
        initial_full_262_sha256=expected,
        initial_policy_full_262_sha256=_hash_tensor(full),
        initial_foot_guidance_changed_rows=int(delta.ne(0).any(1).sum()),
        initial_foot_guidance_max_abs_delta=float(delta.max()),
    )


def _options(suite: str, saved: dict) -> CatAmpEnvOptions:
    # The V3 zero-ramp replay used active balance measurements without the
    # V4 parking blend. Restore the saved blend for V4 and later checkpoints.
    strength = saved["parking_strength"] if saved.get("terminal_balance") else 0.0
    return CatAmpEnvOptions(
        v6=True,
        num_envs=N,
        seed=20261217,
        balanced_starts=True,
        **traversal_timing(True),
        compact_obs=saved.get("compact_obs", False),
        project_foot_guidance=saved.get("project_foot_guidance", False),
        terminal_balance=True,
        parking_strength=strength,
        stand_hold_steps=150,
        fall_pelvis_z_m=0.55 if suite == "hurdle_step" else 0.50,
        terminate_on_collision=False,
        rsi_prob=0.0,
        noise_level=0.0,
        random_pd=False,
        random_rfi=False,
        rfi_amplitude_multiplier=0.0,
    )


def _initial_state(env: CatAmpEnv) -> torch.Tensor:
    data = env.robot.data
    return torch.cat(
        (
            data.root_link_pos_w - env.native.scene.env_origins,
            data.root_link_quat_w,
            data.root_link_lin_vel_w,
            data.root_link_ang_vel_w,
            data.joint_pos[:, env.ctrl.indices],
            data.joint_vel[:, env.ctrl.indices],
            env.state.goals,
        ),
        dim=-1,
    )


@torch.no_grad()
def _run_scene(
    scene: FieldScene,
    actor: AmpActorCritic,
    opts: CatAmpEnvOptions,
    cache: Path,
    ref: dict,
) -> dict:
    torch.set_num_threads(1)
    manifest = SceneManifest((scene,))
    folder = cache / f"{scene.id}_{manifest.identity[:12]}"
    path = folder / "manifest.json"
    if not path.exists():
        prepare_fields(manifest, folder)
    bank = load_field_cache(path, manifest, device="cpu")
    env = CatAmpEnv(manifest, bank, options=opts, device="cpu")
    try:
        obs = env.reset()
        ctrl = env.ctrl
        if not (
            (ctrl.kp_scale == 1).all()
            and (ctrl.kd_scale == 1).all()
            and (ctrl.rfi_scale == 0).all()
            and tuple(env.robot.joint_names[i] for i in ctrl.indices.tolist())
            == CAT_JOINT_NAMES
        ):
            raise ValueError("Expected nominal PD, no pushes and G1 joint order.")
        initial = _initial_state(env)
        state_hash = _hash_tensor(initial)
        if state_hash != ref["initial_state_sha256"]:
            raise ValueError(f"Initial states differ from baseline for {scene.id}.")
        checks = _observation_hashes(env, obs, ref["initial_observation_sha256"])
        x0 = initial[:, 0]
        events = TraversalEvents(x0, flat=not scene.boxes)
        first_done = torch.zeros_like(x0, dtype=torch.long)
        max_dx = torch.zeros_like(x0)
        for t in range(env.max_steps):
            obs, _, done, infos = env.step(actor.act_deterministic(obs))
            active = ~events.done
            first_done.masked_fill_(active & done, t + 1)
            dx = infos["root_xy"][:, 0] - x0
            max_dx = torch.where(active, torch.maximum(max_dx, dx), max_dx)
            events.update(infos, done)
            if events.done.all():
                break
        if not events.done.all():
            raise RuntimeError("Missing terminal state in evaluation batch.")
        return dict(
            **events.summary(require_clear=True),
            **checks,
            n=N,
            kind=ref["kind"],
            scene_id=scene.id,
            boxes=[asdict(box) for box in scene.boxes],
            first_done_step=first_done.tolist(),
            max_forward_dx_median=float(max_dx.median()),
            initial_state_sha256=state_hash,
            paired_start_goal_x=initial[:, [0, -3]].tolist(),
        )
    finally:
        env.close()


def _totals(scenes: dict) -> dict:
    groups = {
        "obstacles": [s for s in scenes.values() if s["kind"] != "flat"],
        "flat": [s for s in scenes.values() if s["kind"] == "flat"],
        "all": list(scenes.values()),
    }
    return {
        key: {k: sum(s[k] for s in group) for k in COUNTS}
        for key, group in groups.items()
    }


def _baseline(
    path: Path,
    suite: str,
    manifest: SceneManifest,
    nominal: dict,
    motion_digest: str,
) -> dict:
    raw = path.read_bytes()
    complete = path.with_name("complete.json")
    if (
        complete.exists()
        and hashlib.sha256(raw).hexdigest()
        != json.loads(complete.read_text())[path.name]
    ):
        raise ValueError(f"Baseline report checksum mismatch: {path}")
    ref = json.loads(raw)
    # Archived reports predate projection and compact observations.
    conditions = dict(nominal, project_foot_guidance=False, compact_obs=False)
    for key in (
        "compact_obs",
        "hurdle_fall_pelvis_z_m",
        "batched_fields",
        "project_foot_guidance",
    ):
        if key not in ref["nominal_conditions"]:
            conditions.pop(key, None)
    if "grouped" not in ref["nominal_conditions"] and not conditions.get("grouped"):
        conditions.pop("grouped", None)
    conditions["parking_strength"] = ref["nominal_conditions"]["parking_strength"]
    if (
        ref["specialist"] != suite
        or ref["split"] != "dev"
        or ref["device"] != "cpu"
        or ref["manifest_digest"] != motion_digest
        or ref["scene_identity"] != manifest.identity
        or ref["nominal_conditions"] != conditions
        or set(ref["scenes"]) != set(SCENES[suite])
        or not ref["exact_initial_state_matched"]
        or any(s["n"] != N for s in ref["scenes"].values())
    ):
        raise ValueError(f"Unpaired baseline conditions: {path}")
    return ref


def _write(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(".json.tmp")
    temp.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    temp.replace(path)


def main() -> None:
    """Check resets against archived reports and compare complete episodes."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--suite", choices=(*SCENES, "all"), default="all")
    parser.add_argument("--workers", type=int, choices=range(1, 9), default=1)
    parser.add_argument(
        "--baseline-hurdle",
        type=Path,
        default=BASE / "hurdle_step/0800/summary.json",
    )
    parser.add_argument(
        "--baseline-roof", type=Path, default=BASE / "roof/1300/summary.json"
    )
    args = parser.parse_args()
    torch.set_num_threads(1)
    suites = tuple(SCENES) if args.suite == "all" else (args.suite,)
    raw = args.checkpoint.read_bytes()
    ckpt = torch.load(io.BytesIO(raw), map_location="cpu", weights_only=True)
    checkpoint_v6(ckpt, expected=True)
    extra = ckpt["extra_metadata"]
    saved = extra["env_options"]
    if (
        ckpt["action_dim"] != 29
        or ckpt["obs_dim"] != _options(suites[0], saved).obs_dim
    ):
        parser.error("Checkpoint observation or action contract mismatch.")
    if extra["specialist"] not in ("all", args.suite):
        parser.error("A specialist may only replay its own suite.")
    actor = AmpActorCritic(ckpt["obs_dim"], 29, tuple(ckpt["hidden_dims"]))
    actor.load_state_dict(ckpt["actor_critic"], strict=True)
    actor.eval()
    meta = dict(
        checkpoint=str(args.checkpoint),
        checkpoint_sha256=hashlib.sha256(raw).hexdigest(),
        iteration=ckpt["completed_iterations"],
        obs_dim=ckpt["obs_dim"],
        project_foot_guidance=saved.get("project_foot_guidance", False),
        evaluation_head=_git_head(),
        training_seed=ckpt["config"]["seed"],
        git_head=ckpt["git_head"],
        manifest_digest=ckpt["manifest_digest"],
        control_digest=extra["control_digest"],
        specialist=extra["specialist"],
        split="dev",
        device="cpu",
    )
    refs = {}
    reports = {}
    comparison = dict(**meta, suites={})
    with ProcessPoolExecutor(
        max_workers=args.workers, mp_context=multiprocessing.get_context("spawn")
    ) as pool:
        jobs = {}
        for suite in suites:
            cache = args.cache / suite
            path = build_phase2_manifest(
                cache / "dev_scenes.json", "dev", specialist=suite, v6=True
            )
            manifest = load_scene_manifest(path)
            scenes = {s.id: s for s in manifest.scenes}
            opts = _options(suite, saved)
            nominal = dict(
                asdict(opts), kp_scale=1.0, kd_scale=1.0, external_pushes=False
            )
            baseline = (
                args.baseline_roof if suite == "roof" else args.baseline_hurdle
            )
            ref = _baseline(
                baseline, suite, manifest, nominal, meta["manifest_digest"]
            )
            refs[suite] = ref
            reports[suite] = dict(
                **meta,
                suite=suite,
                scene_identity=manifest.identity,
                nominal_conditions=nominal,
                baseline=str(baseline),
                event_index=ref["event_index"],
                scenes={},
            )
            print(suite, json.dumps(nominal), flush=True)
            for name in SCENES[suite]:
                jobs[suite, name] = pool.submit(
                    _run_scene, scenes[name], actor, opts, cache, ref["scenes"][name]
                )
        for (suite, name), job in jobs.items():
            row = job.result()
            if row["paired_start_goal_x"] != refs[suite]["paired_start_goal_x"]:
                raise ValueError("Unexpected reset start/goal order.")
            reports[suite]["scenes"][name] = row
            print(
                suite, name, row["safe_success"], row["balanced_finish"], flush=True
            )
    for suite, report in reports.items():
        ref = refs[suite]
        report.update(
            exact_initial_state_matched=True,
            paired_start_goal_x=ref["paired_start_goal_x"],
        )
        old, new = _totals(ref["scenes"]), _totals(report["scenes"])
        delta = {g: {k: new[g][k] - old[g][k] for k in COUNTS} for g in old}
        comparison["suites"][suite] = dict(
            baseline_iteration=ref["iteration"],
            baseline_sha256=ref["checkpoint_sha256"],
            baseline_parking_strength=ref["nominal_conditions"]["parking_strength"],
            parking_strength=report["nominal_conditions"]["parking_strength"],
            paired=True,
            candidate=new,
            baseline=old,
            delta=delta,
        )
        _write(args.output / suite / "summary.json", report)
    _write(args.output / "comparison.json", comparison)


if __name__ == "__main__":
    main()
