"""Watch grouped G1 checkpoints and replay frozen, paired CPU development scenes."""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import multiprocessing
import sys
import time
from collections import deque
from concurrent.futures import Future, ProcessPoolExecutor, wait
from dataclasses import asdict, replace
from pathlib import Path

import torch
from torch.utils.tensorboard import SummaryWriter

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from tools.experiments import evaluate_amp_joint as joint  # noqa: E402

REFERENCE = Path("runs/g1-amp-joint175-ground-20261225/reports/3000")
RESET_KEYS = (
    "initial_state_sha256",
    "initial_observation_sha256",
    "initial_full_262_sha256",
    "paired_start_goal_x",
)
GROUPS = ("hurdle", "roof", "stand", "mixed")
EVENTS = (*joint.COUNTS, "fall_after_clear_before_goal")


def _options(group: str, strength: float) -> joint.CatAmpEnvOptions:
    # Keep the original hurdle suite's flat control and fall threshold.
    suite = "roof" if group == "roof" else "hurdle_step"
    return joint._options(
        suite,
        dict(
            compact_obs=True,
            project_foot_guidance=True,
            terminal_balance=True,
            parking_strength=strength,
        ),
    )


def _conditions(group: str, strength: float) -> dict:
    return dict(
        asdict(_options(group, strength)),
        kp_scale=1.0,
        kd_scale=1.0,
        external_pushes=False,
    )


@torch.no_grad()
def _reset(scene: joint.FieldScene, group: str, cache: Path) -> dict:
    """Freeze the reset separately, including inputs for new mixed layouts."""
    torch.set_num_threads(1)
    manifest = joint.SceneManifest((scene,))
    folder = cache / f"{scene.id}_{manifest.identity[:12]}"
    path = folder / "manifest.json"
    if not path.exists():
        joint.prepare_fields(manifest, folder)
    bank = joint.load_field_cache(path, manifest, device="cpu")
    options = _options(group, 1.0)
    env = joint.CatAmpEnv(manifest, bank, options=options, device="cpu")
    try:
        obs = env.reset()
        initial = joint._initial_state(env)
        env.options = replace(
            options, compact_obs=False, project_foot_guidance=False
        )
        legacy, _ = env._query_field_and_obs(update_latch=False)
        return dict(
            initial_state_sha256=joint._hash_tensor(initial),
            initial_observation_sha256=joint._hash_tensor(obs),
            initial_full_262_sha256=joint._hash_tensor(legacy),
            paired_start_goal_x=initial[:, [0, -3]].tolist(),
        )
    finally:
        env.close()


def _paired(row: dict, frozen: dict) -> None:
    for key in RESET_KEYS:
        if row[key] != frozen[key]:
            raise ValueError(f"Unpaired development replay: {key}")


def _prepare(
    args: argparse.Namespace, pool: ProcessPoolExecutor
) -> tuple[dict, dict]:
    from embodied_learning.data.amp_groups import mixed_records

    scenes, groups, previous = {}, {}, {}
    for suite, names in joint.SCENES.items():
        path = joint.build_phase2_manifest(
            args.cache / f"{suite}.json", "dev", specialist=suite, v6=True
        )
        manifest = joint.load_scene_manifest(path)
        report = json.loads((args.reference / suite / "summary.json").read_bytes())
        if (
            report["scene_identity"] != manifest.identity
            or report["split"] != "dev"
            or report["nominal_conditions"]["seed"] != 20261217
            or not report["exact_initial_state_matched"]
        ):
            raise ValueError(f"Incompatible {suite} reference.")
        for scene in manifest.scenes:
            if scene.id not in names or scene.id in scenes:
                continue
            scenes[scene.id] = scene
            groups[scene.id] = (
                "stand"
                if not scene.boxes
                else "roof"
                if suite == "roof"
                else "hurdle"
            )
            previous[scene.id] = report["scenes"][scene.id]

    mixed_path = args.cache / "mixed.json"
    joint._write(mixed_path, {"scenes": mixed_records("dev")})
    for scene in joint.load_scene_manifest(mixed_path).scenes:
        if scene.id in scenes or not scene.id.startswith("dev_"):
            raise ValueError(f"Invalid mixed development scene: {scene.id}")
        scenes[scene.id] = scene
        groups[scene.id] = "mixed"
    if [list(groups.values()).count(g) for g in GROUPS] != [3, 3, 1, 2]:
        raise ValueError("Expected 3 hurdle, 3 roof, 1 flat and 2 mixed scenes.")

    jobs = {
        k: pool.submit(_reset, scene, groups[k], args.cache)
        for k, scene in scenes.items()
    }
    ref = {k: job.result() for k, job in jobs.items()}
    for k, row in ref.items():
        if k in previous:
            _paired(row, previous[k])
        if (
            row["paired_start_goal_x"]
            != ref["dev_flat_anchor"]["paired_start_goal_x"]
        ):
            raise ValueError(f"Start or goal order changed: {k}")
    plan = dict(
        evaluation_head=joint._git_head(),
        reference=str(args.reference),
        scene_identity=joint.SceneManifest(tuple(scenes.values())).identity,
        groups=groups,
        resets=ref,
        nominal_conditions={g: _conditions(g, 1.0) for g in GROUPS},
        event_index="First post-action control step = 1, absent = 0",
    )
    out = args.output / "pairing.json"
    if out.exists() and json.loads(out.read_bytes()) != plan:
        raise ValueError(f"Development contract changed: {out}")
    joint._write(out, plan)
    print("Paired resets", json.dumps(plan["nominal_conditions"]), flush=True)
    return scenes, plan


def _checkpoint(path: Path, n: int, plan: dict) -> tuple[dict, joint.AmpActorCritic]:
    raw = path.read_bytes()
    ck = torch.load(io.BytesIO(raw), map_location="cpu", weights_only=True)
    joint.checkpoint_v6(ck, expected=True)
    meta = ck["extra_metadata"]
    opts = meta["env_options"]
    if (
        ck["completed_iterations"] != n
        or ck["git_head"] != plan["evaluation_head"]
        or (ck["obs_dim"], ck["action_dim"]) != (175, 29)
        or meta["specialist"] != "all"
        or not all(
            opts.get(k)
            for k in (
                "compact_obs",
                "project_foot_guidance",
                "terminal_balance",
                "grouped",
            )
        )
        or not 0 <= opts["parking_strength"] <= 1
    ):
        raise ValueError(f"Wrong checkpoint or input contract: {path}")
    strength = opts["parking_strength"]
    actor = joint.AmpActorCritic(175, 29, tuple(ck["hidden_dims"]))
    actor.load_state_dict(ck["actor_critic"])
    report = dict(
        iteration=n,
        checkpoint=str(path),
        checkpoint_sha256=hashlib.sha256(raw).hexdigest(),
        git_head=ck["git_head"],
        evaluation_head=plan["evaluation_head"],
        training_seed=ck["config"]["seed"],
        environment_steps=ck["environment_steps"],
        manifest_digest=ck["manifest_digest"],
        control_digest=meta["control_digest"],
        training_scene_identity=meta["scene_identity"],
        scene_identity=plan["scene_identity"],
        split="dev",
        device="cpu",
        obs_dim=ck["obs_dim"],
        event_index=plan["event_index"],
        stand_control="Unperturbed flat approach and balance at the goal.",
        nominal_conditions={g: _conditions(g, strength) for g in GROUPS},
        parking_strength=strength,
    )
    print("Replay", n, report["checkpoint_sha256"], "parking", strength, flush=True)
    return report, actor.eval()


def _submit(pool, args, plan, scenes, n, path):
    report, actor = _checkpoint(path, n, plan)
    jobs = {}
    for k, scene in scenes.items():
        group = plan["groups"][k]
        reset = plan["resets"][k]
        # The joint evaluator audits the 262-D unprojected input independently.
        legacy = dict(
            kind={"hurdle": "bar", "stand": "flat"}.get(group, group),
            initial_state_sha256=reset["initial_state_sha256"],
            initial_observation_sha256=reset["initial_full_262_sha256"],
        )
        jobs[k] = pool.submit(
            joint._run_scene,
            scene,
            actor,
            _options(group, report["parking_strength"]),
            args.cache,
            legacy,
        )
    return report, jobs


def _counts(rows: dict, groups: dict) -> dict:
    if rows.keys() != groups.keys():
        raise ValueError("Incomplete scene set.")
    for k, row in rows.items():
        if row["n"] != joint.N:
            raise ValueError(f"Incomplete batch: {k}")
        e = row["first_event_step"]
        row["fall_after_clear_before_goal"] = sum(
            0 < clear < fall and hit == 0 and goal == 0
            for clear, fall, hit, goal in zip(
                e["cleared_obstacle"],
                e["fall"],
                e["collision"],
                e["reached_goal_once"],
                strict=True,
            )
        )
    return {
        g: {
            metric: sum(row[metric] for k, row in rows.items() if groups[k] == g)
            for metric in EVENTS
        }
        for g in GROUPS
    }


def _log(writer: SummaryWriter, report: dict) -> None:
    step = report["iteration"]
    for scope in ("groups", "scenes"):
        for k, row in report[scope].items():
            name = k.removeprefix("dev_")
            for metric in EVENTS:
                writer.add_scalar(f"dev/{name}/{metric}", row[metric], step)
            writer.add_scalar(
                f"dev/{name}/safe_success_pct",
                100 * row["safe_success"] / row["n"],
                step,
            )
    writer.flush()
    print(
        "Completed",
        step,
        {
            g: (r["safe_success"], r["balanced_finish"], r["n"])
            for g, r in report["groups"].items()
        },
        flush=True,
    )


def _finish(batch: tuple[dict, dict[str, Future]], plan: dict, output: Path) -> dict:
    report, jobs = batch
    rows = {k: job.result() for k, job in jobs.items()}
    for k, row in rows.items():
        _paired(row, plan["resets"][k])
    report.update(
        scenes=rows,
        groups=_counts(rows, plan["groups"]),
        exact_initial_state_matched=True,
    )
    joint._write(output / str(report["iteration"]) / "summary.json", report)
    return report


def _resume(out: Path, path: Path, n: int, plan: dict) -> dict:
    report = json.loads(out.read_bytes())
    if (
        report["iteration"] != n
        or report["scene_identity"] != plan["scene_identity"]
        or report["checkpoint_sha256"]
        != hashlib.sha256(path.read_bytes()).hexdigest()
        or report["evaluation_head"] != plan["evaluation_head"]
        or not report["exact_initial_state_matched"]
        or report["groups"] != _counts(report["scenes"], plan["groups"])
    ):
        raise ValueError(f"Stale checkpoint results: {out}")
    for k, row in report["scenes"].items():
        _paired(row, plan["resets"][k])
    return report


def _watch(args, pool, scenes, plan, writer) -> None:
    # Files appear atomically after torch.save. Bound pending work so the
    # watcher can resume at the first missing report without queuing all runs.
    pending = deque()
    depth = max(1, args.workers // len(scenes))
    for n in range(args.start, args.end + 1, args.every):
        path = args.run / "train" / f"model_{n}.pt"
        out = args.output / str(n) / "summary.json"
        while not path.exists():
            if pending:
                _, active = wait(pending[0][1].values(), timeout=args.poll)
                if not active:
                    _log(writer, _finish(pending.popleft(), plan, args.output))
            elif args.once:
                return
            elif (args.run / "training.exit.status").exists():
                raise FileNotFoundError(f"Training exited without {path}")
            else:
                time.sleep(args.poll)
        if out.exists():
            while pending:
                _log(writer, _finish(pending.popleft(), plan, args.output))
            _log(writer, _resume(out, path, n, plan))
            continue
        pending.append(_submit(pool, args, plan, scenes, n, path))
        if len(pending) >= depth:
            _log(writer, _finish(pending.popleft(), plan, args.output))
    while pending:
        _log(writer, _finish(pending.popleft(), plan, args.output))


def main() -> None:
    """Evaluate checkpoints in publication order and resume matching reports."""
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("run", "output", "cache"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--reference", type=Path, default=REFERENCE)
    parser.add_argument("--start", type=int, default=None)
    parser.add_argument("--end", type=int, default=4000)
    parser.add_argument("--every", type=int, default=50)
    parser.add_argument("--workers", type=int, default=18)
    parser.add_argument("--poll", type=float, default=10.0)
    parser.add_argument(
        "--once", action="store_true", help="Stop at first unpublished checkpoint."
    )
    parser.add_argument(
        "--prepare-only",
        action="store_true",
        help="Verify development resets without loading any policy.",
    )
    args = parser.parse_args()
    if args.start is None:
        args.start = args.every
    if (
        min(args.start, args.every, args.workers, args.poll) <= 0
        or args.end < args.start
        or (args.end - args.start) % args.every
    ):
        parser.error(
            "Use positive settings and align --end with --start and --every."
        )
    torch.set_num_threads(1)
    args.cache.mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(
        max_workers=args.workers, mp_context=multiprocessing.get_context("spawn")
    ) as pool:
        scenes, plan = _prepare(args, pool)
        if not args.prepare_only:
            with SummaryWriter(
                str(args.output / "tensorboard"), purge_step=args.start
            ) as writer:
                _watch(args, pool, scenes, plan, writer)


if __name__ == "__main__":
    main()
