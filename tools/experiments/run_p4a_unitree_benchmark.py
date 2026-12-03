"""Run P4a multi-seed Unitree corridor braking calibration and occupancy ablation."""

import argparse
import hashlib
import json
import random
import socket
import subprocess
import sys
import time
from dataclasses import replace
from pathlib import Path
from statistics import median
from unittest.mock import patch

import torch

CODE = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(CODE / "src"))
sys.path.insert(0, str(CODE / "tools/experiments"))

from evaluate_cat_corridor_avoidance import (  # noqa: E402
    SCENARIOS,
    UNITREE_PARAMETERS_SHA,
    UNITREE_POLICY_SHA,
    UNITREE_REVISION,
    UnitreeCorridorActor,
    prepare_fixture,
    run_episode,
)
from train_cat_curriculum import make_env, sha256, write_json  # noqa: E402

from embodied_learning.simulators.mjlab import (  # noqa: E402
    cat_traversal as native_cat,
)

ABLATION_SCENARIOS = {
    "crossing_near": replace(SCENARIOS["crossing"], appearance_step=140),
    "crossing_conflict": SCENARIOS["crossing_conflict"],
    "bypass": SCENARIOS["bypass"],
    "blocked": SCENARIOS["blocked"],
    "crossing_late": replace(SCENARIOS["crossing"], appearance_step=170),
}


def deterministic_pose_offset(seed: int) -> tuple[float, float, float]:
    """Generate a bounded planar/yaw perturbation from the episode seed."""
    rng = random.Random(int(seed))
    dx = rng.uniform(-0.10, 0.10)
    dy = rng.uniform(-0.08, 0.08)
    dyaw = rng.uniform(-0.06, 0.06)
    return (dx, dy, dyaw)


def compact_episode(result: dict, *, seed: int, arm: str, scenario: str) -> dict:
    """Drop heavy per-scan/per-step trace arrays when saving summary records."""
    slim = {k: v for k, v in result.items() if k not in ("trace", "scans")}
    slim["seed"] = seed
    slim["arm"] = arm
    slim["scenario"] = scenario
    return slim


def summarize_braking(records: list[dict]) -> dict:
    """Aggregate P4a-1 braking metrics over a list of blocked episode records."""
    n = len(records)
    quiets = sorted(r["longest_quiet_s"] for r in records)
    travels = [
        r["stop_root_travel_m"]
        for r in records
        if r["stop_root_travel_m"] is not None
    ]
    clears = [
        r["min_robot_fixture_envelope_clearance_m"]
        for r in records
        if r["min_robot_fixture_envelope_clearance_m"] is not None
    ]
    p95_angs = [
        r["post_zero_metrics"]["p95_angular_rad_s"]
        for r in records
        if r["post_zero_metrics"] is not None
    ]
    ds_ratios = [
        r["post_zero_metrics"]["double_support_ratio"]
        for r in records
        if r["post_zero_metrics"] is not None
        and r["post_zero_metrics"]["double_support_ratio"] is not None
    ]
    drifts = [
        r["post_zero_metrics"]["drift_m"]
        for r in records
        if r["post_zero_metrics"] is not None
    ]
    return dict(
        episodes=n,
        collision=sum(1 for r in records if r["collision"]),
        fall=sum(1 for r in records if r["fall"]),
        parked_2s=sum(1 for r in records if r["parked_2s"]),
        longest_quiet_s=dict(
            min=quiets[0],
            median=median(quiets),
            max=quiets[-1],
        ),
        stop_root_travel_m=dict(
            median=median(travels),
            p95=sorted(travels)[int(0.95 * (len(travels) - 1))],
        )
        if travels
        else None,
        min_clearance_m=dict(
            min=min(clears),
            median=median(clears),
        )
        if clears
        else None,
        post_zero_p95_angular_median=median(p95_angs) if p95_angs else None,
        post_zero_double_support_median=median(ds_ratios) if ds_ratios else None,
        post_zero_drift_median_m=median(drifts) if drifts else None,
    )


def summarize_ablation(records: list[dict], scenario_name: str) -> dict:
    """Aggregate P4a-2 metrics for one (scenario, arm) cell."""
    n = len(records)
    clears = [
        r["min_robot_fixture_envelope_clearance_m"]
        for r in records
        if r["min_robot_fixture_envelope_clearance_m"] is not None
    ]
    det_to_dec = [
        r["detection_to_decision_s"]
        for r in records
        if r["detection_to_decision_s"] is not None
    ]
    quiets = [r["longest_quiet_s"] for r in records]
    safe_stop = sum(
        1
        for r in records
        if (not r["arrived"])
        and (not r["collision"])
        and (not r["fall"])
        and r["zero_command_step"] is not None
    )
    out = dict(
        scenario=scenario_name,
        episodes=n,
        arrived=sum(1 for r in records if r["arrived"]),
        collision=sum(1 for r in records if r["collision"]),
        fall=sum(1 for r in records if r["fall"]),
        parked_2s=sum(1 for r in records if r["parked_2s"]),
        safe_stopped=safe_stop,
        slow_then_resumed=sum(1 for r in records if r["slow_then_resumed"]),
        stopped_then_resumed=sum(
            1 for r in records if r.get("stopped_then_resumed", False)
        ),
        min_clearance_m=dict(min=min(clears), median=median(clears))
        if clears
        else None,
        longest_quiet_s_median=median(quiets),
        detection_to_decision_s_median=median(det_to_dec)
        if det_to_dec
        else None,
        event_motions=[
            [e["motion"] for e in r["events"]] for r in records
        ],
    )
    return out


def select_stop_profile(step_sum: dict, ramp_sum: dict) -> str:
    """Pick the better stop profile using pre-specified ranking criteria."""

    def key(s):
        safe = s["episodes"] - s["collision"] - s["fall"]
        travel = (
            s["stop_root_travel_m"]["median"]
            if s["stop_root_travel_m"] is not None
            else 99.0
        )
        return (
            s["parked_2s"],
            safe,
            s["longest_quiet_s"]["median"],
            -travel,
        )

    return "ramp" if key(ramp_sum) > key(step_sum) else "step"


def build_env_and_actor(
    archive: Path,
    output: Path,
    width: float,
    policy_dir: Path,
    device: str,
):
    """Prepare fixture, compile MJLab env once for a corridor, and load actor."""
    root = output / f"corridor-{width:.2f}"
    prepare_fixture(archive, root, width)
    protocol = json.loads((root / "protocol.json").read_text())
    with patch.object(native_cat, "_box_spec", _robot_fixture()):
        env = make_env(
            root,
            9,
            num_envs=1,
            seed=20261201,
            device=device,
            training_disturbance_profile=protocol["training_disturbance_profile"],
        )
    actor = UnitreeCorridorActor(env, policy_dir, 20261201)
    return env, actor


def _robot_fixture():
    from evaluate_cat_corridor_avoidance import robot_fixture

    return robot_fixture


def git_info(
    device: str,
    provenance_json: Path | None = None,
) -> dict:
    """Capture host, GPU, and git/provenance state for reproducibility."""
    gpu_name = (
        torch.cuda.get_device_name(0)
        if device.startswith("cuda") and torch.cuda.is_available()
        else "cpu"
    )
    info = dict(host=socket.gethostname(), gpu_name=gpu_name)
    if provenance_json is not None and provenance_json.exists():
        info["provenance"] = json.loads(provenance_json.read_text())
        return info
    if not (CODE / ".git").exists():
        info.update(git_head=None, dirty=None, diff_sha256=None)
        return info
    head = subprocess.check_output(
        ["git", "-C", str(CODE), "rev-parse", "HEAD"], text=True
    ).strip()
    dirty_status = subprocess.check_output(
        ["git", "-C", str(CODE), "status", "--porcelain"], text=True
    )
    diff_bytes = subprocess.check_output(
        ["git", "-C", str(CODE), "diff"], text=False
    )
    info.update(
        git_head=head,
        dirty=bool(dirty_status.strip()),
        diff_sha256=hashlib.sha256(diff_bytes).hexdigest(),
    )
    return info


def run_smoke(
    archive: Path,
    output: Path,
    policy_dir: Path,
    *,
    device: str,
    apply_pose_jitter: bool,
) -> None:
    """Run a 2-seed blocked smoke test to time episodes and check seed diversity."""
    seeds = [20261201, 20261202]
    env, actor = build_env_and_actor(archive, output, 0.82, policy_dir, device)
    records = []
    try:
        for seed in seeds:
            offset = (
                deterministic_pose_offset(seed)
                if apply_pose_jitter
                else (0.0, 0.0, 0.0)
            )
            for profile in ("step", "ramp"):
                t0 = time.perf_counter()
                res = run_episode(
                    env,
                    actor,
                    SCENARIOS["blocked"],
                    stop_profile=profile,
                    episode_seed=seed,
                    pose_offset=offset,
                )
                dt = time.perf_counter() - t0
                rec = compact_episode(
                    res, seed=seed, arm=profile, scenario="blocked"
                )
                rec["wall_s"] = round(dt, 2)
                records.append(rec)
                print(
                    f"[smoke] seed={seed} profile={profile} wall={dt:.2f}s "
                    f"init_xy={rec['initial_root_xy']} "
                    f"yaw={rec['initial_root_yaw']:.4f} "
                    f"parked={rec['parked_2s']} "
                    f"quiet={rec['longest_quiet_s']:.2f}s "
                    f"col={rec['collision']} fall={rec['fall']}",
                    flush=True,
                )
    finally:
        env.close()
    write_json(output / "smoke.json", dict(records=records))


def run_full(
    archive: Path,
    output: Path,
    policy_dir: Path,
    *,
    device: str,
    num_seeds: int,
    apply_pose_jitter: bool,
    provenance_json: Path | None = None,
    reuse_existing: bool = False,
    lock_stop_profile: str | None = None,
) -> None:
    """Run P4a-1 braking calibration followed by P4a-2 occupancy ablation."""
    seeds = [20261201 + i for i in range(num_seeds)]
    ep_dir = output / "episodes"
    ep_dir.mkdir(parents=True, exist_ok=True)

    def _load_or_run(ep_path: Path, expected_stop_profile: str, run_fn):
        if reuse_existing and ep_path.exists():
            res = json.loads(ep_path.read_text())
            if res.get("stop_profile") != expected_stop_profile:
                found = res.get("stop_profile")
                raise ValueError(
                    f"Existing {ep_path} has stop_profile={found}, "
                    f"expected {expected_stop_profile}"
                )
            return res
        res = run_fn()
        write_json(ep_path, res)
        return res

    checks = dict(
        **git_info(device, provenance_json),
        device=device,
        unitree_revision=UNITREE_REVISION,
        unitree_policy_sha256=sha256(policy_dir / "policy.onnx"),
        unitree_parameters_sha256=sha256(policy_dir / "deploy.yaml"),
        expected_policy_sha256=UNITREE_POLICY_SHA,
        expected_parameters_sha256=UNITREE_PARAMETERS_SHA,
        seeds=seeds,
        apply_pose_jitter=apply_pose_jitter,
        reuse_existing=reuse_existing,
        lock_stop_profile=lock_stop_profile,
        sim_settings=dict(
            noise_level=0.0,
            kp_scale=1.0,
            kd_scale=1.0,
            rfi_scale=0.0,
            external_push=False,
        ),
        pairing_checks=[],
    )

    # P4a-1: Multi-seed braking calibration on narrow corridor (0.82 m).
    narrow_env = None
    narrow_actor = None

    def _ensure_narrow():
        nonlocal narrow_env, narrow_actor
        if narrow_env is None:
            narrow_env, narrow_actor = build_env_and_actor(
                archive, output, 0.82, policy_dir, device
            )
        return narrow_env, narrow_actor

    p4a1_records: dict[str, list[dict]] = {"step": [], "ramp": []}
    try:
        for seed in seeds:
            offset = (
                deterministic_pose_offset(seed)
                if apply_pose_jitter
                else (0.0, 0.0, 0.0)
            )
            poses = {}
            for profile in ("step", "ramp"):
                ep_path = ep_dir / f"p4a1_blocked_{profile}_{seed}.json"
                res = _load_or_run(
                    ep_path,
                    profile,
                    lambda p=profile, s=seed, o=offset: run_episode(
                        *_ensure_narrow(),
                        SCENARIOS["blocked"],
                        stop_profile=p,
                        episode_seed=s,
                        pose_offset=o,
                    ),
                )
                rec = compact_episode(
                    res, seed=seed, arm=profile, scenario="blocked"
                )
                p4a1_records[profile].append(rec)
                poses[profile] = (rec["initial_root_xy"], rec["initial_root_yaw"])
            assert poses["step"] == poses["ramp"], f"P4a-1 pose mismatch {seed}"
            checks["pairing_checks"].append(
                dict(
                    stage="p4a1",
                    scenario="blocked",
                    seed=seed,
                    initial_root_xy=poses["step"][0],
                    initial_root_yaw=poses["step"][1],
                    exact_match=True,
                )
            )
            step_last = p4a1_records["step"][-1]
            ramp_last = p4a1_records["ramp"][-1]
            print(
                f"[P4a-1] seed={seed} "
                f"step(q={step_last['longest_quiet_s']:.2f}s,"
                f"p={step_last['parked_2s']}) vs "
                f"ramp(q={ramp_last['longest_quiet_s']:.2f}s,"
                f"p={ramp_last['parked_2s']})",
                flush=True,
            )

        step_sum = summarize_braking(p4a1_records["step"])
        ramp_sum = summarize_braking(p4a1_records["ramp"])
        locked_profile = lock_stop_profile or select_stop_profile(step_sum, ramp_sum)
        print(f"[P4a-1] locked stop_profile={locked_profile}", flush=True)

        # P4a-2 narrow scenario ("blocked"): reuse narrow_env if needed.
        p4a2_results: dict[str, dict[str, list[dict]]] = {
            name: {"predicted": [], "instant": [], "direct": []}
            for name in ABLATION_SCENARIOS
        }
        for seed in seeds:
            offset = (
                deterministic_pose_offset(seed)
                if apply_pose_jitter
                else (0.0, 0.0, 0.0)
            )
            arm_poses = {}
            for arm, enabled, occ in (
                ("predicted", True, "predicted"),
                ("instant", True, "instant"),
                ("direct", False, "predicted"),
            ):
                ep_path = ep_dir / f"p4a2_blocked_{arm}_{seed}.json"
                if arm == "predicted":
                    # Reuse identical P4a-1 run under locked_profile for blocked.
                    full_path = ep_dir / f"p4a1_blocked_{locked_profile}_{seed}.json"
                    res = json.loads(full_path.read_text())
                    if not ep_path.exists():
                        write_json(ep_path, res)
                else:
                    res = _load_or_run(
                        ep_path,
                        locked_profile,
                        lambda e=enabled, oc=occ, s=seed, o=offset: run_episode(
                            *_ensure_narrow(),
                            ABLATION_SCENARIOS["blocked"],
                            planner_enabled=e,
                            occupancy_mode=oc,
                            stop_profile=locked_profile,
                            episode_seed=s,
                            pose_offset=o,
                        ),
                    )
                rec = compact_episode(res, seed=seed, arm=arm, scenario="blocked")
                p4a2_results["blocked"][arm].append(rec)
                arm_poses[arm] = (
                    tuple(rec["initial_root_xy"]),
                    rec["initial_root_yaw"],
                )
            assert len(set(arm_poses.values())) == 1, f"Pose mismatch {seed}"
            checks["pairing_checks"].append(
                dict(
                    stage="p4a2",
                    scenario="blocked",
                    seed=seed,
                    initial_root_xy=list(arm_poses["predicted"][0]),
                    initial_root_yaw=arm_poses["predicted"][1],
                    exact_match=True,
                )
            )
    finally:
        if narrow_env is not None:
            narrow_env.close()

    # P4a-2 wide corridor scenarios (1.90 m): compile lazily only if needed!
    wide_env = None
    wide_actor = None

    def _ensure_wide():
        nonlocal wide_env, wide_actor
        if wide_env is None:
            wide_env, wide_actor = build_env_and_actor(
                archive, output, 1.90, policy_dir, device
            )
        return wide_env, wide_actor

    try:
        for scen_name in (
            "crossing_near",
            "crossing_conflict",
            "bypass",
            "crossing_late",
        ):
            scen = ABLATION_SCENARIOS[scen_name]
            for seed in seeds:
                offset = (
                    deterministic_pose_offset(seed)
                    if apply_pose_jitter
                    else (0.0, 0.0, 0.0)
                )
                arm_poses = {}
                for arm, enabled, occ in (
                    ("predicted", True, "predicted"),
                    ("instant", True, "instant"),
                    ("direct", False, "predicted"),
                ):
                    ep_path = ep_dir / f"p4a2_{scen_name}_{arm}_{seed}.json"
                    def _run_wide(
                        sc=scen, e=enabled, oc=occ, s=seed, o=offset
                    ):
                        return run_episode(
                            *_ensure_wide(),
                            sc,
                            planner_enabled=e,
                            occupancy_mode=oc,
                            stop_profile=locked_profile,
                            episode_seed=s,
                            pose_offset=o,
                        )

                    res = _load_or_run(ep_path, locked_profile, _run_wide)
                    rec = compact_episode(
                        res, seed=seed, arm=arm, scenario=scen_name
                    )
                    p4a2_results[scen_name][arm].append(rec)
                    arm_poses[arm] = (
                        tuple(rec["initial_root_xy"]),
                        rec["initial_root_yaw"],
                    )
                assert len(set(arm_poses.values())) == 1, (
                    f"Pose mismatch {scen_name} {seed}"
                )
                checks["pairing_checks"].append(
                    dict(
                        stage="p4a2",
                        scenario=scen_name,
                        seed=seed,
                        initial_root_xy=list(arm_poses["predicted"][0]),
                        initial_root_yaw=arm_poses["predicted"][1],
                        exact_match=True,
                    )
                )
                print(
                    f"[P4a-2] {scen_name} seed={seed} "
                    f"pred=(arr={p4a2_results[scen_name]['predicted'][-1]['arrived']},"
                    f"col={p4a2_results[scen_name]['predicted'][-1]['collision']}) "
                    f"inst=(arr={p4a2_results[scen_name]['instant'][-1]['arrived']},"
                    f"col={p4a2_results[scen_name]['instant'][-1]['collision']}) "
                    f"dir=(arr={p4a2_results[scen_name]['direct'][-1]['arrived']},"
                    f"col={p4a2_results[scen_name]['direct'][-1]['collision']})",
                    flush=True,
                )
    finally:
        if wide_env is not None:
            wide_env.close()

    unique_poses = {
        (tuple(c["initial_root_xy"]), c["initial_root_yaw"])
        for c in checks["pairing_checks"]
    }
    checks["distinct_initial_poses"] = len(unique_poses)
    checks["all_paired_exact"] = all(
        c["exact_match"] for c in checks["pairing_checks"]
    )

    summary = dict(
        p4a1_braking=dict(
            step=step_sum,
            ramp=ramp_sum,
            locked_stop_profile=locked_profile,
        ),
        p4a2_ablation={
            scen_name: {
                arm: summarize_ablation(recs, scen_name)
                for arm, recs in arms.items()
            }
            for scen_name, arms in p4a2_results.items()
        },
    )
    write_json(output / "checks.json", checks)
    write_json(output / "summary.json", summary)
    print(json.dumps(summary, indent=2), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--archive",
        type=Path,
        default=CODE / "runs/g1-cat-paired-routes-20261120",
    )
    parser.add_argument(
        "--unitree-policy-dir",
        type=Path,
        default=CODE / "runs/g1-unitree-velocity-corridor-20261125/upstream",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=CODE / "runs/g1-p4a-unitree-corridor-20261203",
    )
    parser.add_argument(
        "--stage",
        choices=("smoke", "full"),
        required=True,
    )
    parser.add_argument("--seeds", type=int, default=8)
    parser.add_argument(
        "--device",
        default="cuda:0" if torch.cuda.is_available() else "cpu",
        help="Simulation device (defaults to cuda:0 if available).",
    )
    parser.add_argument(
        "--pose-jitter",
        action="store_true",
        help="Add deterministic per-seed initial XY/yaw variation.",
    )
    parser.add_argument(
        "--provenance-json",
        type=Path,
        default=None,
        help="Optional local provenance metadata JSON for remote runs.",
    )
    parser.add_argument(
        "--reuse-existing",
        action="store_true",
        help="Reuse existing matching episode JSONs in output/episodes.",
    )
    parser.add_argument(
        "--lock-stop-profile",
        choices=("step", "ramp"),
        default=None,
        help="Use a pre-locked stop profile for P4a-2 instead of re-selecting.",
    )
    args = parser.parse_args()
    torch.set_num_threads(2)
    args.archive = args.archive.resolve()
    args.unitree_policy_dir = args.unitree_policy_dir.resolve()
    args.output = args.output.resolve()
    if args.provenance_json is not None:
        args.provenance_json = args.provenance_json.resolve()
    if args.stage == "smoke":
        run_smoke(
            args.archive,
            args.output,
            args.unitree_policy_dir,
            device=args.device,
            apply_pose_jitter=args.pose_jitter,
        )
    else:
        run_full(
            args.archive,
            args.output,
            args.unitree_policy_dir,
            device=args.device,
            num_seeds=args.seeds,
            apply_pose_jitter=args.pose_jitter,
            provenance_json=args.provenance_json,
            reuse_existing=args.reuse_existing,
            lock_stop_profile=args.lock_stop_profile,
        )


if __name__ == "__main__":
    main()
