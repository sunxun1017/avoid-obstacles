"""Collect causal action labels and physically validated resets on train layouts."""

from __future__ import annotations

import argparse
import hashlib
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import mujoco as mj
import numpy as np

from embodied_learning.data.field_scenes import FieldScene, load_scene_manifest
from embodied_learning.data.g1_scene_motion import (
    SUBSTEPS,
    Demo,
    Tracker,
    make_model,
)
from embodied_learning.simulators.mjlab.amp_control import (
    AMP_DEFAULT_JOINTS,
    AMP_V6_ACTION_SCALE,
)
from tools.data.build_scene_amp import NOMINAL, Audit
from tools.experiments.train_amp_traversal import build_phase2_manifest


def _route(scene: FieldScene, variant: int) -> Demo:
    boxes = scene.boxes
    roof = bool(boxes and boxes[0].center[2] > 0.6)
    heights = tuple(
        b.center[2] - b.half_size[2] if roof else b.half_size[2] * 2 for b in boxes
    )
    demo = Demo(
        f"{scene.id}_{variant}",
        "roof" if roof else "bar" if boxes else "flat",
        heights,
        center=boxes[len(boxes) // 2].center[0] if boxes else 0.0,
        length=boxes[0].half_size[0] * 2 if roof else 1.3,
        start=scene.starts[variant % 4][0],
        goal=scene.goals[variant // 2 % 2][0],
        side=variant % 2,
        stride=0.21 if roof else 0.235,
    )
    for b, actual in zip(boxes, demo.boxes, strict=True):
        np.testing.assert_allclose(
            [b.center, b.half_size],
            [actual["center"], actual["half_size"]],
            rtol=0,
            atol=1e-7,
        )
    return demo


def _collect(job: tuple[int, FieldScene, int]) -> tuple[dict, dict]:
    sid, scene, variant = job
    demo = _route(scene, variant)
    model = make_model(demo)
    tracker = Tracker(model, demo)
    audit = Audit(model, demo)
    data = tracker.initial_state()
    frames = []
    for j in range(len(tracker.ref) - 1):
        target = tracker.target(data, j)
        action = (target - AMP_DEFAULT_JOINTS) / AMP_V6_ACTION_SCALE
        ang = np.empty(3)
        mj.mju_rotVecQuat(ang, data.qvel[3:6], data.qpos[3:7])
        frames.append(
            np.r_[
                data.qpos[:7],
                data.qvel[:3],
                ang,
                data.qpos[7:],
                data.qvel[6:],
                action,
            ]
        )
        for sub in range(SUBSTEPS):
            if sub:
                mj.mj_fwdPosition(model, data)
            audit.observe(data)
            audit.saturated += tracker.step(data, target)
        if data.qpos[2] < 0.48 or not np.isfinite(data.qpos).all():
            break
    report = audit.summary()
    if not report["accepted"]:
        return report, {}
    arr = np.asarray(frames, dtype=np.float32)
    # The label is the target applied AFTER each state. Derive the action
    # history by indexing within this same sequence at load time.
    t = np.arange(len(arr))
    phase = np.zeros(len(arr), dtype=np.int64)
    if demo.kind == "bar":
        for times in report["both_feet_clear_s"]:
            first, last = np.sort(times) * 50
            phase[(t >= first - 58) & (t < first - 25)] = 1
            phase[(t >= first - 25) & (t < first)] = 2
            phase[(t >= first) & (t <= last + 12)] = 3
    if demo.kind == "roof":
        edge = demo.center - demo.length / 2
        leave = report["head_clear_s"] * 50
        phase[(arr[:, 0] >= edge - 0.78) & (arr[:, 0] < edge)] = 1
        phase[(arr[:, 0] >= edge) & (t < leave - 20)] = 2
        phase[(t >= leave - 20) & (t <= leave + 60)] = 3
    if not scene.boxes:
        phase[(t >= 100) & (arr[:, 0] < demo.goal - 0.55)] = 4
    return report, dict(
        frames=arr,
        scene=np.full(len(t), sid),
        goal=np.full(len(t), variant // 2 % 2),
        phase=phase,
        step=t,
    )


def main() -> None:
    """Write one checked control bank for each specialist."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    root = args.output
    root.mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(args.workers) as pool:
        for key in ("hurdle_step", "roof"):
            manifest = load_scene_manifest(
                build_phase2_manifest(root / f"{key}.json", "train", key, v6=True)
            )
            jobs = [
                (i, s, v) for i, s in enumerate(manifest.scenes) for v in range(4)
            ]
            rows = []
            records = []
            for report, block in pool.map(_collect, jobs):
                records.append(report)
                if block:
                    rows.append(block)
                print(
                    report["name"],
                    report["accepted"],
                    report["min_gap_m"],
                    flush=True,
                )
            if not rows:
                raise ValueError("No valid routes.")
            merged = {k: np.concatenate([b[k] for b in rows]) for k in rows[0]}
            path = root / f"{key}.npz"
            if set(merged["scene"].tolist()) != set(range(len(manifest.scenes))):
                raise ValueError("Incomplete train layout coverage.")
            np.savez_compressed(path, identity=manifest.identity, **merged)
            info = dict(
                settings=NOMINAL,
                specialist=key,
                identity=manifest.identity,
                split="train",
                sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                count=len(merged["step"]),
                accepted=len(rows),
                audit=records,
            )
            (root / f"{key}_audit.json").write_text(
                json.dumps(info, indent=2) + "\n"
            )
            print(key, info["count"], info["accepted"], info["sha256"], flush=True)


if __name__ == "__main__":
    main()
