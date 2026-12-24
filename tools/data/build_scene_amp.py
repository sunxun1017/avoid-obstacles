"""Build, physically validate and export the scene-aware v6 bank without training."""

from __future__ import annotations

import argparse
import hashlib
import json
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
from functools import partial
from pathlib import Path

import mujoco as mj
import numpy as np
import torch

from embodied_learning.data.amp_features import (
    AMP_KEY_BODY_NAMES,
    extract_amp_observation,
)
from embodied_learning.data.amp_motion_bank import (
    AmpClipMetadata,
    AmpMotionBank,
    save_amp_clip_npz,
    write_amp_manifest,
)
from embodied_learning.data.amp_phase import motion_window
from embodied_learning.data.g1_scene_motion import (
    DT,
    SIDES,
    SUBSTEPS,
    Demo,
    Tracker,
    make_model,
)

NOMINAL = dict(
    noise_level=0.0,
    kp_scale=1.0,
    kd_scale=1.0,
    external_push=False,
    random_rfi=False,
    control_hz=50,
    physics_hz=500,
    foot_friction=0.6,
)


def scenarios() -> list[Demo]:
    """Cover training geometries and the original centered audit fixtures."""
    demos = []
    for side in range(2):
        suffix = "lr"[side]
        # Change swing order for every pair. Keep flat controls on both routes.
        common = dict(
            side=side,
            center=0.0 if not side else -0.30,
            start=-2.2 if not side else -2.55,
            goal=2.2 if not side else 2.10,
        )
        for h in (4, 7, 10, 13, 16):
            demos.append(Demo(f"bar_{h:02}_{suffix}", "bar", (h / 100,), **common))
        for heights in ((8, 10, 8), (10, 12, 10)):
            name = "_".join(f"{h:02}" for h in heights)
            demos.append(
                Demo(
                    f"bars_{name}_{suffix}",
                    "bar",
                    tuple(h / 100 for h in heights),
                    **common,
                )
            )
        roofs = (
            (115, 100),
            (115, 130),
            (120, 130),
            (120, 160),
            (125, 100),
            (125, 130),
            (125, 160),
            (135, 130),
        )
        for h, length in roofs:
            demos.append(
                Demo(
                    f"roof_{h}_{length}_{suffix}",
                    "roof",
                    (h / 100,),
                    length=length / 100,
                    stride=0.21,
                    **common,
                )
            )
        demos.append(Demo(f"flat_{suffix}", "flat", **common))
        demos.append(
            Demo(
                f"flat_fast_{suffix}",
                "flat",
                side=side,
                start=-2.1,
                goal=2.45,
                stride=0.253,
                swing=0.38,
            )
        )
    demos.append(Demo("stand", "stand", start=0, goal=0))
    return demos


class Audit:
    """Inspect the native MuJoCo contact set and shapes at every physics solve."""

    def __init__(self, model: mj.MjModel, demo: Demo) -> None:
        self.model = model
        self.demo = demo
        self.floor = model.geom("floor").id
        self.boxes = [model.geom(f"box{i}").id for i in range(len(demo.boxes))]
        self.colliders = [
            i
            for i in range(model.ngeom)
            if model.geom(i).name.endswith("_collision")
        ]
        self.feet = np.array(
            [
                [model.geom(f"{s}_foot{j}_collision").id for j in range(1, 8)]
                for s in SIDES
            ]
        )
        self.foot_side = {g: i for i, ids in enumerate(self.feet) for g in ids}
        self.head = model.geom("head_collision").id
        self.radius = model.geom_size[self.head, 0]
        self.first_hit = None
        self.contacts = 0
        self.gap = 1.0
        self.nearest = None
        self.saturated = 0
        self.joint_margin = 10.0
        self.min_pelvis = 1.0
        self.steps = 0
        self.outside = False
        self.peak_head = 0.0
        self.head_span = [np.inf, -np.inf]
        self.passed = np.zeros((len(self.boxes), 2), dtype=int)
        self.seen = np.zeros_like(self.passed, dtype=bool)
        self.stand = 0

        self.grounded = np.zeros(2, dtype=bool)

    def observe(self, d: mj.MjData) -> None:
        """Use the positions and contact list from the same pre-integration state."""
        m = self.model
        self.grounded[:] = False
        for contact in d.contact:
            a, b = map(int, contact.geom)
            if self.floor in (a, b):
                foot = b if a == self.floor else a
                if foot in self.foot_side:
                    self.grounded[self.foot_side[foot]] = True
                    continue
            self.contacts += 1
            if self.first_hit is None:
                self.first_hit = dict(
                    t=self.steps * DT / SUBSTEPS,
                    geoms=[m.geom(a).name, m.geom(b).name],
                    pos=contact.pos.tolist(),
                )
        self.steps += 1
        self.min_pelvis = min(self.min_pelvis, d.xpos[1, 2])
        q = d.qpos[7:]
        self.joint_margin = min(
            self.joint_margin,
            (q - m.jnt_range[1:, 0]).min(),
            (m.jnt_range[1:, 1] - q).min(),
        )
        for i, b in enumerate(self.boxes):
            center, half = m.geom_pos[b], m.geom_size[b]
            for g in self.colliders:
                # A bounding sphere only rejects distant pairs. Measure every
                # potential minimum using the actual capsule, sphere or box.
                if (
                    abs(d.geom_xpos[g, 0] - center[0])
                    > half[0] + m.geom_rbound[g] + self.gap
                ):
                    continue
                dist = mj.mj_geomDistance(m, d, g, b, self.gap, None)
                if dist < self.gap:
                    self.gap = dist
                    self.nearest = m.geom(g).name
            if self.demo.kind == "roof":
                x, y, z = d.geom_xpos[self.head]
                if abs(x - center[0]) <= half[0] + self.radius:
                    self.peak_head = max(self.peak_head, z + self.radius)
                    self.outside |= abs(y - center[1]) + self.radius > half[1]
                    self.head_span[0] = min(self.head_span[0], x)
                    self.head_span[1] = max(self.head_span[1], x)
                    if abs(x - center[0]) <= half[0] - self.radius:
                        self.seen[i, :] = True
                if x - self.radius > center[0] + half[0] and self.seen[i].all():
                    self.passed[i, :] = np.where(
                        self.passed[i], self.passed[i], self.steps
                    )
            else:
                ids = self.feet
                axes = d.geom_xmat[ids][:, :, [2, 5]]
                delta = (
                    abs(axes) * m.geom_size[ids, 1, None] + m.geom_size[ids, 0, None]
                )
                points = d.geom_xpos[ids, :2]
                lo = (points - delta).min(axis=1)
                hi = (points + delta).max(axis=1)
                inside = (hi[:, 0] >= center[0] - half[0]) & (
                    lo[:, 0] <= center[0] + half[0]
                )
                self.outside |= np.any(
                    inside
                    & (
                        (lo[:, 1] < center[1] - half[1])
                        | (hi[:, 1] > center[1] + half[1])
                    )
                )
                self.seen[i] |= inside
                past = (lo[:, 0] > center[0] + half[0]) & self.seen[i]
                self.passed[i, past & (self.passed[i] == 0)] = self.steps
        settled = (
            abs(d.qpos[0] - self.demo.goal) < 0.10
            and abs(d.qpos[1]) < 0.10
            and np.linalg.norm(d.qvel[:2]) < 0.12
            and np.linalg.norm(d.qvel[3:6]) < 0.3
            and self.grounded.all()
            and d.xpos[1, 2] > 0.72
            and abs(q[14]) < 0.15
        )
        self.stand = self.stand + 1 if settled else 0

    def summary(self) -> dict:
        """Reject bypasses, incomplete passages, hard limit violations and falls."""
        ok = (
            not self.contacts
            and not self.outside
            and (self.passed > 0).all()
            and self.min_pelvis > (0.72 if self.demo.kind == "flat" else 0.55)
            and self.gap >= 0.01
            and self.stand >= 1500
            and self.joint_margin >= 0
        )
        report = dict(
            **asdict(self.demo),
            boxes=self.demo.boxes,
            accepted=bool(ok),
            samples=self.steps,
            first_hit=self.first_hit,
            forbidden_contacts=self.contacts,
            bypass=bool(self.outside),
            min_gap_m=round(self.gap, 6) if self.boxes else None,
            nearest_geom=self.nearest,
            final_stand_s=round(self.stand * DT / SUBSTEPS, 3),
            min_pelvis_m=round(float(self.min_pelvis), 6),
            joint_limit_margin_rad=round(float(self.joint_margin), 6),
            torque_clipped_steps=self.saturated,
        )
        if self.demo.kind == "bar":
            report["both_feet_clear_s"] = (
                (self.passed - 1) * DT / SUBSTEPS
            ).tolist()
        if self.demo.kind == "roof":
            report["full_head_entered"] = bool(self.seen.all())
            report["head_top_max_m"] = round(float(self.peak_head), 6)
            report["head_travel_m"] = round(
                float(max(0, self.head_span[1] - self.head_span[0])), 5
            )
            report["head_clear_s"] = (int(self.passed[0, 0]) - 1) * DT / SUBSTEPS
        return report


def export_clip(
    demo: Demo,
    folder: Path,
    frames: np.ndarray,
    ground: np.ndarray,
    markers: np.ndarray,
    points: np.ndarray,
) -> AmpClipMetadata:
    """Export measured states, assigning phase by local geometry, never by time."""
    # Skip the static warm-up. No reference positions enter the clip.
    begin = 50 if demo.kind != "stand" else 0
    q, v = np.split(frames[begin:], [36], axis=1)
    key = points[begin:]
    ang = np.empty_like(v[:, 3:6])
    for j in range(len(v)):
        mj.mju_rotVecQuat(ang[j], v[j, 3:6], q[j, 3:7])
    arrays = dict(
        joint_pos=q[:, 7:],
        joint_vel=v[:, 6:],
        root_pos_w=q[:, :3],
        root_quat_wxyz=q[:, 3:7],
        root_lin_vel_w=v[:, :3],
        root_ang_vel_w=ang,
    )
    tensors = {k: torch.tensor(a, dtype=torch.float32) for k, a in arrays.items()}
    obs = extract_amp_observation(
        **tensors, key_body_pos_w=torch.tensor(key, dtype=torch.float32)
    )
    context = np.zeros(len(v), dtype=np.int64)
    weight = np.ones(len(v))
    rear, front = torch.from_numpy(markers[begin:].T)
    for box in demo.boxes:
        x, hx = box["center"][0], box["half_size"][0]
        floor = box["center"][2] - box["half_size"][2]
        roof, bar = motion_window(
            tensors["root_pos_w"][:, 0],
            rear,
            front,
            torch.tensor(x - hx),
            torch.tensor(x + hx),
            torch.tensor(floor),
        )
        context[bar.numpy()] = 2
        context[roof.numpy()] = 1
    weight[(context == 2) & (key[:, :2, 2].max(axis=1) > 0.12)] = 3
    weight[(context == 1) & (np.abs(v[:, 2]) > 0.025)] = 3
    dist = np.hypot(q[:, 0] - demo.goal, q[:, 1])
    context[dist < 0.05 + 0.4 * 0.1 / 0.45] = 3
    weight[(context == 0) & (v[:, 0] < 0.08)] = 0
    weight[(context == 3) & (abs(v[:, 0]) > 0.05)] = 2
    valid = (
        (demo.kind == "flat")
        & (context == 0)
        & (v[:, 0] > 0.23)
        & (dist > 0.6)
        & (q[:, 2] > 0.72)
        & ground[begin:]
        & (np.abs(v[:, 3:6]).max(axis=1) < 0.5)
    )
    if ((context == 0) & ((q[:, 2] < 0.70) | (q[:, 21] > 0.25))).any():
        raise ValueError(f"{demo.name} carries low poses into locomotion.")
    path = f"{demo.name}.npz"
    save_amp_clip_npz(
        folder / path,
        amp_obs=obs.numpy(),
        frame_context=context,
        phase_weight=weight,
        rsi_valid=valid,
        **arrays,
    )
    category = dict(
        bar="low_obstacle", roof="overhead", flat="locomotion", stand="stand"
    )
    return AmpClipMetadata(
        demo.name,
        path,
        category[demo.kind],
        "bipedal",
        len(q),
        50.0,
        "g1_scene_v6",
        sha256=hashlib.sha256((folder / path).read_bytes()).hexdigest(),
    )


def generate(demo: Demo, folder: Path) -> tuple[dict, AmpClipMetadata | None]:
    """Simulate the whole approach, passage, exit and stop with no resets."""
    model = make_model(demo)
    audit = Audit(model, demo)
    tracker = Tracker(model, demo)
    data = tracker.initial_state()
    bodies = [model.body(name).id for name in AMP_KEY_BODY_NAMES]
    frames = []
    points = []
    ground = []
    markers = []
    for j in range(len(tracker.ref) - 1):
        target = tracker.target(data, j)
        frames.append(np.r_[data.qpos, data.qvel])
        points.append(data.xpos[bodies].copy())
        if demo.kind == "roof":
            x = data.geom_xpos[audit.head, 0]
            markers.append([x - audit.radius, x + audit.radius])
        else:
            ids = audit.feet
            x = data.geom_xpos[ids, 0]
            r = (
                abs(data.geom_xmat[ids, 2]) * model.geom_size[ids, 1]
                + model.geom_size[ids, 0]
            )
            markers.append([(x - r).min(), (x + r).max()])
        for sub in range(SUBSTEPS):
            if sub:
                mj.mj_fwdPosition(model, data)
            audit.observe(data)
            audit.saturated += tracker.step(data, target)
            if sub == 0:
                ground.append(audit.grounded.any())
        if data.qpos[2] < 0.48 or not np.isfinite(data.qpos).all():
            break
    report = audit.summary()
    if not report["accepted"]:
        return report, None
    clip = export_clip(
        demo,
        folder,
        np.asarray(frames),
        np.asarray(ground),
        np.asarray(markers),
        np.asarray(points),
    )
    report["sha256"] = clip.sha256
    return report, clip


def main() -> None:
    """Publish a manifest only when all requested traversals passed."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    root = args.output
    if root.exists() and any(root.iterdir()):
        parser.error("Use an empty output directory to avoid mixing banks.")
    root.mkdir(exist_ok=True, parents=True)
    demos = scenarios()
    print("Nominal simulation", json.dumps(NOMINAL), flush=True)
    clips = []
    results = {}
    with ProcessPoolExecutor(args.workers) as pool:
        for report, clip in pool.map(partial(generate, folder=root), demos):
            name = report["name"]
            results[name] = report
            if clip:
                clips.append(clip)
            print(
                name,
                "PASS" if clip else "FAIL",
                report["min_gap_m"],
                report["final_stand_s"],
                report["first_hit"],
                flush=True,
            )
    checks = dict(settings=NOMINAL, mujoco=mj.__version__, clips=results)
    (root / "validation.json").write_text(json.dumps(checks, indent=2) + "\n")
    if len(clips) != len(demos):
        raise SystemExit("Rejected one or more clips. See validation.json.")
    path = root / "manifest.json"
    write_amp_manifest(path, clips)
    bank = AmpMotionBank.from_manifest(path)
    if set(bank.available_contexts) != {0, 1, 2, 3} or not bank.num_valid_rsi:
        raise RuntimeError("Missing scene or reset samples.")
    print(
        len(clips),
        "clips,",
        bank.num_transitions,
        "transitions,",
        bank.num_valid_rsi,
        "eligible RSI frames",
    )


if __name__ == "__main__":
    main()
