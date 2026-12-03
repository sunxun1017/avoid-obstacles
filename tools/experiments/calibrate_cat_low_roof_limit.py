"""Calibrate 12-DoF G1 kinematic and closed-loop low-roof height limits."""

# ruff: noqa: E402
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import mujoco
import numpy as np
import torch

CODE = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(CODE / "src"))
sys.path.insert(0, str(CODE / "tools/experiments"))

from train_cat_curriculum import (
    config as ppo_config,
)
from train_cat_curriculum import (
    contract as build_contract,
)
from train_cat_curriculum import (
    make_env,
    sha256,
    write_json,
)

from embodied_learning.data.field_scenes import load_scene_manifest
from embodied_learning.policies.field_policy import load_teacher
from embodied_learning.protocols.imitation import PolicyContract
from embodied_learning.robots.g1 import CAT_DEFAULT_JOINTS, CAT_JOINT_NAMES
from embodied_learning.tasks.cat_curriculum import validate_transfer
from embodied_learning.tasks.cat_foot_guidance import prepare_foot_cache
from embodied_learning.tasks.field_assets import load_field_cache, prepare_fields

HEIGHTS_M = (1.40, 1.35, 1.30, 1.25, 1.22, 1.18)
CORRIDOR_WIDTH_M = 2.20
ROOF_LENGTH_M = 1.30
ROOF_THICKNESS_M = 0.14
FLAGS = (
    "fall",
    "physical_collision",
    "prohibited_contact",
    "collision",
    "invalid",
    "timeout",
)


def calibrate_kinematic_lower_bound() -> dict:
    """Sweep symmetric bilateral knee flexion on CPU MuJoCo with locked waist."""
    from mjlab.tasks.velocity.config.g1.env_cfgs import unitree_g1_flat_env_cfg

    cfg = unitree_g1_flat_env_cfg()
    model = cfg.scene.entities["robot"].spec_fn().compile()
    data = mujoco.MjData(model)

    jnt_idx = {model.joint(i).name: i for i in range(model.njnt)}
    qpos_adr = {
        name: int(model.joint(idx).qposadr[0]) for name, idx in jnt_idx.items()
    }
    defaults = dict(zip(CAT_JOINT_NAMES, CAT_DEFAULT_JOINTS, strict=True))
    head_id = model.geom("head_collision").id
    head_radius = float(model.geom_size[head_id, 0])
    foot_ids = [
        i
        for i in range(model.ngeom)
        if ("foot" in model.geom(i).name and "collision" in model.geom(i).name)
    ]
    knee_ids = [model.geom(f"{s}_shin_collision").id for s in ("left", "right")]
    pelvis_id = model.body("pelvis").id

    knee_max = float(model.jnt_range[jnt_idx["left_knee_joint"], 1])
    ankle_range = model.jnt_range[jnt_idx["left_ankle_pitch_joint"]]
    hip_range = model.jnt_range[jnt_idx["left_hip_pitch_joint"]]

    sweeps = []
    for knee in np.arange(0.30, knee_max + 1e-6, 0.05):
        mujoco.mj_resetData(model, data)
        for name, value in defaults.items():
            data.qpos[qpos_adr[name]] = value
        hip_raw = -0.5 * float(knee)
        ankle_raw = -0.5 * float(knee)
        hip = float(np.clip(hip_raw, hip_range[0], hip_range[1]))
        ankle = float(np.clip(ankle_raw, ankle_range[0], ankle_range[1]))
        for side in ("left", "right"):
            data.qpos[qpos_adr[f"{side}_knee_joint"]] = float(knee)
            data.qpos[qpos_adr[f"{side}_hip_pitch_joint"]] = hip
            data.qpos[qpos_adr[f"{side}_ankle_pitch_joint"]] = ankle
        data.qpos[2] = 0.8
        data.qpos[3:7] = (1.0, 0.0, 0.0, 0.0)
        mujoco.mj_fwdPosition(model, data)
        # Align the lowest foot collision sphere/capsule surface to floor z=0.
        foot_min_z = float((data.geom_xpos[foot_ids, 2] - 0.01).min())
        data.qpos[2] -= foot_min_z
        mujoco.mj_fwdPosition(model, data)
        head_top = float(data.geom_xpos[head_id, 2] + head_radius)
        pelvis_z = float(data.xpos[pelvis_id, 2])
        shin_min_z = float((data.geom_xpos[knee_ids, 2] - 0.045).min())
        ankle_saturated = ankle_raw < float(ankle_range[0])
        sweeps.append(
            dict(
                knee_rad=round(float(knee), 3),
                hip_pitch_rad=round(hip, 4),
                ankle_pitch_rad=round(ankle, 4),
                ankle_saturated=ankle_saturated,
                knee_saturated=bool(knee >= knee_max - 1e-4),
                head_top_m=round(head_top, 4),
                pelvis_z_m=round(pelvis_z, 4),
                shin_min_z_m=round(shin_min_z, 4),
                ground_clear=bool(shin_min_z > 0.02),
            )
        )
    valid = [s for s in sweeps if s["ground_clear"] and not s["ankle_saturated"]]
    min_all = min(sweeps, key=lambda s: s["head_top_m"])
    min_unsat = min(valid, key=lambda s: s["head_top_m"]) if valid else min_all
    return dict(
        head_radius_m=head_radius,
        waist_locked_rad=(0.0, 0.0, 0.0),
        knee_max_rad=round(knee_max, 4),
        ankle_min_rad=round(float(ankle_range[0]), 4),
        min_head_top_before_ankle_saturation=min_unsat,
        min_head_top_at_knee_limit=min_all,
        samples=sweeps,
    )


def prepare_height_scene(archive: Path, root: Path, height_m: float) -> Path:
    """Build a wide-corridor low-roof field scene matching CAT stage 9."""
    benchmark = archive / "experiment"
    stage = root / "stages/9"
    stage.mkdir(parents=True, exist_ok=True)
    settings = json.loads((benchmark / "stages/9/config.json").read_text())
    wall_y = CORRIDOR_WIDTH_M / 2 + 0.06
    roof_z = height_m + ROOF_THICKNESS_M / 2
    settings["scenes"][0].update(
        id="hurdle_crouch",
        origin=[-2.8, -1.4, -0.2],
        shape=[141, 71, 51],
        voxel_size=0.04,
        starts=[[-2.40, -0.06, 0.8], [-2.40, 0.06, 0.8]],
        goals=[[2.38, 0.0, 0.8]],
        boxes=[
            {"center": [0.0, -wall_y, 0.80], "half_size": [1.60, 0.06, 0.80]},
            {"center": [0.0, wall_y, 0.80], "half_size": [1.60, 0.06, 0.80]},
            {
                "center": [0.0, 0.0, roof_z],
                "half_size": [
                    ROOF_LENGTH_M / 2,
                    CORRIDOR_WIDTH_M / 2 + 0.12,
                    ROOF_THICKNESS_M / 2,
                ],
            },
        ],
    )
    protocol_bytes = (benchmark / "protocol.json").read_bytes()
    path = stage / "config.json"
    if (stage / "assets.json").exists():
        if (
            json.loads(path.read_text()) != settings
            or (root / "protocol.json").read_bytes() != protocol_bytes
        ):
            raise ValueError("Existing calibration scene settings differ.")
        return root
    (root / "protocol.json").write_bytes(protocol_bytes)
    write_json(path, settings)
    protocol = json.loads(protocol_bytes)
    manifest = load_scene_manifest(path)
    fields, feet = stage / "fields", stage / "foot_fields"
    prepare_fields(manifest, fields, source_profile=settings["source_profile"])
    base = load_field_cache(
        fields / "manifest.json",
        manifest,
        device="cpu",
        source_profile=settings["source_profile"],
    )
    bank = prepare_foot_cache(
        base, manifest, feet, radius=protocol["foot_radius_m"]
    )
    write_json(
        stage / "assets.json",
        dict(
            fields=str(fields),
            foot_fields=str(feet),
            config_sha256=sha256(path),
            composite_cache_identity=bank.cache_identity,
        ),
    )
    return root


@torch.inference_mode()
def evaluate_height(
    archive: Path,
    scene_root: Path,
    height_m: float,
    *,
    num_envs: int,
    seed: int,
    device: str,
) -> dict:
    """Run closed-loop frozen CAT evaluation on one clean low-roof height."""
    protocol = json.loads((scene_root / "protocol.json").read_text())
    env = make_env(
        scene_root,
        9,
        num_envs=num_envs,
        seed=seed,
        training=False,
        device=device,
        training_disturbance_profile=protocol["training_disturbance_profile"],
    )
    try:
        checkpoint = archive / "inputs/latest.pt"
        saved = torch.load(checkpoint, map_location="cpu", weights_only=False)
        expected = build_contract(env, ppo_config(protocol, 1)).to_dict()
        expected["schema"]["scene_names"] = saved["field_contract"]["schema"][
            "scene_names"
        ]
        validate_transfer(
            saved["field_contract"],
            expected,
            saved["curriculum"],
            dict(
                env.curriculum_metadata,
                stage=20,
                experiment=protocol["experiment"],
            ),
            evaluation=True,
        )
        actor = load_teacher(
            checkpoint,
            expected_contract=PolicyContract.from_dict(saved["field_contract"]),
            device=device,
        )
        state = env.cat_state
        native = env.unwrapped
        head_id = native.sim.mj_model.geom("robot/head_collision").id
        head_radius = float(native.sim.mj_model.geom_size[head_id, 0])
        torch.manual_seed(seed)
        state.allowed = (0,)
        env.reset_slots(torch.arange(num_envs, device=env.device))
        state.push_interval.fill_(100000)

        roof_front = -ROOF_LENGTH_M / 2
        roof_back = ROOF_LENGTH_M / 2
        active = np.ones(num_envs, dtype=bool)
        frames = []
        saved_step = None
        old_refresh = state.refresh

        def refresh(payload, controller, lengths, common):
            nonlocal saved_step
            fresh = state._last_common != common
            valid = active & (~state.initial).cpu().numpy() if fresh else None
            old_refresh(payload, controller, lengths, common)
            if fresh and valid.any():
                head_xyz = (
                    native.sim.data.geom_xpos[:, head_id]
                    - native.scene.env_origins
                )
                saved_step = dict(
                    valid=valid.copy(),
                    root=payload["root_position"].cpu().numpy().copy(),
                    head=head_xyz.cpu().numpy().copy(),
                    flags=torch.stack(
                        [state.saved_outcomes[k] for k in FLAGS], 1
                    )
                    .cpu()
                    .numpy()
                    .copy(),
                )

        state.refresh = refresh
        obs = env.get_observations()
        for _ in range(1000):
            state.push_interval.fill_(100000)
            saved_step = None
            obs, _, done, _ = env.step(actor.predict(obs))
            assert saved_step is not None
            frames.append(saved_step)
            goal = np.linalg.norm(
                saved_step["root"][:, :2] - np.array([2.38, 0.0]), axis=1
            ) <= 0.10
            ended = (
                goal
                | saved_step["flags"][:, :5].any(axis=1)
                | done.cpu().numpy().astype(bool)
            )
            active &= ~ended
            if not active.any():
                break
    finally:
        env.close()

    valid_arr = np.stack([f["valid"] for f in frames])
    root_arr = np.stack([f["root"] for f in frames])
    head_arr = np.stack([f["head"] for f in frames])
    flags_arr = np.stack([f["flags"] for f in frames])

    rows = []
    for slot in range(num_envs):
        mask = valid_arr[:, slot]
        roots = root_arr[mask, slot]
        heads = head_arr[mask, slot]
        flags = flags_arr[mask, slot]
        goal = np.linalg.norm(roots[:, :2] - np.array([2.38, 0.0]), axis=1) <= 0.10
        arrived = bool(goal.any())
        end = int(np.flatnonzero(goal)[0]) + 1 if arrived else len(roots)
        roots, heads, flags = roots[:end], heads[:end], flags[:end]
        collision = bool(flags[:, 1:4].any())
        fall = bool(flags[:, 0].any())
        invalid = bool(flags[:, 4].any())
        head_top = heads[:, 2] + head_radius
        head_lead = heads[:, 0] + head_radius
        head_trail = heads[:, 0] - head_radius
        pre_fail = np.ones(len(flags), dtype=bool)
        bad_idx = np.flatnonzero(flags[:, :5].any(axis=1))
        if len(bad_idx):
            pre_fail[bad_idx[0] :] = False
        reached_front = bool((head_lead[pre_fail] >= roof_front).any())
        safe_head_inside = bool((head_trail[pre_fail] > roof_front).any())
        under = (
            (head_lead >= roof_front)
            & (head_trail <= roof_back)
            & pre_fail
        )
        entry_idx = np.flatnonzero((head_lead >= roof_front) & pre_fail)
        entry_top = float(head_top[entry_idx[0]]) if len(entry_idx) else None
        under_min = float(head_top[under].min()) if under.any() else None
        ep_min = float(head_top[pre_fail].min()) if pre_fail.any() else None
        contact_kind = "none"
        if fall:
            contact_kind = "fall"
        elif collision and len(bad_idx):
            idx = int(bad_idx[0])
            near_roof = head_lead[idx] >= roof_front - 0.08
            if near_roof and head_top[idx] >= height_m - 0.08:
                contact_kind = "roof"
            else:
                contact_kind = "other"
        rows.append(
            dict(
                slot=slot,
                success=bool(arrived and not (collision or fall or invalid)),
                arrived=arrived,
                collision=collision,
                fall=fall,
                reached_front=reached_front,
                safe_head_inside=safe_head_inside,
                entry_head_top_m=entry_top,
                under_roof_min_head_top_m=under_min,
                episode_min_head_top_m=ep_min,
                first_contact=contact_kind,
            )
        )

    entry_tops = [
        r["entry_head_top_m"] for r in rows if r["entry_head_top_m"] is not None
    ]
    ep_mins = [
        r["episode_min_head_top_m"]
        for r in rows
        if r["episode_min_head_top_m"] is not None
    ]
    under_mins = [
        r["under_roof_min_head_top_m"]
        for r in rows
        if r["under_roof_min_head_top_m"] is not None
    ]
    return dict(
        height_m=height_m,
        episodes=num_envs,
        success=sum(1 for r in rows if r["success"]),
        collision=sum(1 for r in rows if r["collision"]),
        fall=sum(1 for r in rows if r["fall"]),
        reached_front=sum(1 for r in rows if r["reached_front"]),
        safe_head_inside=sum(1 for r in rows if r["safe_head_inside"]),
        entry_head_top_m=dict(
            min=round(min(entry_tops), 4),
            median=round(float(np.median(entry_tops)), 4),
            max=round(max(entry_tops), 4),
        )
        if entry_tops
        else None,
        under_roof_min_head_top_m=dict(
            min=round(min(under_mins), 4),
            median=round(float(np.median(under_mins)), 4),
        )
        if under_mins
        else None,
        episode_min_head_top_m=dict(
            min=round(min(ep_mins), 4),
            median=round(float(np.median(ep_mins)), 4),
        )
        if ep_mins
        else None,
        first_contact_counts={
            k: sum(1 for r in rows if r["first_contact"] == k)
            for k in ("none", "roof", "fall", "other")
        },
        rows=rows,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--archive",
        type=Path,
        default=CODE / "runs/g1-cat-paired-routes-20261120",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=CODE / "runs/g1-cat-low-roof-calibration-20261203",
    )
    parser.add_argument("--episodes", type=int, default=16)
    parser.add_argument("--seed", type=int, default=20261203)
    parser.add_argument(
        "--device",
        default="cuda:0" if torch.cuda.is_available() else "cpu",
    )
    args = parser.parse_args()
    args.archive = args.archive.resolve()
    args.output = args.output.resolve()
    args.output.mkdir(parents=True, exist_ok=True)

    kinematic = calibrate_kinematic_lower_bound()
    dynamic = []
    for height_m in HEIGHTS_M:
        cm = int(round(height_m * 100))
        scene_root = prepare_height_scene(
            args.archive, args.output / f"scenes/h_{cm}", height_m
        )
        res = evaluate_height(
            args.archive,
            scene_root,
            height_m,
            num_envs=args.episodes,
            seed=args.seed,
            device=args.device,
        )
        dynamic.append(res)
        compact = {k: v for k, v in res.items() if k != "rows"}
        print(json.dumps(compact), flush=True)

    report = dict(
        checkpoint=str(args.archive / "inputs/latest.pt"),
        checkpoint_sha256=sha256(args.archive / "inputs/latest.pt"),
        corridor_width_m=CORRIDOR_WIDTH_M,
        roof_length_m=ROOF_LENGTH_M,
        device=args.device,
        seed=args.seed,
        kinematic={k: v for k, v in kinematic.items() if k != "samples"},
        kinematic_samples=kinematic["samples"],
        dynamic=[{k: v for k, v in r.items() if k != "rows"} for r in dynamic],
        dynamic_rows={str(r["height_m"]): r["rows"] for r in dynamic},
    )
    write_json(args.output / "summary.json", report)


if __name__ == "__main__":
    main()
