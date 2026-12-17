"""Prepare, smoke-test, train, and evaluate P2a hurdle specialist (Stage 2)."""

# ruff: noqa: E402
from __future__ import annotations

import argparse
import copy
import json
import sys
import time
from dataclasses import fields, replace
from pathlib import Path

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
    sha256,
    write_json,
)

from embodied_learning.algorithms.ppo import train_specialist
from embodied_learning.data.config import load_experiment_config
from embodied_learning.data.field_scenes import load_scene_manifest
from embodied_learning.perception.voxel_field import FieldSample
from embodied_learning.policies.field_policy import load_teacher
from embodied_learning.protocols.imitation import PolicyContract
from embodied_learning.robots.g1 import CAT_DEFAULT_JOINTS, CAT_JOINT_NAMES
from embodied_learning.simulators.mjlab.cat_traversal import make_cat_env
from embodied_learning.simulators.mjlab.field_traversal import (
    validate_g1_clearance,
)
from embodied_learning.tasks.cat_curriculum import (
    robot_fingerprint,
    validate_transfer,
)
from embodied_learning.tasks.cat_foot_guidance import (
    load_foot_bank,
    prepare_foot_cache,
)
from embodied_learning.tasks.cat_hurdle import apply_runtime_settings
from embodied_learning.tasks.field_assets import load_field_cache, prepare_fields

PARENT_SHA256 = "b714ebd28bb35e0c58b3439b4cfdb3b7b1302a499d6d3861e0ca17bbd96ec7a7"
STAGE = 9
TRAIN_SEED_BANDS = (
    (2, 0.075),
    (3, 0.095),
    (4, 0.12),
    (4, 0.105),
)
DEV_SEED_BANDS = ((3, 0.095), (4, 0.12))
BLIND_SEED_BANDS = ((3, 0.10), (4, 0.12))
SPLIT_SEEDS = {"train": 462187, "dev": 910374, "blind": (20261231, 20261232)}
BLIND_V2_SEEDS = (20261241, 20261242)
TRAIN_V2_3BAR_SEED = 462200
TRAIN_V2_4BAR_SEED = 462201
TRAIN_V2_4BAR_HEIGHTS = (0.12, 0.12, 0.12, 0.12, 0.125, 0.12, 0.115, 0.12)
FLAGS = (
    "fall",
    "physical_collision",
    "prohibited_contact",
    "collision",
    "invalid",
    "timeout",
)


def _box(
    name: str,
    kind: str,
    x: float,
    y: float,
    bottom: float,
    l_m: float,
    w_m: float,
    h_m: float,
) -> dict:
    return dict(
        name=name,
        kind=kind,
        center=[x, y, bottom + h_m / 2],
        size=[l_m, w_m, h_m],
    )


def _make_hurdle_case(
    case_id: str, count: int, height: float, rng: np.random.Generator
) -> dict:
    positions = np.linspace(-1.20, 1.23, count) + rng.uniform(-0.17, 0.17, count)
    y = float(rng.uniform(-0.09, 0.09))
    bars = [
        _box(
            f"bar_{i}",
            "bar",
            float(x),
            y,
            0.0,
            float(rng.uniform(0.14, 0.23)),
            float(rng.uniform(1.40, 1.78)),
            max(0.055, height - 0.018 * ((i + 1) % 3))
            if i != count - 2
            else height,
        )
        for i, x in enumerate(positions)
    ]
    return dict(
        id=case_id,
        family="bars",
        start=[-2.40, y],
        goal=[2.38, y],
        boxes=bars,
    )


def _make_spaced_hurdle_case(
    case_id: str,
    count: int,
    height: float,
    rng: np.random.Generator,
    *,
    min_gap: float = 0.64,
) -> dict:
    positions = np.sort(
        np.linspace(-1.20, 1.23, count) + rng.uniform(-0.22, 0.22, count)
    )
    for idx in range(1, count):
        if positions[idx] - positions[idx - 1] < min_gap:
            positions[idx] = positions[idx - 1] + min_gap
    if positions[-1] > 1.50:
        positions = positions - (positions[-1] - 1.50)
    if positions[0] < -1.50:
        positions = positions + (-1.50 - positions[0])
    y = float(rng.uniform(-0.09, 0.09))
    bars = [
        _box(
            f"bar_{i}",
            "bar",
            float(x),
            y,
            0.0,
            float(rng.uniform(0.15, 0.23)),
            float(rng.uniform(1.40, 1.78)),
            max(0.055, height - 0.018 * ((i + 1) % 3))
            if i != count - 2
            else height,
        )
        for i, x in enumerate(positions)
    ]
    return dict(
        id=case_id,
        family="bars",
        start=[-2.40, y],
        goal=[2.38, y],
        boxes=bars,
    )


def _make_corridor_anchor(case_id: str, *, roof_height: float | None = None) -> dict:
    width = 2.20
    wall_y = width / 2 + 0.06
    boxes = [
        _box("wall_0", "wall", 0.0, -wall_y, 0.0, 3.20, 0.12, 1.60),
        _box("wall_1", "wall", 0.0, wall_y, 0.0, 3.20, 0.12, 1.60),
    ]
    family = "anchor_flat"
    if roof_height is not None:
        boxes.append(
            _box("roof", "roof", 0.0, 0.0, roof_height, 1.30, width + 0.24, 0.14)
        )
        family = "anchor_roof"
    return dict(
        id=case_id,
        family=family,
        start=[-2.40, 0.0],
        goal=[2.38, 0.0],
        boxes=boxes,
    )


def build_split_cases(split: str) -> list[dict]:
    """Build strictly isolated train / dev / blind scene lists."""
    if split == "train":
        rng = np.random.default_rng(SPLIT_SEEDS["train"])
        cases = [
            _make_hurdle_case(f"train_bars_{i}", count, height, rng)
            for i, (count, height) in enumerate(TRAIN_SEED_BANDS)
        ]
        # Two 2-bar approach layouts targeting clean clearance at 10.5 and 12 cm.
        for idx, (h_prev, x_target, h_target) in enumerate(
            ((0.070, -0.04, 0.105), (0.080, 0.12, 0.120))
        ):
            cases.append(
                dict(
                    id=f"train_approach_{idx}",
                    family="bars",
                    start=[-2.40, 0.0],
                    goal=[2.38, 0.0],
                    boxes=[
                        _box("bar_0", "bar", -0.80, 0.0, 0.0, 0.18, 1.60, h_prev),
                        _box(
                            "bar_1", "bar", x_target, 0.0, 0.0, 0.18, 1.60, h_target
                        ),
                    ],
                )
            )
        cases.append(_make_corridor_anchor("train_anchor_flat"))
        cases.append(
            _make_corridor_anchor("train_anchor_roof_135", roof_height=1.35)
        )
        return cases
    if split == "dev":
        rng = np.random.default_rng(SPLIT_SEEDS["dev"])
        cases = [
            _make_hurdle_case(f"dev_bars_{i}", count, height, rng)
            for i, (count, height) in enumerate(DEV_SEED_BANDS)
        ]
        cases.append(_make_corridor_anchor("dev_anchor_flat"))
        cases.append(_make_corridor_anchor("dev_anchor_roof_135", roof_height=1.35))
        return cases
    if split == "blind":
        cases = []
        for bank_idx, seed in enumerate(SPLIT_SEEDS["blind"]):
            rng = np.random.default_rng(seed)
            for band_idx, (count, height) in enumerate(BLIND_SEED_BANDS):
                cases.append(
                    _make_hurdle_case(
                        f"blind_{bank_idx}_bars_{band_idx}", count, height, rng
                    )
                )
        cases.append(_make_corridor_anchor("blind_anchor_flat"))
        cases.append(
            _make_corridor_anchor("blind_anchor_roof_135", roof_height=1.35)
        )
        return cases
    if split == "train_v2":
        rng_3 = np.random.default_rng(TRAIN_V2_3BAR_SEED)
        rng_4 = np.random.default_rng(TRAIN_V2_4BAR_SEED)
        cases = [
            _make_hurdle_case("train_v2_3bar_0", 3, 0.095, rng_3),
            _make_hurdle_case("train_v2_3bar_1", 3, 0.105, rng_3),
        ]
        for idx, h in enumerate(TRAIN_V2_4BAR_HEIGHTS):
            cases.append(
                _make_spaced_hurdle_case(f"train_v2_4bar_{idx}", 4, h, rng_4)
            )
        for idx, (x0, x1) in enumerate(((-0.50, 0.18), (-0.60, 0.25))):
            cases.append(
                dict(
                    id=f"train_v2_approach_{idx}",
                    family="bars",
                    start=[-2.40, 0.0],
                    goal=[2.38, 0.0],
                    boxes=[
                        _box("bar_0", "bar", x0, 0.0, 0.0, 0.19, 1.60, 0.085),
                        _box("bar_1", "bar", x1, 0.0, 0.0, 0.21, 1.60, 0.120),
                    ],
                )
            )
        cases.append(_make_corridor_anchor("train_v2_anchor_flat_0"))
        cases.append(_make_corridor_anchor("train_v2_anchor_flat_1"))
        cases.append(
            _make_corridor_anchor("train_v2_anchor_roof_135_0", roof_height=1.35)
        )
        cases.append(
            _make_corridor_anchor("train_v2_anchor_roof_135_1", roof_height=1.35)
        )
        return cases
    if split == "dev_v2":
        rng = np.random.default_rng(SPLIT_SEEDS["dev"])
        cases = [
            _make_hurdle_case(f"dev_bars_{i}", count, height, rng)
            for i, (count, height) in enumerate(DEV_SEED_BANDS)
        ]
        tight_specs = (
            (-1.20, 0.20, 0.102),
            (-0.35, 0.19, 0.084),
            (0.33, 0.21, 0.120),
            (1.15, 0.20, 0.102),
        )
        cases.append(
            dict(
                id="dev_bars_2",
                family="bars",
                start=[-2.40, 0.02],
                goal=[2.38, 0.02],
                boxes=[
                    _box(f"bar_{i}", "bar", x, 0.02, 0.0, l_m, 1.55, h_m)
                    for i, (x, l_m, h_m) in enumerate(tight_specs)
                ],
            )
        )
        cases.append(_make_corridor_anchor("dev_anchor_flat"))
        cases.append(_make_corridor_anchor("dev_anchor_roof_135", roof_height=1.35))
        return cases
    if split == "blind_v2":
        cases = []
        for bank_idx, seed in enumerate(BLIND_V2_SEEDS):
            rng = np.random.default_rng(seed)
            for band_idx, (count, height) in enumerate(BLIND_SEED_BANDS):
                cases.append(
                    _make_hurdle_case(
                        f"blind_v2_{bank_idx}_bars_{band_idx}", count, height, rng
                    )
                )
        cases.append(_make_corridor_anchor("blind_v2_anchor_flat"))
        cases.append(
            _make_corridor_anchor("blind_v2_anchor_roof_135", roof_height=1.35)
        )
        return cases
    raise ValueError(f"Unknown split: {split}")


def prepare_split_assets(
    archive: Path, out_dir: Path, split: str
) -> tuple[Path, list[dict]]:
    """Prepare shared-grid fields and foot banks for a split."""
    cases = build_split_cases(split)
    root = out_dir / "assets" / split
    stage = root / f"stages/{STAGE}"
    stage.mkdir(parents=True, exist_ok=True)
    benchmark = archive / "experiment"
    settings = json.loads((benchmark / f"stages/{STAGE}/config.json").read_text())
    rows = []
    for case in cases:
        x, y = case["start"]
        rows.append(
            dict(
                id=case["id"],
                origin=[-2.8, -1.4, -0.2],
                shape=[141, 71, 51],
                voxel_size=0.04,
                starts=[[x, y + d, 0.8] for d in (-0.06, 0.06)],
                goals=[[*case["goal"], 0.8]],
                boxes=[
                    dict(
                        center=b["center"],
                        half_size=[s / 2 for s in b["size"]],
                    )
                    for b in case["boxes"]
                ],
            )
        )
    settings["scenes"] = rows
    protocol_bytes = (benchmark / "protocol.json").read_bytes()
    config_path = stage / "config.json"
    cases_path = root / "cases.json"
    if (stage / "assets.json").is_file():
        if (
            json.loads(config_path.read_text()) != settings
            or json.loads(cases_path.read_text()) != cases
            or (root / "protocol.json").read_bytes() != protocol_bytes
        ):
            raise ValueError(f"Existing {split} asset mismatch.")
        return root, cases
    (root / "protocol.json").write_bytes(protocol_bytes)
    write_json(config_path, settings)
    write_json(cases_path, cases)
    manifest = load_scene_manifest(config_path)
    validate_g1_clearance(
        manifest,
        joint_positions=dict(zip(CAT_JOINT_NAMES, CAT_DEFAULT_JOINTS, strict=True)),
    )
    fields, feet = stage / "fields", stage / "foot_fields"
    profile = settings["source_profile"]
    prepare_fields(manifest, fields, source_profile=profile)
    base = load_field_cache(
        fields / "manifest.json", manifest, device="cpu", source_profile=profile
    )
    protocol = json.loads(protocol_bytes)
    bank = prepare_foot_cache(base, manifest, feet, radius=protocol["foot_radius_m"])
    write_json(
        stage / "assets.json",
        dict(
            fields=str(fields),
            foot_fields=str(feet),
            config_sha256=sha256(config_path),
            composite_cache_identity=bank.cache_identity,
        ),
    )
    return root, cases


class IndexedSourceBank:
    """Fast batched field lookup preserving exact trilinear source interpolation."""

    def __init__(self, bank, *, shared=None):
        self.bank = bank
        grids = [row[0] for row in bank.fields]
        ref = grids[0]
        if any(len(row) != 1 for row in bank.fields) or any(
            f.origin != ref.origin
            or f.sdf.shape != ref.sdf.shape
            or f.voxel_size != ref.voxel_size
            or not f.known.all()
            for f in grids
        ):
            raise ValueError("IndexedSourceBank requires matching known grids.")
        self.origin = ref.sdf.new_tensor(ref.origin)
        self.voxel_size = ref.voxel_size
        self.maximum = ref.sdf.new_tensor(ref.sdf.shape) - 2
        self.offsets = torch.tensor(
            [(x, y, z) for z in range(2) for y in range(2) for x in range(2)],
            device=ref.sdf.device,
        )
        self.grids = {
            name: shared.grids[name]
            if shared and name != "guidance"
            else torch.stack([getattr(f, name) for f in grids])
            for name in (
                "sdf",
                "geodesic",
                "sdf_gradient",
                "geodesic_gradient",
                "guidance",
            )
        }
        self.correct = bank.source_interpolation == "xyz_weights_v1"

    def __getattr__(self, name):
        return getattr(self.bank, name)

    def sample_source(self, positions, scene_ids, goal_ids):
        return self.sample(positions, scene_ids, goal_ids, source=True)

    def sample(self, positions, scene_ids, goal_ids, *, source=False):
        if not source:
            return self.bank.sample(positions, scene_ids, goal_ids, source=False)
        index = (positions - self.origin) / self.voxel_size
        index = torch.minimum(index.clamp_min(0), self.maximum)
        base = index.floor().long()
        frac = index - base
        ix, iy, iz = (base[..., None, :] + self.offsets).unbind(-1)
        wx, wy, wz = (torch.stack((1 - f, f), -1) for f in frac.unbind(-1))
        weights = (
            wx[..., :, None, None] * wy[..., None, :, None] * wz[..., None, None, :]
        )
        w = (weights.transpose(-3, -1) if self.correct else weights).flatten(-3)

        def interpolate(grid):
            values = grid[scene_ids[:, None, None], ix, iy, iz]
            if grid.ndim == 5:
                return (values * w[..., None]).sum(-2)
            value = (torch.where(torch.isfinite(values), values, 0) * w).sum(-1)
            return torch.where(
                (torch.isposinf(values) & (w > 0)).any(-1), float("inf"), value
            )

        valid = torch.ones_like(positions[..., 0], dtype=torch.bool)
        return FieldSample(
            *(interpolate(g) for g in self.grids.values()), valid, valid, valid
        )


def install_batched_fields(env) -> None:
    """Replace per-scene loops with IndexedSourceBank after bitwise parity check."""
    bank = env.cat_state.bank
    old_base, old_foot = bank.base, bank.foot
    fast_base = IndexedSourceBank(old_base)
    fast_foot = IndexedSourceBank(old_foot, shared=fast_base)
    device = fast_base.origin.device
    ids = torch.arange(old_base.num_scenes, device=device).repeat(4)
    goals = torch.zeros_like(ids)
    gen = torch.Generator(device=device).manual_seed(52)
    q = (torch.rand((len(ids), 11, 3), device=device, generator=gen) - 0.5) * 6
    for sample, fast in ((old_base, fast_base), (old_foot, fast_foot)):
        expected = sample.sample_source(q, ids, goals)
        actual = fast.sample_source(q, ids, goals)
        for field in fields(FieldSample):
            if not torch.equal(
                getattr(expected, field.name), getattr(actual, field.name)
            ):
                raise ValueError(f"Batched interpolation changed {field.name}")
    bank.base, bank.foot = fast_base, fast_foot


def build_split_env(
    root: Path,
    cases: list[dict],
    *,
    num_envs: int,
    seed: int,
    training: bool,
    device: str,
):
    """Instantiate native CatEnv for a prepared split."""
    protocol = json.loads((root / "protocol.json").read_text())
    directory = root / f"stages/{STAGE}"
    assets = json.loads((directory / "assets.json").read_text())
    settings = load_experiment_config(directory / "config.json")
    manifest = load_scene_manifest(directory / "config.json")
    assert assets["config_sha256"] == sha256(directory / "config.json")
    base = load_field_cache(
        Path(assets["fields"]) / "manifest.json",
        manifest,
        device=device,
        source_profile=settings["source_profile"],
    )
    base = replace(
        base, source_interpolation=protocol.get("source_interpolation", "legacy_xz")
    )
    bank = load_foot_bank(
        base, assets["foot_fields"], radius=protocol["foot_radius_m"]
    )
    assert bank.cache_identity == assets["composite_cache_identity"]
    env = make_cat_env(
        manifest,
        bank,
        foot_contact_force=protocol.get("foot_contact_force"),
        risk_guidance=protocol.get("risk_guidance"),
        scene_ids=[case["id"] for case in cases],
        obstacle_phase_push=protocol.get("training_obstacle_push")
        if training
        else None,
        num_envs=num_envs,
        device=device,
        seed=seed,
        options=settings["task"],
        execution_profile="source_train",
        rfi_amplitude_multiplier=protocol.get("rfi_amplitude_multiplier", 1.0),
        training_disturbance_profile=protocol["training_disturbance_profile"],
        training_speed=False,
    )
    env.schema["foot_guidance_experiment"] = bank.experiment_schema
    if protocol.get("standing_slip_mode") == "ground_contact_v1":
        env.cat_state.standing_contact_slip = True
        env.schema["standing_slip_mode"] = "ground_contact_v1"
    if protocol.get("standing_balance_mode") == "stand_free_v1":
        env.cat_state.standing_balance_free = True
        env.schema["standing_balance_mode"] = "stand_free_v1"
    apply_runtime_settings(env, protocol)
    if "source_interpolation" in protocol:
        env.schema["source_interpolation"] = protocol["source_interpolation"]
    if protocol.get("optimization_profile") == "brax_0_12_3_v1":
        env.schema["optimization_profile"] = "brax_0_12_3_v1"
        env.schema["policy_activation"] = "swish"
    env.curriculum_metadata = dict(
        stage=STAGE,
        experiment=root.name,
        protocol_sha256=sha256(root / "protocol.json"),
        robot_fingerprint=robot_fingerprint(env.unwrapped.sim.mj_model),
    )
    install_batched_fields(env)
    return env, protocol


def attach_gentle_clearance_reward(env, cases: list[dict]):
    """Add restrained whole-foot bar clearance penalty/bonus on hurdle scenes."""
    state = env.cat_state
    device = env.device
    rows = []
    for case in cases:
        if case["family"] != "bars":
            rows.append([[100.0, 101.0, 0.0, 1.0, 0.12]] * 4)
            continue
        vals = []
        for b in case["boxes"]:
            x, y, z = b["center"]
            dx, dy, dz = (s / 2 for s in b["size"])
            vals.append([x - dx, x + dx, y, dy, z + dz])
        rows.append(vals + [[100.0, 101.0, 0.0, 1.0, 0.12]] * (4 - len(vals)))
    geometry = torch.tensor(rows, device=device)
    is_hurdle = torch.tensor(
        [c["family"] == "bars" for c in cases], device=device, dtype=torch.bool
    )
    achieved = torch.zeros(env.num_envs, 4, device=device, dtype=torch.bool)
    stats = torch.zeros(4, device=device)
    original = state.refresh

    def refresh(payload, controller, lengths, common):
        fresh = state._last_common != common
        initializing = state.initial.clone()
        original(payload, controller, lengths, common)
        achieved[initializing] = False
        if not fresh:
            return
        live = ~initializing
        hurdle_mask = is_hurdle[state.scene_ids]
        shapes = geometry[state.scene_ids]
        front, back, y, half, top = shapes.unbind(-1)
        centers, radii, groups = payload["foot_cover"]
        r = radii[None, :, None]
        foot_x = centers[:, :, 0, None]
        bottom = centers[:, :, 2, None] - r
        lateral = (centers[:, :, 1, None] - y[:, None]).abs() < half[:, None] + r
        overlaps = (
            (foot_x + r > front[:, None])
            & (foot_x - r < back[:, None])
            & lateral
        )
        lead = ((foot_x + r - (front[:, None] - 0.18)) / 0.18).clamp(0.0, 1.0)
        grounded = payload["reward_inputs"].feet_contact[:, groups.long()].bool()
        near = (foot_x - r < back[:, None] + 0.015) & lateral
        desired = (top[:, None] + 0.025) * lead
        deficit = ((desired - bottom) / 0.12).clamp(0.0, 1.5)
        cost = (deficit.square() * near * (~grounded[:, :, None] | overlaps)).amax(
            (1, 2)
        )
        heels = (foot_x - r).amin(1)
        real = front < 50.0
        root = payload["root_position"]
        in_lane = (root[:, 1, None] - y).abs() < half
        complete = (heels > back + 0.015) & real & in_lane
        crash = state.saved_outcomes["collision"] | state.saved_outcomes["fall"]
        valid = live & hurdle_mask & ~crash
        new = complete & ~achieved & valid[:, None]
        achieved.logical_or_(new)
        milestone = new.sum(1)
        adjustment = -0.015 * cost + 0.25 * milestone
        state._reward += torch.where(live & hurdle_mask, adjustment, 0.0)
        stats.add_(
            torch.stack(
                (
                    (live & hurdle_mask).sum(),
                    (live & hurdle_mask & (cost > 0)).sum(),
                    milestone.sum(),
                    (live & hurdle_mask & crash).sum(),
                )
            )
        )

    state.refresh = refresh
    return stats


def make_train_ppo_config(
    protocol: dict,
    *,
    updates: int,
    rollout_steps: int,
    unroll_steps: int,
    mini_batches: int,
    lr: float,
    critic_warmup: int,
    kl_weight: float,
    save_interval: int,
    seed: int,
):
    base = ppo_config(protocol, updates)
    return replace(
        base,
        iterations=updates,
        rollout_steps=rollout_steps,
        source_unroll_steps=unroll_steps,
        mini_batches=mini_batches,
        learning_rate=lr,
        critic_warmup_iterations=critic_warmup,
        actor_kl_anchor_weight=kl_weight,
        save_interval=save_interval,
        seed=seed,
    )


def run_train_or_smoke(args, *, is_smoke: bool) -> None:
    parent = args.parent.resolve()
    assert sha256(parent) == PARENT_SHA256
    split = "train_v2" if args.bank_version == "v2" else "train"
    root, cases = prepare_split_assets(args.archive, args.output, split)
    num_envs = args.smoke_envs if is_smoke else args.num_envs
    updates = 10 if is_smoke else args.updates
    warmup = 5 if is_smoke else args.critic_warmup
    save_interval = 5 if is_smoke else args.save_interval
    run_dir = args.output / ("smoke_train" if is_smoke else "train")
    env, protocol = build_split_env(
        root,
        cases,
        num_envs=num_envs,
        seed=args.seed,
        training=True,
        device=args.device,
    )
    try:
        stats = (
            attach_gentle_clearance_reward(env, cases)
            if args.reward_mode == "gentle_clearance"
            else None
        )
        cfg = make_train_ppo_config(
            protocol,
            updates=updates,
            rollout_steps=args.rollout_steps,
            unroll_steps=args.unroll_steps,
            mini_batches=args.mini_batches,
            lr=args.lr,
            critic_warmup=warmup,
            kl_weight=args.kl_weight,
            save_interval=save_interval,
            seed=args.seed,
        )
        if args.device.startswith("cuda") and torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()
        t0 = time.perf_counter()
        if args.resume is not None and not is_smoke:
            ckpt = train_specialist(env, cfg, run_dir, resume=args.resume.resolve())
        else:
            ckpt = train_specialist(
                env, cfg, run_dir, warmstart_actor_critic=parent
            )
        wall_s = time.perf_counter() - t0
        peak_gb = (
            torch.cuda.max_memory_allocated() / (1024**3)
            if args.device.startswith("cuda") and torch.cuda.is_available()
            else 0.0
        )
        saved = torch.load(ckpt, map_location="cpu", weights_only=False)
        losses = [
            json.loads(line)
            for line in (run_dir / "losses.jsonl").read_text().splitlines()
            if line.strip()
        ]
        if is_smoke:
            assert len(losses) == 10
            assert all(row.get("critic_warmup") == 1.0 for row in losses[:5])
            assert all(
                row.get("critic_warmup") == 0.0
                and row.get("actor_kl_anchor", -1) >= 0.0
                for row in losses[5:]
            )
        summary = dict(
            stage="smoke" if is_smoke else "train",
            checkpoint=str(ckpt),
            checkpoint_sha256=sha256(ckpt),
            parent_sha256=PARENT_SHA256,
            reward_mode=args.reward_mode,
            num_envs=num_envs,
            updates=updates,
            completed_iterations=saved["completed_iterations"],
            collected_transitions=saved["collected_transitions"],
            parameter_delta=saved["parameter_delta"],
            wall_s=round(wall_s, 2),
            sec_per_update=round(wall_s / updates, 3),
            peak_vram_gb=round(peak_gb, 3),
            reward_stats=stats.tolist() if stats is not None else None,
            last_losses=losses[-1] if losses else None,
        )
        out_name = "smoke.json" if is_smoke else "train_summary.json"
        write_json(args.output / out_name, summary)
        print(json.dumps(summary, indent=2), flush=True)
    finally:
        env.close()


def _load_policy_checked(ckpt: Path, env, protocol: dict, device: str):
    saved = torch.load(ckpt, map_location="cpu", weights_only=False)
    expected = build_contract(env, ppo_config(protocol, 1)).to_dict()
    old = copy.deepcopy(saved["field_contract"])
    old["schema"]["scene_names"] = expected["schema"]["scene_names"]
    exp_name = saved["curriculum"]["experiment"]
    allowed = {
        protocol["experiment"],
        "train",
        "train_v2",
        env.curriculum_metadata["experiment"],
    }
    if exp_name not in allowed:
        raise ValueError(f"Unexpected curriculum experiment: {exp_name}")
    validate_transfer(
        old,
        expected,
        saved["curriculum"],
        dict(env.curriculum_metadata, stage=20, experiment=exp_name),
        evaluation=True,
    )
    return load_teacher(
        ckpt,
        expected_contract=PolicyContract.from_dict(saved["field_contract"]),
        device=device,
    )


def _pass_case(
    case: dict, roots: np.ndarray, heels: np.ndarray
) -> tuple[bool, dict]:
    if case["family"] == "bars":
        bars = sorted(case["boxes"], key=lambda b: b["center"][0])
        cleared = {}
        for bar in bars:
            back = bar["center"][0] + bar["size"][0] / 2
            y = bar["center"][1]
            half = bar["size"][1] / 2
            in_lane = np.abs(roots[:, 1] - y) < half
            cleared[bar["name"]] = bool(((heels > back) & in_lane).any())
        return all(cleared.values()), cleared
    if case["family"] == "anchor_roof":
        roof = next(b for b in case["boxes"] if b["kind"] == "roof")
        front = roof["center"][0] - roof["size"][0] / 2
        back = roof["center"][0] + roof["size"][0] / 2
        half = (roof["size"][1] - 0.24) / 2
        in_x = np.abs(roots[:, 0] - roof["center"][0]) <= roof["size"][0] / 2
        in_lane = np.abs(roots[in_x, 1] - roof["center"][1]) < half
        ok = bool(in_x.any() and in_lane.all())
        crossed = bool((roots[:, 0] > back).any() and (roots[:, 0] >= front).any())
        return ok and crossed, {"roof": ok}
    return True, {}


def _evaluate_arm(
    env,
    cases: list[dict],
    actor,
    *,
    count: int,
    eval_seed: int,
    goal_np: np.ndarray,
    reference_initial: dict | None,
) -> tuple[dict, list[dict]]:
    """Run one deterministic paired rollout batch for all cases in a split."""
    total_envs = count * len(cases)
    torch.manual_seed(eval_seed)
    state = env.cat_state
    for i in range(len(cases)):
        ids = torch.arange(i * count, (i + 1) * count, device=env.device)
        state.allowed = (i,)
        env.reset_slots(ids)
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
            np.testing.assert_array_equal(val, reference_initial[key], err_msg=key)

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
                flags=torch.stack(
                    [state.saved_outcomes[k] for k in FLAGS], 1
                )
                .cpu()
                .numpy()
                .copy(),
            )

    state.refresh = refresh
    try:
        for _ in range(1000):
            state.push_interval.fill_(100000)
            saved_step = None
            obs, _, done, _ = env.step(actor.predict(obs))
            assert saved_step is not None
            frames.append(saved_step)
            goal = (
                np.linalg.norm(saved_step["root"][:, :2] - goal_np, axis=1)
                <= 0.10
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
        passed_all, bar_map = _pass_case(case, roots, heels)
        success = bool(
            arrived and passed_all and not (collision or fall or invalid)
        )
        rows.append(
            dict(
                slot=slot,
                layout=case["id"],
                family=case["family"],
                success=success,
                arrived=arrived,
                collision=collision,
                fall=fall,
                bar_map=bar_map,
            )
        )
    return initial, rows


@torch.inference_mode()
def run_paired_eval(args, *, split: str) -> None:
    parent = args.parent.resolve()
    assert sha256(parent) == PARENT_SHA256
    root, cases = prepare_split_assets(args.archive, args.output, split)
    count = args.eval_episodes
    total_envs = count * len(cases)
    arms: list[tuple[str, Path]] = [("frozen", parent)]
    if args.checkpoints:
        for p in args.checkpoints:
            path = Path(p).resolve()
            arms.append((path.stem, path))
    else:
        train_dir = args.output / "train"
        for name in ("model_40.pt", "model_60.pt", "model_80.pt", "latest.pt"):
            cand = train_dir / name
            if cand.exists():
                arms.append((cand.stem, cand))

    env, protocol = build_split_env(
        root,
        cases,
        num_envs=total_envs,
        seed=args.eval_seed,
        training=False,
        device=args.device,
    )
    reference_initial = None
    all_results = {}
    try:
        goal_np = np.array(
            [cases[i]["goal"] for i in range(len(cases)) for _ in range(count)]
        )
        for arm_name, ckpt in arms:
            actor = _load_policy_checked(ckpt, env, protocol, args.device)
            initial, rows = _evaluate_arm(
                env,
                cases,
                actor,
                count=count,
                eval_seed=args.eval_seed,
                goal_np=goal_np,
                reference_initial=reference_initial,
            )
            if reference_initial is None:
                reference_initial = initial

            by_layout = {}
            for case in cases:
                lrows = [r for r in rows if r["layout"] == case["id"]]
                entry = dict(
                    n=len(lrows),
                    success=sum(1 for r in lrows if r["success"]),
                    collision=sum(1 for r in lrows if r["collision"]),
                    fall=sum(1 for r in lrows if r["fall"]),
                )
                if case["family"] == "bars":
                    for b in case["boxes"]:
                        entry[f"cleared_{b['name']}"] = sum(
                            1 for r in lrows if r["bar_map"].get(b["name"], False)
                        )
                if arm_name != "frozen":
                    frows = all_results["frozen"]["rows"]
                    f_lrows = [r for r in frows if r["layout"] == case["id"]]
                    entry["paired_gain"] = sum(
                        1
                        for r, fr in zip(lrows, f_lrows, strict=True)
                        if r["success"] and not fr["success"]
                    )
                    entry["paired_loss"] = sum(
                        1
                        for r, fr in zip(lrows, f_lrows, strict=True)
                        if not r["success"] and fr["success"]
                    )
                by_layout[case["id"]] = entry
            all_results[arm_name] = dict(
                checkpoint=str(ckpt),
                sha256=sha256(ckpt),
                by_layout=by_layout,
                rows=rows,
            )
            print(f"[eval-{split}] {arm_name}: {json.dumps(by_layout)}", flush=True)
    finally:
        env.close()

    report = dict(
        split=split,
        eval_seed=args.eval_seed,
        episodes_per_layout=count,
        exact_initial_state_matched=True,
        arms={
            k: {ak: av for ak, av in v.items() if ak != "rows"}
            for k, v in all_results.items()
        },
    )
    write_json(args.output / f"eval_{split}.json", report)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--stage",
        choices=(
            "prepare",
            "smoke",
            "train",
            "eval-dev",
            "eval-blind",
            "eval-blind-v2",
        ),
        required=True,
    )
    parser.add_argument(
        "--bank-version",
        choices=("v1", "v2"),
        default="v1",
    )
    parser.add_argument(
        "--archive",
        type=Path,
        default=CODE / "runs/g1-cat-paired-routes-20261120",
    )
    parser.add_argument(
        "--parent",
        type=Path,
        default=CODE / "runs/g1-cat-paired-routes-20261120/inputs/latest.pt",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=CODE / "runs/g1-p2a-hurdle-retrain-20261203",
    )
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--seed", type=int, default=20261203)
    parser.add_argument("--eval-seed", type=int, default=20261120)
    parser.add_argument("--eval-episodes", type=int, default=32)
    parser.add_argument("--smoke-envs", type=int, default=128)
    parser.add_argument("--num-envs", type=int, default=256)
    parser.add_argument("--updates", type=int, default=80)
    parser.add_argument("--rollout-steps", type=int, default=160)
    parser.add_argument("--unroll-steps", type=int, default=80)
    parser.add_argument("--mini-batches", type=int, default=16)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--critic-warmup", type=int, default=25)
    parser.add_argument("--kl-weight", type=float, default=0.015)
    parser.add_argument("--save-interval", type=int, default=20)
    parser.add_argument(
        "--reward-mode",
        choices=("gentle_clearance", "native_only"),
        default="gentle_clearance",
    )
    parser.add_argument("--resume", type=Path, default=None)
    parser.add_argument("--checkpoints", nargs="*", default=None)
    args = parser.parse_args()
    args.archive = args.archive.resolve()
    args.output = args.output.resolve()
    args.output.mkdir(parents=True, exist_ok=True)
    if args.stage == "prepare":
        splits = (
            ("train_v2", "dev_v2", "blind", "blind_v2")
            if args.bank_version == "v2"
            else ("train", "dev", "blind")
        )
        for split in splits:
            root, cases = prepare_split_assets(args.archive, args.output, split)
            print(f"[prepare] {split}: {len(cases)} scenes -> {root}", flush=True)
    elif args.stage == "smoke":
        run_train_or_smoke(args, is_smoke=True)
    elif args.stage == "train":
        run_train_or_smoke(args, is_smoke=False)
    elif args.stage == "eval-dev":
        run_paired_eval(
            args, split="dev_v2" if args.bank_version == "v2" else "dev"
        )
    elif args.stage == "eval-blind":
        run_paired_eval(args, split="blind")
    else:
        run_paired_eval(args, split="blind_v2")


if __name__ == "__main__":
    main()
