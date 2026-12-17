"""Evaluate P3 voxel-generated static routes and multi-expert execution on G1."""

import argparse
import copy
import json
import sys
from dataclasses import replace
from math import atan2, inf
from pathlib import Path
from statistics import median

import numpy as np
import torch

CODE = Path(__file__).resolve().parents[2]
for extra in (CODE / "src", CODE / "tools/experiments"):
    if str(extra) not in sys.path:
        sys.path.insert(0, str(extra))

from train_cat_curriculum import config as ppo_config  # noqa: E402
from train_cat_curriculum import contract as build_contract  # noqa: E402
from train_cat_curriculum import sha256, write_json  # noqa: E402

from embodied_learning.data.config import load_experiment_config  # noqa: E402
from embodied_learning.data.field_scenes import (  # noqa: E402
    FieldScene,
    SceneBox,
    load_scene_manifest,
    voxelize_scene,
)
from embodied_learning.policies.cat_expert_handoff import (  # noqa: E402
    _MODE_CODES,
    ExpertMode,
    HandoffConfig,
    MultiExpertHandoffActor,
)
from embodied_learning.policies.cat_unitree_isaac import (  # noqa: E402
    IsaacLabG1Stand,
)
from embodied_learning.policies.field_policy import load_teacher  # noqa: E402
from embodied_learning.protocols.imitation import PolicyContract  # noqa: E402
from embodied_learning.robots.g1 import (  # noqa: E402
    CAT_DEFAULT_JOINTS,
    CAT_JOINT_NAMES,
)
from embodied_learning.simulators.mjlab.cat_traversal import (  # noqa: E402
    make_cat_env,
)
from embodied_learning.simulators.mjlab.field_traversal import (  # noqa: E402
    validate_g1_clearance,
)
from embodied_learning.tasks.cat_corridor_avoidance import (  # noqa: E402
    compute_unitree_waypoint_command,
)
from embodied_learning.tasks.cat_curriculum import (  # noqa: E402
    robot_fingerprint,
    validate_transfer,
)
from embodied_learning.tasks.cat_foot_guidance import (  # noqa: E402
    load_foot_bank,
    prepare_foot_cache,
)
from embodied_learning.tasks.cat_high_level_planner import StaticRoute  # noqa: E402
from embodied_learning.tasks.cat_hurdle import (  # noqa: E402
    apply_runtime_settings,
)
from embodied_learning.tasks.cat_static_route_generator import (  # noqa: E402
    GeneratedRouteCandidate,
    plan_from_occupancy_grid,
    select_geometric_shortest,
)
from embodied_learning.tasks.field_assets import (  # noqa: E402
    load_field_cache,
    prepare_fields,
)

STAGE = 9
DT = 0.02
NAV_STEP_LIMIT = 1800  # Up to 36 s so 9.6 m sidestepping detours never clip.
STAND_TARGET_STEPS = 600  # 12.0 s stationary indoor hold.
FINAL_QUIET_STEPS = 100
HEAD_RADIUS_M = 0.06
PLANNING_TIMING_ITERS = 20

GRID_ORIGIN = (-3.4, -3.4, -0.2)
GRID_SHAPE = (171, 171, 51)
VOXEL_SIZE = 0.04
STARTS = ((-2.8, -0.05, 0.8), (-2.8, 0.05, 0.8))
FINAL_GOAL = (2.8, 0.0, 0.8)

CAT_EXPERT_SHA256 = (
    "dd85b5d0307804e278aab6f09688e1740a150877df3e0fbe21ffff0d3d64152f"
)
UNITREE_POLICY_SHA = (
    "610c27e463a8f666aa50a06346678c00b4df3859f10b54bcc1f817c28251406f"
)
UNITREE_PARAMETERS_SHA = (
    "64b04c0596a7010f39f8ac6e9ec46dc750141063cdcf2d42c83ecc444e57bc63"
)
UNITREE_LIMITS = ((-0.5, 1.0), (-0.3, 0.3), (-0.2, 0.2))
FLAGS = (
    "fall",
    "physical_collision",
    "prohibited_contact",
    "collision",
    "invalid",
    "timeout",
    "success",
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


def build_p3_variants() -> list[dict]:
    """Construct the 4 calibrated-width static voxel scenes for Stage 3."""
    v1_boxes = [
        _box("wall_s", "wall", 0.0, -1.16, 0.0, 2.6, 0.12, 1.6),
        _box("wall_n", "wall", 0.0, 1.16, 0.0, 2.6, 0.12, 1.6),
        _box("bar_0", "bar", -0.95, 0.0, 0.0, 0.18, 2.20, 0.102),
        _box("bar_1", "bar", -0.25, 0.0, 0.0, 0.18, 2.20, 0.084),
        _box("bar_2", "bar", 0.38, 0.0, 0.0, 0.20, 2.20, 0.120),
        _box("bar_3", "bar", 1.00, 0.0, 0.0, 0.18, 2.20, 0.102),
        _box("roof_left", "roof", 0.0, 2.26, 1.18, 2.6, 2.16, 0.14),
        _box("wall_left_out", "wall", 0.0, 3.36, 0.0, 2.6, 0.12, 1.6),
    ]
    v2_boxes = [
        _box("block_right", "wall", 0.0, -1.70, 0.0, 3.4, 1.20, 1.6),
        _box("wall_n", "wall", 0.0, 1.16, 0.0, 3.4, 0.12, 1.6),
        _box("bar_0", "bar", 0.0, 0.0, 0.0, 0.18, 2.20, 0.100),
        _box("block_left", "wall", 0.0, 2.30, 0.0, 3.4, 2.20, 1.6),
    ]
    v3_boxes = [
        _box("wall_s", "wall", 0.0, -1.16, 0.0, 2.8, 0.12, 1.6),
        _box("wall_n", "wall", 0.0, 1.16, 0.0, 2.8, 0.12, 1.6),
        _box("center_wall", "wall", 0.0, 0.0, 0.0, 0.40, 2.20, 1.6),
        _box("roof_left", "roof", 0.0, 2.26, 1.35, 1.30, 2.20, 0.14),
        _box("wall_left_out", "wall", 0.0, 3.36, 0.0, 2.8, 0.12, 1.6),
        _box("block_right", "wall", 0.0, -1.75, 0.0, 2.8, 1.30, 1.6),
    ]
    v4_boxes = [
        _box("block_right", "wall", -0.80, -1.55, 0.0, 1.60, 0.90, 1.6),
        _box("wall_n", "wall", -0.40, 1.16, 0.0, 2.40, 0.12, 1.6),
        _box("bar_0", "bar", -0.10, 0.0, 0.0, 0.20, 2.20, 0.100),
        _box("baffle_exit", "wall", 0.82, 0.0, 0.0, 0.20, 2.20, 1.6),
        _box("block_left", "wall", 0.0, 2.30, 0.0, 3.0, 2.20, 1.6),
    ]
    return [
        dict(
            id="v1_mixed_short_detour",
            expected_mode="right",
            expected_expert="unitree_walk",
            boxes=v1_boxes,
        ),
        dict(
            id="v2_long_detour_vs_hurdle",
            expected_mode="cross",
            expected_expert="cat_traversal_v2",
            boxes=v2_boxes,
        ),
        dict(
            id="v3_viable_roof_135_vs_blocked_center",
            expected_mode="duck",
            expected_expert="cat_traversal_v2",
            boxes=v3_boxes,
        ),
        dict(
            id="v4_constrained_exit_hurdle_vs_detour",
            expected_mode="right",
            expected_expert="unitree_walk",
            boxes=v4_boxes,
        ),
    ]


def _to_field_scene(variant: dict, goals: list[list[float]]) -> FieldScene:
    return FieldScene(
        id=variant["id"],
        origin=GRID_ORIGIN,
        shape=GRID_SHAPE,
        voxel_size=VOXEL_SIZE,
        boxes=tuple(
            SceneBox(
                center=tuple(b["center"]),
                half_size=tuple(s / 2 for s in b["size"]),
            )
            for b in variant["boxes"]
        ),
        starts=STARTS,
        goals=tuple(tuple(g) for g in goals),
    )


def _cand_summary(cand: GeneratedRouteCandidate | None) -> dict | None:
    if cand is None:
        return None
    return dict(
        name=cand.name,
        mode=cand.mode,
        expert=cand.expert,
        waypoints=[list(pt) for pt in cand.waypoints],
        path_length_m=cand.path_length_m,
        min_clearance_m=cand.min_clearance_m,
        bar_count=cand.bar_count,
        max_bar_height_m=cand.max_bar_height_m,
        min_roof_height_m=(
            None
            if not np.isfinite(cand.min_roof_height_m)
            else cand.min_roof_height_m
        ),
        approach_clear_m=cand.approach_clear_m,
        exit_clear_m=cand.exit_clear_m,
        admissible=cand.admissible,
        rejection_reason=cand.rejection_reason,
    )


def _route_goal_ids(
    waypoints: tuple[tuple[float, float], ...], goals: list[list[float]]
) -> list[int]:
    """Map planned/geo polyline endpoints onto scene.goals indices ending at 0."""
    ids = []
    for x, y in waypoints[:-1]:
        found = None
        for idx in range(1, len(goals)):
            gx, gy, _ = goals[idx]
            if abs(gx - x) < 1e-4 and abs(gy - y) < 1e-4:
                found = idx
                break
        if found is None:
            found = len(goals)
            goals.append([round(float(x), 4), round(float(y), 4), FINAL_GOAL[2]])
        ids.append(found)
    ids.append(0)
    return ids


def plan_variant_routes(variant: dict) -> dict:
    """Voxelize variant boxes and run P3 candidate extraction automatically."""
    scene = _to_field_scene(variant, [list(FINAL_GOAL)])
    occ = voxelize_scene(scene)
    timings_ms: list[float] = []
    generated = None
    for _ in range(PLANNING_TIMING_ITERS):
        generated = plan_from_occupancy_grid(
            occ,
            origin=GRID_ORIGIN,
            voxel_size=VOXEL_SIZE,
            start_xy=STARTS[0][:2],
            goal_xy=FINAL_GOAL[:2],
        )
        timings_ms.append(float(generated.planning_ms))
    assert generated is not None
    planned = generated.selected
    geo = select_geometric_shortest(generated)
    assert planned is not None and geo is not None, variant["id"]

    goals = [list(FINAL_GOAL)]
    planned_goal_ids = _route_goal_ids(planned.waypoints, goals)
    geo_goal_ids = _route_goal_ids(geo.waypoints, goals)
    p95_ms = float(np.percentile(timings_ms, 95))
    return dict(
        variant_id=variant["id"],
        expected_mode=variant["expected_mode"],
        expected_expert=variant["expected_expert"],
        goals=goals,
        planned_goal_ids=planned_goal_ids,
        geo_goal_ids=geo_goal_ids,
        planned=_cand_summary(planned),
        geometric_shortest=_cand_summary(geo),
        rejected=dict(generated.plan.rejected),
        planning_p50_ms=round(float(median(timings_ms)), 2),
        planning_p95_ms=round(p95_ms, 2),
        all_candidates=[_cand_summary(c) for c in generated.candidates],
    )


def prepare_p3_assets(archive: Path, out_dir: Path) -> tuple[Path, list[dict]]:
    """Prepare per-variant cached fields and foot-guidance assets."""
    variants = build_p3_variants()
    plans = [plan_variant_routes(v) for v in variants]
    root = out_dir / "assets"
    root.mkdir(parents=True, exist_ok=True)
    benchmark = (
        archive / "experiment"
        if (archive / "experiment/protocol.json").is_file()
        else archive
    )
    protocol_bytes = (benchmark / "protocol.json").read_bytes()
    base_settings = json.loads(
        (benchmark / f"stages/{STAGE}/config.json").read_text()
    )

    specs = []
    for variant, plan in zip(variants, plans, strict=True):
        v_dir = root / variant["id"] / f"stages/{STAGE}"
        v_dir.mkdir(parents=True, exist_ok=True)
        row = dict(
            id=variant["id"],
            origin=list(GRID_ORIGIN),
            shape=list(GRID_SHAPE),
            voxel_size=VOXEL_SIZE,
            starts=[list(s) for s in STARTS],
            goals=plan["goals"],
            boxes=[
                dict(
                    center=b["center"],
                    half_size=[s / 2 for s in b["size"]],
                )
                for b in variant["boxes"]
            ],
        )
        settings = copy.deepcopy(base_settings)
        settings["scenes"] = [row]
        config_path = v_dir / "config.json"
        assets_path = v_dir / "assets.json"
        if assets_path.is_file():
            if json.loads(config_path.read_text()) != settings:
                raise ValueError(f"Mismatched config for {variant['id']}.")
        else:
            write_json(config_path, settings)
            manifest = load_scene_manifest(config_path)
            validate_g1_clearance(
                manifest,
                joint_positions=dict(
                    zip(CAT_JOINT_NAMES, CAT_DEFAULT_JOINTS, strict=True)
                ),
            )
            fields_dir, feet_dir = v_dir / "fields", v_dir / "foot_fields"
            profile = settings["source_profile"]
            prepare_fields(manifest, fields_dir, source_profile=profile)
            base = load_field_cache(
                fields_dir / "manifest.json",
                manifest,
                device="cpu",
                source_profile=profile,
            )
            protocol = json.loads(protocol_bytes)
            bank = prepare_foot_cache(
                base, manifest, feet_dir, radius=protocol["foot_radius_m"]
            )
            write_json(
                assets_path,
                dict(
                    fields=str(fields_dir),
                    foot_fields=str(feet_dir),
                    config_sha256=sha256(config_path),
                    composite_cache_identity=bank.cache_identity,
                ),
            )
        specs.append(dict(variant=variant, plan=plan, stage_dir=str(v_dir)))

    (root / "protocol.json").write_bytes(protocol_bytes)
    write_json(root / "plans.json", specs)
    return root, specs


def _build_variant_env(
    root: Path, spec: dict, *, num_envs: int, seed: int, device: str
):
    protocol = json.loads((root / "protocol.json").read_text())
    directory = Path(spec["stage_dir"])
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
        scene_ids=[spec["variant"]["id"]],
        obstacle_phase_push=None,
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
    return env, protocol


def _load_cat_actor(ckpt: Path, env, protocol: dict, device: str):
    saved = torch.load(ckpt, map_location="cpu", weights_only=False)
    expected = build_contract(env, ppo_config(protocol, 1)).to_dict()
    old = copy.deepcopy(saved["field_contract"])
    old["schema"]["scene_names"] = expected["schema"]["scene_names"]
    exp_name = saved["curriculum"]["experiment"]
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


class _BatchedOnnxSession:
    """Slice batch rows for static batch=1 ONNX runtime sessions."""

    def __init__(self, session) -> None:
        self._session = session

    def get_inputs(self):
        return self._session.get_inputs()

    def run(self, output_names, input_feed):
        name, arr = next(iter(input_feed.items()))
        if len(arr) == 1:
            return self._session.run(output_names, input_feed)
        outs = [
            self._session.run(output_names, {name: arr[i : i + 1]})[0]
            for i in range(len(arr))
        ]
        return [np.concatenate(outs, axis=0)]


def _make_unitree_factory(env, policy_dir: Path, seed: int):
    import onnxruntime as ort
    import yaml

    onnx_path = policy_dir / "policy.onnx"
    yaml_path = policy_dir / "deploy.yaml"
    assert sha256(onnx_path) == UNITREE_POLICY_SHA
    assert sha256(yaml_path) == UNITREE_PARAMETERS_SHA
    cfg = yaml.safe_load(yaml_path.read_text())
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 1
    session = _BatchedOnnxSession(
        ort.InferenceSession(
            str(onnx_path), sess_options=opts, providers=["CPUExecutionProvider"]
        )
    )
    return lambda: IsaacLabG1Stand(env, cfg, session, seed)


def _apply_nominal_physics(native, state) -> None:
    state.options["noise_level"] = 0.0
    state.push_interval.fill_(100000)
    ctrl = native.cat_controller
    ctrl.kp_scale.fill_(1.0)
    ctrl.kd_scale.fill_(1.0)
    ctrl.rfi_scale.zero_()


def _yaw_from_quat(q: tuple[float, float, float, float]) -> float:
    w, x, y, z = q
    return atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))


def _upright_head_clearance(boxes: list[dict], xy: tuple[float, float]) -> float:
    best = inf
    for b in boxes:
        if b["kind"] != "roof":
            continue
        bx, by, bz = b["center"]
        lx, ly, lz = b["size"]
        bottom = bz - lz / 2
        if (
            abs(xy[0] - bx) <= lx / 2 + HEAD_RADIUS_M
            and abs(xy[1] - by) <= ly / 2 + HEAD_RADIUS_M
        ):
            best = min(best, bottom)
    return best


def _install_route_hook(
    env,
    goal_ids: tuple[int, ...],
    *,
    switch_radius_m: float,
    allow_corridor_detour: bool,
):
    """Follow planned intermediate waypoints without changing task goal=0."""
    state = env.cat_state
    (scene,) = state.manifest.scenes
    assert goal_ids[-1] == 0
    points = tuple(goal[:2] for goal in scene.goals)
    waypoints = torch.tensor(scene.goals, dtype=state.goals.dtype, device=env.device)
    followers = [
        StaticRoute(goal_ids, points, switch_radius_m=switch_radius_m)
        for _ in range(env.num_envs)
    ]
    old_refresh = state.refresh
    old_record = state.record_goal
    old_corridor = state.traversal_safety.corridor
    final_distance = waypoints[0, :2].new_full((env.num_envs,), float("inf"))
    step_flags: dict = {}

    def track_final_goal(_distance, safe):
        old_record(final_distance, safe)

    def follow(payload, controller, lengths, common):
        root = payload["root_position"]
        fresh = state._last_common != common
        if state._key != (common, state.generation):
            ids = []
            for follower, initial, xy in zip(
                followers, state.initial.tolist(), root[:, :2].tolist(), strict=True
            ):
                if initial:
                    follower.reset()
                else:
                    follower.advance(tuple(xy), is_fresh=fresh, in_corridor=True)
                ids.append(follower.goal)
            state.goal_ids.copy_(torch.as_tensor(ids, device=env.device))
            state.goals.copy_(waypoints[state.goal_ids])
            final_distance.copy_((root[:, :2] - waypoints[0, :2]).norm(dim=-1))
        old_refresh(payload, controller, lengths, common)
        if fresh:
            centers, radii, _ = payload["foot_cover"]
            heels = (centers[:, :, 0] - radii[None, :]).amin(dim=1)
            step_flags["latest"] = dict(
                heels=heels.cpu().numpy().copy(),
                flags=torch.stack([state.saved_outcomes[k] for k in FLAGS], 1)
                .cpu()
                .numpy()
                .copy(),
            )

    def corridor_filter(command, root, scene_ids):
        adjusted, cost = old_corridor(command, root, scene_ids)
        side = (state.goal_ids != 0) | (torch.abs(root[:, 1]) > 1.20)
        return torch.where(side[:, None], command, adjusted), cost

    state.refresh = follow
    state.record_goal = track_final_goal
    if allow_corridor_detour:
        state.traversal_safety.corridor = corridor_filter

    def restore() -> None:
        state.refresh = old_refresh
        state.record_goal = old_record
        state.traversal_safety.corridor = old_corridor

    return followers, points, step_flags, restore


def _obstacle_span(boxes: list[dict], mode: str) -> tuple[float, float, float]:
    """Return (xmin, xmax, y_center) of the mode-relevant obstacle."""
    kind = "roof" if mode == "duck" else "bar"
    rel = [b for b in boxes if b["kind"] == kind]
    assert rel, f"Expected boxes of kind {kind}"
    xmin = min(b["center"][0] - b["size"][0] / 2 for b in rel)
    xmax = max(b["center"][0] + b["size"][0] / 2 for b in rel)
    y_mid = sum(b["center"][1] for b in rel) / len(rel)
    return float(xmin), float(xmax), float(y_mid)


def _quiet_longest(quiet_flags: list[bool]) -> float:
    best = cur = 0
    for q in quiet_flags:
        cur = cur + 1 if q else 0
        best = max(best, cur)
    return round(best * DT, 3)


def _median_or_none(values: list[float]) -> float | None:
    return round(float(median(values)), 4) if values else None


@torch.inference_mode()
def _evaluate_variant_arm(
    env,
    cat_actor,
    unitree_factory,
    spec: dict,
    *,
    arm_name: str,
    n_ep: int,
    eval_seed: int,
    reference_initial: dict | None,
) -> tuple[dict, dict]:
    """Run closed-loop n_ep evaluation for one variant + arm with parity check."""
    state = env.cat_state
    native = env.unwrapped
    robot = native.scene["robot"].data
    variant = spec["variant"]
    plan = spec["plan"]

    if arm_name == "direct_goal_cat":
        goal_ids = (0,)
        cand = dict(mode="cross", expert="cat_traversal_v2")
        use_handoff = False
    elif arm_name == "geometric_shortest":
        goal_ids = tuple(plan["geo_goal_ids"])
        cand = plan["geometric_shortest"]
        use_handoff = False
    else:
        goal_ids = tuple(plan["planned_goal_ids"])
        cand = plan["planned"]
        use_handoff = True

    mode = cand["mode"]
    expert = cand["expert"]
    init_mode = (
        ExpertMode.UNITREE_WALK if use_handoff else ExpertMode.CAT_TRAVERSAL
    )
    need_cat = expert == "cat_traversal_v2"
    obs_xmin, obs_xmax, obs_y = (
        _obstacle_span(variant["boxes"], mode)
        if use_handoff and need_cat
        else (0.0, 0.0, 0.0)
    )

    actor = None
    followers, points, step_flags, restore_route = _install_route_hook(
        env,
        goal_ids,
        switch_radius_m=(
            0.30
            if (use_handoff and not need_cat)
            else (0.35 if use_handoff else 0.40)
        ),
        allow_corridor_detour=len(goal_ids) > 1,
    )
    try:
        cfg = HandoffConfig(blend_steps=10)
        if use_handoff:
            actor = MultiExpertHandoffActor(
                env, cat_actor, unitree_factory, cfg
            )
        _apply_nominal_physics(native, state)
        torch.manual_seed(eval_seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(eval_seed)
        ids = torch.arange(n_ep, device=env.device)
        state.allowed = (0,)
        env.reset_slots(ids)
        data = native.sim.data
        initial = dict(
            qpos=data.qpos.detach().cpu().numpy().copy(),
            qvel=data.qvel.detach().cpu().numpy().copy(),
            phase=state.gait.phase.detach().cpu().numpy().copy(),
            scene_ids=state.scene_ids.detach().cpu().numpy().copy(),
        )
        if reference_initial is not None:
            for key, arr in initial.items():
                np.testing.assert_array_equal(
                    arr, reference_initial[key], err_msg=f"{arm_name}:{key}"
                )
        torch.manual_seed(eval_seed)
        if actor is not None:
            actor.unitree.rng.manual_seed(eval_seed + 100_000_000)
            actor.initialize_episodes(ids, init_mode)
        _apply_nominal_physics(native, state)
        state._key = None
        state._last_common = None
        obs = native.observation_manager.compute()

        bars = [b for b in variant["boxes"] if b["kind"] == "bar"]
        roofs = [b for b in variant["boxes"] if b["kind"] == "roof"]
        slot_states = [
            dict(
                slot=slot,
                mode=init_mode,
                active=True,
                nav_steps=0,
                bars_cleared=[False] * len(bars),
                obstacle_cleared=(not need_cat) if use_handoff else False,
                h1_done=(not need_cat) if use_handoff else True,
                h1_step=None,
                h1_stable_1s=None,
                h2_done=(not need_cat) if use_handoff else True,
                h2_step=None,
                h2_stable_1s=None,
                arrived_goal=False,
                arrived_step=None,
                stand_dwell=0,
                entered_stand=False,
                stand_step=None,
                stand_steps=0,
                stand_quiet_flags=[],
                stand_final_2s_ang=[],
                collision=False,
                fall=False,
                invalid=False,
                nav_timeout=False,
            )
            for slot in range(n_ep)
        ]

        max_steps = NAV_STEP_LIMIT + (STAND_TARGET_STEPS if use_handoff else 0) + 50
        for step in range(1, max_steps + 1):
            _apply_nominal_physics(native, state)
            left_g = native.scene["cat_left_ground"].data.found.flatten(1).any(1)
            right_g = native.scene["cat_right_ground"].data.found.flatten(1).any(1)
            double_sup = (left_g & right_g).cpu().numpy()
            roots = (robot.root_link_pos_w - native.scene.env_origins).cpu().numpy()
            quats = robot.root_link_quat_w.cpu().numpy()
            lin_v = robot.root_link_lin_vel_w.norm(dim=-1).cpu().numpy()
            ang_v = robot.root_link_ang_vel_b.norm(dim=-1).cpu().numpy()

            # Keep MJLab's 1000-step cap from cutting off stand / 8.6 m detours.
            active_nav_or_stand = torch.tensor(
                [st["active"] for st in slot_states], device=env.device
            )
            if active_nav_or_stand.any():
                native.episode_length_buf[active_nav_or_stand] = torch.clamp(
                    native.episode_length_buf[active_nav_or_stand], max=900
                )

            if actor is not None:
                cmds = torch.zeros((n_ep, 3), device=env.device)
                target_modes = torch.tensor(
                    [_MODE_CODES[st["mode"]] for st in slot_states],
                    dtype=torch.int64,
                    device=env.device,
                )
                ramp_trigger = torch.zeros(n_ep, dtype=torch.bool, device=env.device)

                for idx, st in enumerate(slot_states):
                    if not st["active"]:
                        continue
                    rx, ry, _ = roots[idx]
                    yaw = _yaw_from_quat(tuple(quats[idx].tolist()))
                    lin = float(lin_v[idx])
                    ang = float(ang_v[idx])
                    wp_id = followers[idx].goal
                    target_xy = points[wp_id]
                    dist_goal = float(np.hypot(rx - points[0][0], ry - points[0][1]))

                    if st["mode"] is ExpertMode.UNITREE_WALK:
                        vx, vy, wz = compute_unitree_waypoint_command(
                            (float(rx), float(ry)),
                            (float(target_xy[0]), float(target_xy[1])),
                            yaw,
                            1.0,
                            UNITREE_LIMITS,
                        )
                        if step <= 25:
                            vx, vy, wz = 0.0, 0.0, 0.0
                        cmds[idx] = cmds.new_tensor((vx, vy, wz))

                        if not st["h1_done"]:
                            if mode == "cross":
                                enter_cat = rx >= obs_xmin - 1.35
                            else:
                                # Enter CAT ducking once aligned inside roof lane.
                                enter_cat = (
                                    rx >= obs_xmin - 1.25
                                    and abs(ry - obs_y) < 0.35
                                )
                            if enter_cat:
                                st["h1_done"] = True
                                st["h1_step"] = step
                                st["mode"] = ExpertMode.CAT_TRAVERSAL
                                target_modes[idx] = _MODE_CODES[
                                    ExpertMode.CAT_TRAVERSAL
                                ]
                                continue

                        if (
                            st["h2_done"]
                            and wp_id == 0
                            and dist_goal <= 0.35
                            and not bool(actor.mixer.ramping[idx])
                        ):
                            ramp_trigger[idx] = True
                        if (
                            wp_id == 0
                            and dist_goal <= 0.45
                            and not st["arrived_goal"]
                        ):
                            st["arrived_goal"] = True
                            st["arrived_step"] = step
                        head_clear = (
                            _upright_head_clearance(
                                variant["boxes"], (float(rx), float(ry))
                            )
                            >= cfg.stand_min_head_clearance_m
                        )
                        stand_ok = (
                            st["h2_done"]
                            and bool(actor.mixer.ramping[idx])
                            and dist_goal <= 0.45
                            and head_clear
                            and bool(double_sup[idx])
                            and lin < cfg.stand_enter_linear_m_s
                            and ang < cfg.stand_enter_angular_rad_s
                        )
                        st["stand_dwell"] = st["stand_dwell"] + 1 if stand_ok else 0
                        if st["stand_dwell"] >= cfg.stand_dwell_steps or (
                            bool(actor.mixer.ramping[idx])
                            and int(actor.mixer.ramp_step[idx]) >= cfg.ramp_steps
                            and head_clear
                            and bool(double_sup[idx])
                            and ang < 1.0
                        ):
                            st["entered_stand"] = True
                            st["stand_step"] = step
                            st["mode"] = ExpertMode.UNITREE_STAND
                            target_modes[idx] = _MODE_CODES[ExpertMode.UNITREE_STAND]

                    elif st["mode"] is ExpertMode.CAT_TRAVERSAL:
                        if not st["h2_done"] and st["obstacle_cleared"]:
                            exit_x = obs_xmax + (0.75 if mode == "cross" else 0.45)
                            if rx >= exit_x:
                                st["h2_done"] = True
                                st["h2_step"] = step
                                st["mode"] = ExpertMode.UNITREE_WALK
                                target_modes[idx] = _MODE_CODES[
                                    ExpertMode.UNITREE_WALK
                                ]
                                vx, vy, wz = compute_unitree_waypoint_command(
                                    (float(rx), float(ry)),
                                    (float(target_xy[0]), float(target_xy[1])),
                                    yaw,
                                    1.0,
                                    UNITREE_LIMITS,
                                )
                                cmds[idx] = cmds.new_tensor((vx, vy, wz))

                actor.set_commands(cmds)
                if ramp_trigger.any():
                    actor.start_ramp_brake(ramp_trigger, cmds)
                actor.set_modes(target_modes)
                actions = actor.predict(obs)
            else:
                actions = cat_actor.predict(obs)

            step_flags.clear()
            obs, _, done, _ = env.step(actions)
            latest = step_flags["latest"]
            after_roots = (
                robot.root_link_pos_w - native.scene.env_origins
            ).cpu().numpy()
            after_lin = robot.root_link_lin_vel_w.norm(dim=-1).cpu().numpy()
            after_ang = robot.root_link_ang_vel_b.norm(dim=-1).cpu().numpy()
            after_quat = robot.root_link_quat_w.cpu().numpy()
            left_a = native.scene["cat_left_ground"].data.found.flatten(1).any(1)
            right_a = native.scene["cat_right_ground"].data.found.flatten(1).any(1)
            after_double = (left_a & right_a).cpu().numpy()
            done_np = done.cpu().numpy().astype(bool)

            for idx, st in enumerate(slot_states):
                if not st["active"]:
                    continue
                fl = latest["flags"][idx]
                col = bool(fl[1:4].any())
                fal = bool(fl[0])
                inv = bool(fl[4])
                suc = bool(fl[6])
                if col:
                    st["collision"] = True
                if fal:
                    st["fall"] = True
                if inv:
                    st["invalid"] = True

                h1s = st["h1_step"]
                if (
                    h1s is not None
                    and st["h1_stable_1s"] is None
                    and (col or fal or inv)
                ):
                    st["h1_stable_1s"] = False
                elif (
                    h1s is not None
                    and st["h1_stable_1s"] is None
                    and step >= h1s + 50
                ):
                    st["h1_stable_1s"] = True

                h2s = st["h2_step"]
                if (
                    h2s is not None
                    and st["h2_stable_1s"] is None
                    and (col or fal or inv)
                ):
                    st["h2_stable_1s"] = False
                elif (
                    h2s is not None
                    and st["h2_stable_1s"] is None
                    and step >= h2s + 50
                ):
                    st["h2_stable_1s"] = True

                heel_x = float(latest["heels"][idx])
                arx, ary = float(after_roots[idx, 0]), float(after_roots[idx, 1])
                adist = float(np.hypot(arx - points[0][0], ary - points[0][1]))
                if suc or adist <= 0.45:
                    if not st["arrived_goal"]:
                        st["arrived_goal"] = True
                        st["arrived_step"] = step

                if use_handoff and need_cat:
                    if mode == "cross":
                        for bi, bar in enumerate(bars):
                            back = bar["center"][0] + bar["size"][0] / 2
                            half = bar["size"][1] / 2
                            if (
                                abs(ary - bar["center"][1]) < half
                                and heel_x > back + 0.015
                            ):
                                st["bars_cleared"][bi] = True
                        st["obstacle_cleared"] = all(st["bars_cleared"])
                    else:
                        roof = roofs[0]
                        back = roof["center"][0] + roof["size"][0] / 2
                        half = roof["size"][1] / 2
                        if (
                            arx > back + 0.05
                            and abs(ary - roof["center"][1]) < half
                        ):
                            st["obstacle_cleared"] = True

                if st["mode"] is ExpertMode.UNITREE_STAND:
                    st["stand_steps"] += 1
                    qw, qx, qy, qz = after_quat[idx].tolist()
                    tilt = float(
                        np.hypot(
                            2.0 * (qx * qz - qw * qy),
                            2.0 * (qw * qx + qy * qz),
                        )
                    )
                    quiet = (
                        not (col or fal or inv)
                        and bool(after_double[idx])
                        and float(after_lin[idx]) < 0.10
                        and float(after_ang[idx]) < 0.20
                        and tilt < 0.20
                    )
                    st["stand_quiet_flags"].append(quiet)
                    if st["stand_steps"] > STAND_TARGET_STEPS - FINAL_QUIET_STEPS:
                        st["stand_final_2s_ang"].append(float(after_ang[idx]))
                    if st["stand_steps"] >= STAND_TARGET_STEPS or col or fal or inv:
                        st["active"] = False
                else:
                    st["nav_steps"] += 1
                    if not use_handoff and st["arrived_goal"]:
                        st["active"] = False
                    elif col or fal or inv or (not use_handoff and done_np[idx]):
                        st["active"] = False
                    elif st["nav_steps"] >= NAV_STEP_LIMIT:
                        st["nav_timeout"] = True
                        st["active"] = False

            if not any(st["active"] for st in slot_states):
                break
    finally:
        if actor is not None:
            actor.restore()
        restore_route()

    nav_safe = [
        st["arrived_goal"]
        and not (st["collision"] or st["fall"] or st["invalid"] or st["nav_timeout"])
        for st in slot_states
    ]
    summary = dict(
        arm=arm_name,
        mode=mode,
        expert=expert,
        episodes=n_ep,
        nav_safe=sum(nav_safe),
        arrived_goal=sum(st["arrived_goal"] for st in slot_states),
        collision=sum(st["collision"] for st in slot_states),
        fall=sum(st["fall"] for st in slot_states),
        invalid=sum(st["invalid"] for st in slot_states),
        nav_timeout=sum(st["nav_timeout"] for st in slot_states),
        route_time_s_median=_median_or_none(
            [
                round(st["arrived_step"] * DT, 3)
                for st, ok in zip(slot_states, nav_safe, strict=True)
                if ok and st["arrived_step"] is not None
            ]
        ),
    )
    if use_handoff:
        stand_ok = [
            st["entered_stand"]
            and st["stand_steps"] >= STAND_TARGET_STEPS
            and not (st["collision"] or st["fall"] or st["invalid"])
            for st in slot_states
        ]
        summary.update(
            entered_stand=sum(st["entered_stand"] for st in slot_states),
            stand_survived_12s=sum(stand_ok),
            full_chain_safe_12s=sum(
                a and b for a, b in zip(nav_safe, stand_ok, strict=True)
            ),
            h1_stable_1s=sum(bool(st["h1_stable_1s"]) for st in slot_states)
            if need_cat
            else None,
            h2_stable_1s=sum(bool(st["h2_stable_1s"]) for st in slot_states)
            if need_cat
            else None,
            stand_quiet_final_2s=sum(
                len(st["stand_quiet_flags"]) >= FINAL_QUIET_STEPS
                and all(st["stand_quiet_flags"][-FINAL_QUIET_STEPS:])
                for st in slot_states
            ),
            stand_longest_quiet_s_median=_median_or_none(
                [_quiet_longest(st["stand_quiet_flags"]) for st in slot_states]
            ),
            stand_final_2s_ang_p95_median=_median_or_none(
                [
                    float(np.percentile(st["stand_final_2s_ang"], 95))
                    for st in slot_states
                    if st["stand_final_2s_ang"]
                ]
            ),
        )
    return summary, initial


def run_eval(args) -> dict:
    assert sha256(args.cat_checkpoint) == CAT_EXPERT_SHA256
    root = args.output / "assets"
    specs = json.loads((root / "plans.json").read_text())
    torch.set_num_threads(2)

    variant_reports = []
    for idx, spec in enumerate(specs):
        env, protocol = _build_variant_env(
            root,
            spec,
            num_envs=args.episodes,
            seed=args.seed + idx * 1000,
            device=args.device,
        )
        try:
            cat_actor = _load_cat_actor(
                args.cat_checkpoint, env, protocol, args.device
            )
            unitree_factory = _make_unitree_factory(
                env, args.unitree_dir, args.seed + idx * 1000
            )
            arms = {}
            ref = None
            for arm_name in (
                "direct_goal_cat",
                "geometric_shortest",
                "planned_multi_expert",
            ):
                arm_summary, initial = _evaluate_variant_arm(
                    env,
                    cat_actor,
                    unitree_factory,
                    spec,
                    arm_name=arm_name,
                    n_ep=args.episodes,
                    eval_seed=args.eval_seed + idx * 100,
                    reference_initial=ref,
                )
                if ref is None:
                    ref = initial
                arms[arm_name] = arm_summary
        finally:
            env.close()

        plan = spec["plan"]
        report = dict(
            variant_id=plan["variant_id"],
            expected_mode=plan["expected_mode"],
            expected_expert=plan["expected_expert"],
            selected_mode=plan["planned"]["mode"],
            selected_expert=plan["planned"]["expert"],
            selection_matches_expected=(
                plan["planned"]["mode"] == plan["expected_mode"]
                and plan["planned"]["expert"] == plan["expected_expert"]
            ),
            planning_p50_ms=plan["planning_p50_ms"],
            planning_p95_ms=plan["planning_p95_ms"],
            rejected=plan["rejected"],
            planned=plan["planned"],
            geometric_shortest=plan["geometric_shortest"],
            arms=arms,
        )
        variant_reports.append(report)
        print(
            f"[P3] {plan['variant_id']} sel={plan['planned']['mode']} "
            f"direct={arms['direct_goal_cat']['nav_safe']}/{args.episodes} "
            f"geo={arms['geometric_shortest']['nav_safe']}/{args.episodes} "
            f"planned={arms['planned_multi_expert']['nav_safe']}/{args.episodes}",
            flush=True,
        )

    all_p95 = max(r["planning_p95_ms"] for r in variant_reports)
    payload = dict(
        device=args.device,
        episodes_per_variant=args.episodes,
        exact_initial_state_matched=True,
        nominal_conditions=True,
        stand_horizon_s=round(STAND_TARGET_STEPS * DT, 1),
        cat_checkpoint=str(args.cat_checkpoint),
        cat_checkpoint_sha256=CAT_EXPERT_SHA256,
        unitree_dir=str(args.unitree_dir),
        planning_max_p95_ms=all_p95,
        all_selections_match_expected=all(
            r["selection_matches_expected"] for r in variant_reports
        ),
        variants=variant_reports,
    )
    out = args.output / "summary.json"
    write_json(out, payload)
    print(f"Wrote {out}")
    return payload


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--stage", choices=("prepare", "eval"), required=True
    )
    parser.add_argument(
        "--archive",
        type=Path,
        default=CODE / "runs/g1-cat-corridor-20261116-smoke",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=CODE / "runs/g1-p3-static-routing-20261203-v2",
    )
    parser.add_argument(
        "--cat-checkpoint",
        type=Path,
        default=CODE / "runs/g1-p2a-hurdle-retrain-20261203-v2/train/model_80.pt",
    )
    parser.add_argument(
        "--unitree-dir",
        type=Path,
        default=CODE / "runs/g1-unitree-velocity-corridor-20261125/upstream",
    )
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--episodes", type=int, default=32)
    parser.add_argument("--seed", type=int, default=20261203)
    parser.add_argument("--eval-seed", type=int, default=93001)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.stage == "prepare":
        prepare_p3_assets(args.archive, args.output)
    else:
        run_eval(args)


if __name__ == "__main__":
    main()
