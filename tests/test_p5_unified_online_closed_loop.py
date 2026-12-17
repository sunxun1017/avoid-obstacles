"""Unit tests for Stage 5 unified static + dynamic online supervisor."""

import numpy as np

from embodied_learning.data.field_scenes import FieldScene, SceneBox, voxelize_scene
from embodied_learning.tasks.cat_high_level_planner import Motion
from embodied_learning.tasks.cat_online_planner import (
    OnlineStaticPlanner,
    OnlineStaticPlannerConfig,
)
from embodied_learning.tasks.cat_static_route_generator import (
    ExpertCalibrationProfile,
)
from embodied_learning.tasks.cat_unified_online_supervisor import (
    DynamicClusterConfig,
    UnifiedOnlineSupervisor,
    UnifiedSupervisorConfig,
    _compute_static_wall_mask,
    extract_foreground_clusters,
)


def _box(
    x: float, y: float, b: float, l_m: float, w_m: float, h_m: float
) -> SceneBox:
    return SceneBox(
        center=(x, y, b + h_m / 2), half_size=(l_m / 2, w_m / 2, h_m / 2)
    )


def _sample_box_points(
    cx: float, cy: float, lx: float, wy: float, z0: float, z1: float
) -> np.ndarray:
    xs = np.linspace(cx - lx / 2, cx + lx / 2, max(2, int(np.ceil(lx / 0.10)) + 1))
    ys = np.linspace(cy - wy / 2, cy + wy / 2, max(2, int(np.ceil(wy / 0.10)) + 1))
    zs = np.linspace(z0, z1, 4)
    gx, gy, gz = np.meshgrid(xs, ys, zs, indexing="ij")
    return np.stack((gx.ravel(), gy.ravel(), gz.ravel()), axis=-1)


def test_extract_foreground_clusters_rejects_walls_bars_and_roofs():
    wall_pts = _sample_box_points(0.0, -1.16, 2.80, 0.12, 0.10, 1.50)
    bar_pts = _sample_box_points(0.0, 0.0, 0.18, 2.20, 0.02, 0.10)
    roof_pts = _sample_box_points(0.0, 0.0, 1.30, 2.20, 1.35, 1.49)
    ped_pts = _sample_box_points(0.85, 0.05, 0.42, 0.58, 0.65, 1.25)
    hits = np.concatenate((wall_pts, bar_pts, roof_pts, ped_pts), axis=0)

    clusters = extract_foreground_clusters(
        hits,
        robot_xy=(-1.20, 0.0),
        route_points=[(-1.20, 0.0), (2.80, 0.0)],
        config=DynamicClusterConfig(),
    )
    assert len(clusters) == 1
    assert abs(clusters[0].center_xy[0] - 0.85) < 0.25
    assert abs(clusters[0].center_xy[1] - 0.05) < 0.35
    assert clusters[0].span_xy_m <= 1.05


def test_moving_obstacle_masked_while_stalled_obstacle_promoted_to_static_replan():
    origin = (-3.4, -3.4, -0.2)
    shape = (171, 171, 51)
    vs = 0.04
    base_boxes = (
        _box(-0.10, -0.91, 0.0, 2.8, 0.12, 1.6),
        _box(-0.10, 0.91, 0.0, 2.8, 0.12, 1.6),
        _box(-0.10, -1.62, 0.0, 2.8, 1.30, 1.6),
        _box(0.0, 2.07, 1.35, 1.30, 2.20, 0.14),
        _box(-0.10, 3.23, 0.0, 2.8, 0.12, 1.6),
    )
    static_sc = FieldScene(
        id="u3_base",
        origin=origin,
        shape=shape,
        voxel_size=vs,
        boxes=base_boxes,
        starts=((-2.8, 0.0, 0.8),),
        goals=((2.8, 0.0, 0.8),),
    )
    occ_base = voxelize_scene(static_sc)

    planner = OnlineStaticPlanner(
        origin=origin,
        voxel_size=vs,
        goal_xy=(2.8, 0.0),
        config=OnlineStaticPlannerConfig(
            replan_period_s=0.40,
            min_route_wall_clear_m=0.32,
        ),
        profile=ExpertCalibrationProfile(robot_radius_m=0.50),
    )
    sup = UnifiedOnlineSupervisor(
        planner,
        config=UnifiedSupervisorConfig(
            stall_promote_s=1.20,
            velocity_min_samples=4,
        ),
    )
    rs = sup.update_static_map(occ_base, (-2.8, 0.0), now_s=0.1)
    assert rs is not None and rs.candidate.mode == "walk"

    # Moving obstacle inside center corridor -> masked out of static occupancy.
    moving_boxes = (*base_boxes, _box(0.40, 0.0, 0.0, 0.46, 0.85, 1.44))
    occ_with_blocker = voxelize_scene(
        FieldScene(
            id="u3_blk",
            origin=origin,
            shape=shape,
            voxel_size=vs,
            boxes=moving_boxes,
            starts=((-2.8, 0.0, 0.8),),
            goals=((2.8, 0.0, 0.8),),
        )
    )
    for k in range(5):
        t = 0.20 + k * 0.10
        cy = -0.35 + k * 0.12
        hits = _sample_box_points(0.40, cy, 0.42, 0.80, 0.65, 1.25)
        dec = sup.step_dynamic(hits, occ_base, (-1.80, 0.0), 0.50, t, rs)
        assert not dec.dynamic_promoted_static
    rs_moving = sup.update_static_map(occ_with_blocker, (-1.80, 0.0), now_s=0.70)
    assert rs_moving is not None and rs_moving.candidate.mode == "walk"

    # Blocker stalls at (0.40, 0.0) for >= 1.20 s -> unmasked & reroutes to duck.
    for k in range(16):
        t = 0.80 + k * 0.10
        hits = _sample_box_points(0.40, 0.0, 0.42, 0.80, 0.65, 1.25)
        dec = sup.step_dynamic(
            hits, occ_with_blocker, (-1.50, 0.0), 0.25, t, rs_moving
        )
    assert dec.dynamic_promoted_static
    assert sup.stalled_promotion_count == 1
    rs_rerouted = sup.update_static_map(occ_with_blocker, (-1.50, 0.0), now_s=2.40)
    assert rs_rerouted is not None and rs_rerouted.candidate.mode == "duck"
    assert sup.motion is Motion.CONTINUE


def test_recheckable_dynamic_detour_aborts_on_crossing_conflict():
    origin = (-3.4, -3.4, -0.2)
    shape = (171, 171, 51)
    vs = 0.04
    corridor = FieldScene(
        id="wide_corr",
        origin=origin,
        shape=shape,
        voxel_size=vs,
        boxes=(
            # Wall close on -y side so only LEFT detour is open initially.
            _box(0.0, -0.76, 0.0, 5.0, 0.12, 1.6),
            _box(0.0, 1.96, 0.0, 5.0, 0.12, 1.6),
        ),
        starts=((-2.8, 0.0, 0.8),),
        goals=((2.8, 0.0, 0.8),),
    )
    occ = voxelize_scene(corridor)
    planner = OnlineStaticPlanner(origin=origin, voxel_size=vs, goal_xy=(2.8, 0.0))
    sup = UnifiedOnlineSupervisor(
        planner,
        config=UnifiedSupervisorConfig(
            velocity_min_samples=4,
            stall_promote_s=2.0,
        ),
    )
    rs = sup.update_static_map(occ, (-1.50, 0.0), now_s=0.1)

    # First 4 scans drift toward -y (vy=-0.27 m/s) so LEFT (+y) is wide open.
    for k, cy in enumerate((0.20, 0.16, 0.12, 0.08)):
        hits = _sample_box_points(0.10, cy, 0.40, 0.56, 0.65, 1.25)
        sup.step_dynamic(
            hits, occ, (-1.40 + 0.05 * k, 0.0), 0.52, 0.2 + 0.15 * k, rs
        )
    assert sup.motion is Motion.LEFT

    # Next scans reverse rapidly toward +y into LEFT detour -> abort to STOP.
    for k, cy in enumerate((0.26, 0.48, 0.72, 0.96)):
        hits = _sample_box_points(0.10, cy, 0.40, 0.56, 0.65, 1.25)
        dec = sup.step_dynamic(
            hits, occ, (-1.10 + 0.05 * k, 0.25), 0.48, 0.80 + 0.15 * k, rs
        )
        if sup.detour_abort_count > 0:
            assert dec.motion is Motion.STOP
            break
    assert sup.detour_abort_count >= 1


def test_pre_skill_dynamic_gate_holds_before_hurdle_until_clear():
    origin = (-3.4, -3.4, -0.2)
    shape = (171, 171, 51)
    vs = 0.04
    hurdle_sc = FieldScene(
        id="u1_gate",
        origin=origin,
        shape=shape,
        voxel_size=vs,
        boxes=(
            _box(-0.60, -1.70, 0.0, 2.2, 1.20, 1.6),
            _box(-0.60, 1.16, 0.0, 2.2, 0.12, 1.6),
            _box(0.0, 0.0, 0.0, 0.18, 2.20, 0.10),
            _box(-0.60, 2.30, 0.0, 2.2, 2.20, 1.6),
        ),
        starts=((-2.8, 0.0, 0.8),),
        goals=((2.8, 0.0, 0.8),),
    )
    occ = voxelize_scene(hurdle_sc)
    planner = OnlineStaticPlanner(origin=origin, voxel_size=vs, goal_xy=(2.8, 0.0))
    sup = UnifiedOnlineSupervisor(planner)
    rs = sup.update_static_map(occ, (-1.50, 0.0), now_s=0.1)
    assert rs is not None and rs.candidate.mode == "cross"
    assert rs.obs_span is not None

    # Crosser approaches exit zone at realistic 0.28 m/s (conflict near t ~ 4 s).
    for k in range(5):
        t = 0.20 + k * 0.15
        cy = -1.25 + k * 0.042
        hits = _sample_box_points(0.95, cy, 0.42, 0.58, 0.65, 1.25)
        dec = sup.step_dynamic(hits, occ, (-1.45, 0.0), 0.40, t, rs)
    assert not dec.allow_cat_entry
    assert dec.motion is Motion.STOP

    # Crosser exits corridor -> once track expires + 2 clear scans, resumes.
    for k in range(5):
        t = 1.00 + k * 0.15
        dec = sup.step_dynamic(
            np.empty((0, 3)), occ, (-1.45, 0.0), 0.0, t, rs
        )
    assert dec.motion is Motion.CONTINUE
    assert dec.allow_cat_entry


def test_grazing_corridor_wall_rejection_preserves_adjacent_blocker():
    origin = (-3.4, -3.4, -0.2)
    shape = (171, 171, 51)
    vs = 0.04
    sc = FieldScene(
        id="grazing_corr",
        origin=origin,
        shape=shape,
        voxel_size=vs,
        boxes=(
            _box(-0.15, -1.16, 0.0, 3.30, 0.12, 1.6),
            _box(-0.15, 1.16, 0.0, 3.30, 0.12, 1.6),
        ),
        starts=((-2.8, 0.0, 0.8),),
        goals=((2.8, 0.0, 0.8),),
    )
    occ = voxelize_scene(sc)
    xs = np.linspace(-1.7, 1.4, 12)  # ~0.28 m grazing ray spacing > 0.11 m
    zs = np.linspace(0.60, 1.25, 4)
    wall_hits = np.array(
        [
            [x + ((i % 2) * 0.02 - 0.01), y, z]
            for y in (-1.10, 1.10)
            for i, x in enumerate(xs)
            for z in zs
        ],
        dtype=np.float64,
    )
    wall_mask = _compute_static_wall_mask(occ, wall_hits, origin, vs)
    clusters_empty = extract_foreground_clusters(
        wall_hits,
        robot_xy=(-2.0, 0.0),
        route_points=[(-2.0, 0.0), (2.8, 0.0)],
        config=DynamicClusterConfig(),
        static_wall_mask=wall_mask,
        origin=origin,
        voxel_size=vs,
    )
    assert clusters_empty == []

    # Compact blocker near wall_s at y=-0.60 must still be extracted cleanly.
    blocker_hits = _sample_box_points(0.40, -0.60, 0.42, 0.65, 0.60, 1.25)
    all_hits = np.concatenate((wall_hits, blocker_hits), axis=0)
    clusters = extract_foreground_clusters(
        all_hits,
        robot_xy=(-2.0, 0.0),
        route_points=[(-2.0, 0.0), (2.8, 0.0)],
        config=DynamicClusterConfig(),
        static_wall_mask=wall_mask,
        origin=origin,
        voxel_size=vs,
    )
    assert len(clusters) == 1
    assert abs(clusters[0].center_xy[0] - 0.40) < 0.25
    assert abs(clusters[0].center_xy[1] + 0.60) < 0.25


def test_moving_trail_masked_until_promoted_static_box_preserved():
    origin = (-3.4, -3.4, -0.2)
    shape = (171, 171, 51)
    vs = 0.04
    base_boxes = (
        _box(-0.10, -0.91, 0.0, 2.8, 0.12, 1.6),
        _box(-0.10, 0.91, 0.0, 2.8, 0.12, 1.6),
        _box(-0.10, -1.62, 0.0, 2.8, 1.30, 1.6),
        _box(0.0, 2.07, 1.35, 1.30, 2.20, 0.14),
        _box(-0.10, 3.23, 0.0, 2.8, 0.12, 1.6),
    )
    occ_base = voxelize_scene(
        FieldScene(
            id="u3_trail_base",
            origin=origin,
            shape=shape,
            voxel_size=vs,
            boxes=base_boxes,
            starts=((-2.8, 0.0, 0.8),),
            goals=((2.8, 0.0, 0.8),),
        )
    )
    planner = OnlineStaticPlanner(
        origin=origin,
        voxel_size=vs,
        goal_xy=(2.8, 0.0),
        config=OnlineStaticPlannerConfig(
            replan_period_s=0.40,
            min_route_wall_clear_m=0.32,
        ),
        profile=ExpertCalibrationProfile(robot_radius_m=0.50),
    )
    sup = UnifiedOnlineSupervisor(
        planner,
        config=UnifiedSupervisorConfig(stall_promote_s=1.20),
    )
    rs = sup.update_static_map(occ_base, (-2.8, 0.0), now_s=0.1)
    assert rs is not None and rs.candidate.mode == "walk"

    # Walk obstacle across > 1.6 s so older voxels (> 0.7 s ago) enter trail.
    trail_boxes = [
        _box(0.40, -0.50 + 0.10 * k, 0.0, 0.42, 0.56, 1.40) for k in range(12)
    ]
    for k in range(12):
        t = 0.20 + k * 0.15
        cy = -0.50 + 0.10 * k
        hits = _sample_box_points(0.40, cy, 0.40, 0.54, 0.65, 1.25)
        dec = sup.step_dynamic(hits, occ_base, (-2.0, 0.0), 0.45, t, rs)
        assert not dec.dynamic_promoted_static

    occ_trail = voxelize_scene(
        FieldScene(
            id="u3_trail_ghosts",
            origin=origin,
            shape=shape,
            voxel_size=vs,
            boxes=(*base_boxes, trail_boxes[0], trail_boxes[-1]),
            starts=((-2.8, 0.0, 0.8),),
            goals=((2.8, 0.0, 0.8),),
        )
    )
    filtered = sup.filter_static_occupancy(occ_trail)
    ix_old = int(round((0.40 - origin[0]) / vs))
    iy_old = int(round((-0.50 - origin[1]) / vs))
    iz_torso = int(round((0.70 - origin[2]) / vs))
    assert not bool(filtered[ix_old, iy_old, iz_torso])

    # Now stall a blocker at (0.40, 0.0), promote, and reroute to duck.
    occ_blk = voxelize_scene(
        FieldScene(
            id="u3_promoted",
            origin=origin,
            shape=shape,
            voxel_size=vs,
            boxes=(*base_boxes, _box(0.40, 0.0, 0.0, 0.46, 0.85, 1.44)),
            starts=((-2.8, 0.0, 0.8),),
            goals=((2.8, 0.0, 0.8),),
        )
    )
    for k in range(18):
        t = 2.10 + k * 0.15
        hits = _sample_box_points(0.40, 0.0, 0.42, 0.80, 0.65, 1.25)
        dec = sup.step_dynamic(hits, occ_blk, (-1.60, 0.0), 0.10, t, rs)
    assert dec.dynamic_promoted_static
    rs_duck = sup.update_static_map(occ_blk, (-1.60, 0.0), now_s=4.9)
    assert rs_duck is not None and rs_duck.candidate.mode == "duck"
    assert len(sup._promoted_static_boxes) == 1
    dec_after = sup.step_dynamic(
        _sample_box_points(0.40, 0.0, 0.42, 0.80, 0.65, 1.25),
        occ_blk,
        (-1.60, 0.0),
        0.35,
        5.0,
        rs_duck,
    )
    assert not dec_after.dynamic_detected


def test_time_indexed_pre_entry_hold_and_non_cat_noop():
    origin = (-3.4, -3.4, -0.2)
    shape = (171, 171, 51)
    vs = 0.04
    hurdle_sc = FieldScene(
        id="u1_gate_exact",
        origin=origin,
        shape=shape,
        voxel_size=vs,
        boxes=(
            _box(-0.60, -1.70, 0.0, 2.2, 1.20, 1.6),
            _box(-0.60, 1.16, 0.0, 2.2, 0.12, 1.6),
            _box(0.0, 0.0, 0.0, 0.18, 2.20, 0.10),
            _box(-0.60, 2.30, 0.0, 2.2, 2.20, 1.6),
        ),
        starts=((-2.8, 0.0, 0.8),),
        goals=((2.8, 0.0, 0.8),),
    )
    occ = voxelize_scene(hurdle_sc)
    planner = OnlineStaticPlanner(origin=origin, voxel_size=vs, goal_xy=(2.8, 0.0))
    sup = UnifiedOnlineSupervisor(planner)
    assert sup.allow_cat_entry(None, 0.5, robot_xy=(-2.0, 0.0))
    assert sup.pre_entry_hold_count == 0

    rs = sup.update_static_map(occ, (-1.50, 0.0), now_s=0.1)
    assert rs is not None and rs.candidate.mode == "cross"
    for k in range(6):
        t = 0.20 + k * 0.15
        cy = -1.25 + k * 0.042
        hits = _sample_box_points(0.95, cy, 0.42, 0.58, 0.65, 1.25)
        dec = sup.step_dynamic(hits, occ, (-1.45, 0.0), 0.40, t, rs)
    assert not dec.allow_cat_entry
    assert dec.motion is Motion.STOP
    assert sup.pre_entry_hold_count == 1

    # 1-scan clear must NOT release hold; >=3 consecutive clear scans release.
    for k in range(7):
        t = 1.20 + k * 0.15
        cy = 1.05 + k * 0.042
        hits = _sample_box_points(0.95, cy, 0.42, 0.58, 0.65, 1.25)
        dec = sup.step_dynamic(hits, occ, (-1.45, 0.0), 0.0, t, rs)
        if k == 3:
            assert not dec.allow_cat_entry
            assert dec.motion is Motion.STOP
    assert dec.allow_cat_entry
    assert dec.motion is Motion.CONTINUE


def test_wall_end_cap_rejection_preserves_pedestrians_and_blockers():
    origin = (-3.4, -3.4, -0.2)
    shape = (171, 171, 51)
    vs = 0.04
    u3_sc = FieldScene(
        id="u3_caps",
        origin=origin,
        shape=shape,
        voxel_size=vs,
        boxes=(
            _box(-0.10, -0.91, 0.0, 2.8, 0.12, 1.6),
            _box(-0.10, 0.91, 0.0, 2.8, 0.12, 1.6),
            _box(-0.10, -1.62, 0.0, 2.8, 1.30, 1.6),
            _box(0.0, 2.07, 1.35, 1.30, 2.20, 0.14),
            _box(-0.10, 3.23, 0.0, 2.8, 0.12, 1.6),
        ),
        starts=((-2.8, 0.0, 0.8),),
        goals=((2.8, 0.0, 0.8),),
    )
    occ_u3 = voxelize_scene(u3_sc)
    cap_hits = np.concatenate(
        (
            _sample_box_points(-1.46, 0.91, 0.08, 0.12, 0.60, 1.25),
            _sample_box_points(-1.46, -0.91, 0.08, 0.12, 0.60, 1.25),
        ),
        axis=0,
    )
    wm_u3 = _compute_static_wall_mask(occ_u3, cap_hits, origin, vs)
    assert (
        extract_foreground_clusters(
            cap_hits,
            robot_xy=(-1.80, 0.50),
            route_points=[(-1.80, 0.50), (-1.80, 1.08), (2.8, 0.0)],
            config=DynamicClusterConfig(),
            static_wall_mask=wm_u3,
            origin=origin,
            voxel_size=vs,
        )
        == []
    )
    blk_hits = _sample_box_points(0.40, -0.42, 0.42, 0.80, 0.60, 1.25)
    cl_blk = extract_foreground_clusters(
        blk_hits,
        robot_xy=(-1.80, 0.0),
        route_points=[(-1.80, 0.0), (2.8, 0.0)],
        config=DynamicClusterConfig(),
        static_wall_mask=wm_u3,
        origin=origin,
        voxel_size=vs,
    )
    assert len(cl_blk) == 1 and abs(cl_blk[0].center_xy[0] - 0.40) < 0.25

    u1_sc = FieldScene(
        id="u1_caps",
        origin=origin,
        shape=shape,
        voxel_size=vs,
        boxes=(
            _box(-0.60, -1.70, 0.0, 2.2, 1.20, 1.6),
            _box(-0.60, 1.16, 0.0, 2.2, 0.12, 1.6),
            _box(0.0, 0.0, 0.0, 0.18, 2.20, 0.10),
        ),
        starts=((-2.8, 0.0, 0.8),),
        goals=((2.8, 0.0, 0.8),),
    )
    occ_u1 = voxelize_scene(u1_sc)
    ped_hits = _sample_box_points(0.95, -1.25, 0.42, 0.58, 0.65, 1.25)
    wm_u1 = _compute_static_wall_mask(occ_u1, ped_hits, origin, vs)
    cl_ped = extract_foreground_clusters(
        ped_hits,
        robot_xy=(-1.45, 0.0),
        route_points=[(-1.45, 0.0), (2.8, 0.0)],
        config=DynamicClusterConfig(),
        static_wall_mask=wm_u1,
        origin=origin,
        voxel_size=vs,
    )
    assert len(cl_ped) == 1
    assert abs(cl_ped[0].center_xy[0] - 0.95) < 0.20
    assert abs(cl_ped[0].center_xy[1] + 1.25) < 0.20


def test_same_mode_promoted_static_handoff_releases_halt():
    origin = (-3.4, -3.4, -0.2)
    shape = (171, 171, 51)
    vs = 0.04
    sc = FieldScene(
        id="same_mode_handoff",
        origin=origin,
        shape=shape,
        voxel_size=vs,
        boxes=(
            _box(-0.10, -0.91, 0.0, 2.8, 0.12, 1.6),
            _box(-0.10, 0.91, 0.0, 2.8, 0.12, 1.6),
            _box(0.40, 0.0, 0.0, 0.46, 0.85, 1.44),
            _box(-0.10, -1.62, 0.0, 2.8, 1.30, 1.6),
            _box(0.0, 2.07, 1.35, 1.30, 2.20, 0.14),
            _box(-0.10, 3.23, 0.0, 2.8, 0.12, 1.6),
        ),
        starts=((-2.8, 0.0, 0.8),),
        goals=((2.8, 0.0, 0.8),),
    )
    occ = voxelize_scene(sc)
    planner = OnlineStaticPlanner(
        origin=origin,
        voxel_size=vs,
        goal_xy=(2.8, 0.0),
        config=OnlineStaticPlannerConfig(
            replan_period_s=0.40,
            min_route_wall_clear_m=0.32,
        ),
        profile=ExpertCalibrationProfile(robot_radius_m=0.50),
    )
    sup = UnifiedOnlineSupervisor(
        planner,
        config=UnifiedSupervisorConfig(stall_promote_s=1.20),
    )
    rs = sup.update_static_map(occ, (-1.80, 0.40), now_s=0.1)
    assert rs is not None and rs.candidate.mode == "duck"

    # Side static obstacle clear of the duck route stalls and gets promoted.
    for k in range(18):
        t = 0.20 + k * 0.12
        hits = _sample_box_points(-2.60, 1.15, 0.40, 0.56, 0.65, 1.25)
        dec = sup.step_dynamic(hits, occ, (-1.80, 0.40), 0.10, t, rs)
    assert dec.dynamic_promoted_static
    sup.motion = Motion.UNAVAILABLE
    sup._current_gain = 0.0
    rs2 = sup.update_static_map(occ, (-1.80, 0.40), now_s=2.60)
    assert rs2 is not None and rs2.candidate.mode == "duck"
    assert len(sup._promoted_static_boxes) == 1
    assert sup.motion is Motion.CONTINUE
    assert sup._current_gain == 1.0


def test_ever_free_novelty_rejects_all_wall_corners_and_detects_entering_obstacle():
    origin = (-3.4, -3.4, -0.2)
    shape = (171, 171, 51)
    vs = 0.04
    u1_sc = FieldScene(
        id="u1_novelty",
        origin=origin,
        shape=shape,
        voxel_size=vs,
        boxes=(
            _box(-0.60, -1.70, 0.0, 2.2, 1.20, 1.6),
            _box(-0.60, 1.16, 0.0, 2.2, 0.12, 1.6),
            _box(0.0, 0.0, 0.0, 0.18, 2.20, 0.10),
        ),
        starts=((-2.8, 0.0, 0.8),),
        goals=((2.8, 0.0, 0.8),),
    )
    occ = voxelize_scene(u1_sc)
    known = np.ones(shape, dtype=bool)
    planner = OnlineStaticPlanner(origin=origin, voxel_size=vs, goal_xy=(2.8, 0.0))
    sup = UnifiedOnlineSupervisor(planner)
    rs = sup.update_static_map(occ, (-2.8, 0.0), now_s=0.1, known_mask=known)
    assert rs is not None and rs.candidate.mode == "cross"

    # Hits across static faces, SW corner (-1.70, -1.40), end-cap -> ignored.
    wall_hits = np.concatenate(
        (
            _sample_box_points(-1.68, -1.40, 0.04, 0.48, 0.55, 1.25),
            _sample_box_points(-1.68, 1.16, 0.04, 0.12, 0.55, 1.25),
            _sample_box_points(-0.60, -1.10, 2.20, 0.08, 0.55, 1.25),
        ),
        axis=0,
    )
    dec_wall = sup.step_dynamic(
        wall_hits, occ, (-2.0, 0.0), 0.45, 0.25, rs, known_mask=known
    )
    assert not dec_wall.dynamic_detected
    assert dec_wall.track is None

    # Pedestrian entering at (0.95, -1.25) (0.22 m from block_right) -> unclipped.
    ped_hits = _sample_box_points(0.95, -1.25, 0.46, 0.62, 0.60, 1.25)
    dec_ped = sup.step_dynamic(
        np.concatenate((wall_hits, ped_hits), axis=0),
        occ,
        (-1.45, 0.0),
        0.45,
        0.40,
        rs,
        known_mask=known,
    )
    assert dec_ped.dynamic_detected
    assert dec_ped.track is not None
    cx = 0.5 * (dec_ped.track.bounds.lower[0] + dec_ped.track.bounds.upper[0])
    cy = 0.5 * (dec_ped.track.bounds.lower[1] + dec_ped.track.bounds.upper[1])
    assert abs(cx - 0.95) < 0.10
    assert abs(cy + 1.25) < 0.10


def test_filter_clears_leftover_ankle_voxels_while_preserving_static_bar():
    origin = (-3.4, -3.4, -0.2)
    shape = (171, 171, 51)
    vs = 0.04
    sc = FieldScene(
        id="u1_ankles",
        origin=origin,
        shape=shape,
        voxel_size=vs,
        boxes=(
            _box(-0.60, -1.70, 0.0, 2.2, 1.20, 1.6),
            _box(-0.60, 1.16, 0.0, 2.2, 0.12, 1.6),
            _box(0.0, 0.0, 0.0, 0.18, 2.20, 0.10),
        ),
        starts=((-2.8, 0.0, 0.8),),
        goals=((2.8, 0.0, 0.8),),
    )
    occ_bar = voxelize_scene(sc)
    known = np.ones(shape, dtype=bool)
    planner = OnlineStaticPlanner(origin=origin, voxel_size=vs, goal_xy=(2.8, 0.0))
    sup = UnifiedOnlineSupervisor(planner)
    rs = sup.update_static_map(occ_bar, (-2.8, 0.0), now_s=0.1, known_mask=known)
    assert rs is not None and rs.candidate.mode == "cross"

    # Walk pedestrian so moving_trail records x=0.95 across y=-0.40..+0.40.
    for k in range(8):
        t = 0.20 + k * 0.12
        cy = -0.40 + k * 0.10
        hits = _sample_box_points(0.95, cy, 0.42, 0.58, 0.65, 1.25)
        sup.step_dynamic(hits, occ_bar, (-1.8, 0.0), 0.45, t, rs, known_mask=known)

    # Inject leftover ankle voxels (z=0.06 only; tall_z already carved free).
    occ_ankles = occ_bar.copy()
    ix_ped = int(round((0.95 - origin[0]) / vs))
    iy_ped = int(round((0.00 - origin[1]) / vs))
    iz_ank = int(round((0.06 - origin[2]) / vs))
    occ_ankles[ix_ped - 1 : ix_ped + 2, iy_ped - 2 : iy_ped + 3, iz_ank] = True

    sup.update_static_map(occ_ankles, (-1.8, 0.0), now_s=1.20, known_mask=known)
    filtered = sup.filter_static_occupancy(occ_ankles)
    assert not bool(filtered[ix_ped, iy_ped, iz_ank])
    ix_bar = int(round((0.00 - origin[0]) / vs))
    assert bool(filtered[ix_bar, iy_ped, iz_ank])


def test_pre_entry_hold_does_not_thrash_stop_slow_during_crossing():
    origin = (-3.4, -3.4, -0.2)
    shape = (171, 171, 51)
    vs = 0.04
    hurdle_sc = FieldScene(
        id="u1_no_thrash",
        origin=origin,
        shape=shape,
        voxel_size=vs,
        boxes=(
            _box(-0.60, -1.70, 0.0, 2.2, 1.20, 1.6),
            _box(-0.60, 1.16, 0.0, 2.2, 0.12, 1.6),
            _box(0.0, 0.0, 0.0, 0.18, 2.20, 0.10),
        ),
        starts=((-2.8, 0.0, 0.8),),
        goals=((2.8, 0.0, 0.8),),
    )
    occ = voxelize_scene(hurdle_sc)
    known = np.ones(shape, dtype=bool)
    planner = OnlineStaticPlanner(origin=origin, voxel_size=vs, goal_xy=(2.8, 0.0))
    sup = UnifiedOnlineSupervisor(
        planner,
        config=UnifiedSupervisorConfig(
            estimate_velocity=True,
            ramp_duration_s=0.80,
        ),
    )
    rs = sup.update_static_map(
        occ, (-1.45, 0.0), now_s=0.1, known_mask=known
    )
    assert rs is not None and rs.candidate.mode == "cross"

    hold_started_s: float | None = None
    for k in range(35):
        t = 0.20 + k * 0.10
        cy = -1.10 + k * 0.028
        hits = _sample_box_points(0.95, cy, 0.42, 0.58, 0.65, 1.25)
        dec = sup.step_dynamic(
            hits, occ, (-1.45, 0.0), 0.35, t, rs, known_mask=known
        )
        assert not dec.allow_cat_entry
        if hold_started_s is None:
            hold_started_s = t
        assert dec.motion is Motion.STOP
        if t - hold_started_s >= 0.85:
            assert dec.gain == 0.0

    assert sup.dynamic_yield_count <= 2

    dec_rel = None
    for k in range(6):
        t = 3.80 + k * 0.10
        cy = 1.10 + k * 0.028
        hits = _sample_box_points(0.95, cy, 0.42, 0.58, 0.65, 1.25)
        dec_rel = sup.step_dynamic(
            hits, occ, (-1.45, 0.0), 0.0, t, rs, known_mask=known
        )
    assert dec_rel is not None
    assert dec_rel.allow_cat_entry
    assert dec_rel.motion is Motion.CONTINUE
    assert dec_rel.gain == 1.0


def test_slow_moving_crosser_never_falsely_promotes_as_stalled():
    from embodied_learning.tasks.cat_high_level_planner import Bounds
    from embodied_learning.tasks.cat_unified_online_supervisor import (
        DetectedCluster,
        DynamicObstacleTracker,
    )

    for est_vel in (True, False):
        tracker = DynamicObstacleTracker(
            UnifiedSupervisorConfig(
                estimate_velocity=est_vel,
                velocity_min_samples=4,
                stall_promote_s=1.20,
            )
        )
        # Continuous 0.28 m/s walk across 2.5 s (> stall_promote_s) must not promote.
        for k in range(25):
            t = 0.10 * (k + 1)
            cy = -1.20 + k * 0.028
            cluster = DetectedCluster(
                center_xy=(0.95, cy),
                bounds=Bounds((0.72, cy - 0.30), (1.18, cy + 0.30)),
                hit_count=24,
                span_xy_m=0.60,
            )
            _, promoted = tracker.observe(cluster, t)
            assert not promoted

        # Now stop at y=0.0 across 1.5 s -> must promote once stationary.
        promoted = False
        for k in range(16):
            t = 2.70 + 0.10 * k
            cluster = DetectedCluster(
                center_xy=(0.95, 0.0),
                bounds=Bounds((0.72, -0.30), (1.18, 0.30)),
                hit_count=24,
                span_xy_m=0.60,
            )
            _, promoted = tracker.observe(cluster, t)
        assert promoted
