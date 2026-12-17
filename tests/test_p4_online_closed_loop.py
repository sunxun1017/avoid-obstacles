"""Tests for Stage 4 double-buffered async fields, foot GF, and P4 replanning."""

import time

import torch

from embodied_learning.data.field_scenes import FieldScene, SceneBox, voxelize_scene
from embodied_learning.perception.async_field import AsyncFieldMap
from embodied_learning.perception.occupancy import OccupancyMapper, OccupancySnapshot
from embodied_learning.perception.online_field import OnlineFieldMap
from embodied_learning.perception.rays import RayMeasurements
from embodied_learning.perception.voxel_field import (
    VoxelPotentialField,
    sample_source_field,
)
from embodied_learning.tasks.cat_foot_guidance import rebuild_guidance
from embodied_learning.tasks.cat_online import CatOnlineFields, rebuild_guidance_gpu
from embodied_learning.tasks.cat_online_planner import (
    OnlineStaticPlanner,
    OnlineStaticPlannerConfig,
)
from embodied_learning.tasks.cat_static_route_generator import (
    ExpertCalibrationProfile,
)


def _box(
    x: float, y: float, b: float, l_m: float, w_m: float, h_m: float
) -> SceneBox:
    return SceneBox(
        center=(x, y, b + h_m / 2), half_size=(l_m / 2, w_m / 2, h_m / 2)
    )


def test_rebuild_guidance_gpu_matches_cpu_reference():
    shape = (24, 20, 12)
    origin = (-1.0, -0.8, 0.0)
    vs = 0.04
    xs = origin[0] + torch.arange(shape[0], dtype=torch.float32) * vs
    ys = origin[1] + torch.arange(shape[1], dtype=torch.float32) * vs
    zs = origin[2] + torch.arange(shape[2], dtype=torch.float32) * vs
    gx, gy, gz = torch.meshgrid(xs, ys, zs, indexing="ij")
    goal = (0.6, 0.2, 0.4)
    occ = torch.zeros(shape, dtype=torch.bool)
    occ[10:12, 8:12, :4] = True
    sdf = torch.where(occ, -0.04, 0.18).to(torch.float32)
    sdf_grad = torch.stack(
        (gx * 0.0 + 0.1, gy * 0.2 - 0.3, gz * 0.1 + 0.4), dim=-1
    )
    geo_grad = torch.stack((gx - goal[0], gy - goal[1], gz - goal[2]), dim=-1)
    field = VoxelPotentialField(
        sdf=sdf,
        geodesic=torch.norm(geo_grad, dim=-1),
        sdf_gradient=sdf_grad,
        geodesic_gradient=geo_grad,
        guidance=torch.zeros((*shape, 3), dtype=torch.float32),
        known=torch.ones(shape, dtype=torch.bool),
        reachable=~occ,
        occupied=occ,
        origin=origin,
        voxel_size=vs,
    )
    ref = rebuild_guidance(field, goal, influence_radius=0.30)
    gpu = rebuild_guidance_gpu(
        field, torch.tensor(goal, dtype=torch.float32), influence_radius=0.30
    )
    assert float((ref - gpu).abs().max()) < 1e-5


def _make_clear_rays(device="cpu"):
    origins = torch.tensor([[[0.0, 0.0, 0.4], [0.0, 0.0, 0.4]]], device=device)
    endpoints = torch.tensor([[[0.4, 0.0, 0.4], [0.2, 0.2, 0.4]]], device=device)
    valid = torch.ones((1, 2), dtype=torch.bool, device=device)
    hit = torch.tensor([[True, False]], dtype=torch.bool, device=device)
    return RayMeasurements(origins, endpoints, valid, hit)


def test_double_buffered_goal_switch_has_zero_blackout():
    shape = (24, 24, 24)
    origin = (-0.4, -0.4, -0.1)
    vs = 0.04
    mapper = OccupancyMapper(1, shape, voxel_size=vs, origin=origin)
    snap_occ = torch.zeros((1, *shape), dtype=torch.bool)
    snap_occ[0, 12, 12, :6] = True
    snap_known = torch.ones((1, *shape), dtype=torch.bool)
    snap = OccupancySnapshot(
        log_odds=torch.zeros((1, *shape)),
        occupied=snap_occ,
        known_mask=snap_known,
        observed=snap_known,
        origin=torch.tensor([origin], dtype=torch.float32),
        voxel_size=vs,
    )
    g1 = torch.tensor([[0.3, 0.0, 0.4]], dtype=torch.float32)
    g2 = torch.tensor([[0.4, 0.2, 0.4]], dtype=torch.float32)
    pos = torch.zeros((1, 11, 3), dtype=torch.float32)

    single = AsyncFieldMap(
        mapper, max_rays=8, double_buffer_goal_switch=False
    )
    with single:
        single.publish_snapshot(snap, g1, timestamp=time.monotonic())
        assert int(single.goal_switch_count[0]) == 0
        single.update(_make_clear_rays(), g2, timestamp=time.monotonic())
        assert int(single.goal_switch_count[0]) == 1
        q_single = single.sample(pos, timestamp=time.monotonic())
        assert not bool(q_single.sample.guidance_valid.all())
        assert int(single.goal_switch_blackout_steps[0]) == 1

    mapper_db = OccupancyMapper(1, shape, voxel_size=vs, origin=origin)
    dbl = AsyncFieldMap(
        mapper_db, max_rays=8, double_buffer_goal_switch=True
    )
    with dbl:
        dbl.update(_make_clear_rays(), g1, timestamp=time.monotonic())
        deadline = time.monotonic() + 8.0
        while int(dbl.diagnostics()["active_goal_versions"][0]) < 1:
            dbl.poll()
            assert time.monotonic() < deadline
            time.sleep(0.02)
        t0 = time.monotonic()
        dbl.update(_make_clear_rays(), g2, timestamp=t0)
        q_db = dbl.sample(pos, timestamp=time.monotonic())
        assert bool(q_db.sample.guidance_valid.all())
        assert int(dbl.goal_switch_blackout_steps[0]) == 0
        deadline = time.monotonic() + 8.0
        while int(dbl.diagnostics()["active_goal_versions"][0]) < 2:
            dbl.poll()
            assert time.monotonic() < deadline
            time.sleep(0.02)
        occ_out = dbl.latest_occupancy(0)
        assert occ_out is not None
        assert bool(occ_out[1].any())


def test_online_planner_dead_end_replan_commit_lock_and_obstacle_span():
    origin = (-3.4, -3.4, -0.2)
    shape = (171, 171, 51)
    vs = 0.04
    base_boxes = [
        _box(-0.2, -1.16, 0.0, 3.2, 0.12, 1.6),
        _box(-0.2, 1.16, 0.0, 3.2, 0.12, 1.6),
        _box(0.0, 2.30, 0.0, 3.6, 2.20, 1.6),
    ]
    partial_sc = FieldScene(
        id="partial",
        origin=origin,
        shape=shape,
        voxel_size=vs,
        boxes=tuple(base_boxes),
        starts=((-2.8, 0.0, 0.8),),
        goals=((2.8, 0.0, 0.8),),
    )
    full_sc = FieldScene(
        id="full",
        origin=origin,
        shape=shape,
        voxel_size=vs,
        boxes=(*base_boxes, _box(1.35, 0.0, 0.0, 0.18, 2.20, 1.6)),
        starts=((-2.8, 0.0, 0.8),),
        goals=((2.8, 0.0, 0.8),),
    )
    occ_partial = voxelize_scene(partial_sc)
    occ_full = voxelize_scene(full_sc)

    planner = OnlineStaticPlanner(
        origin=origin,
        voxel_size=vs,
        goal_xy=(2.8, 0.0),
        config=OnlineStaticPlannerConfig(replan_period_s=0.5),
    )
    st0 = planner.update(occ_partial, (-2.8, 0.0), now_s=0.1, committed=False)
    assert st0 is not None and st0.candidate.mode == "walk"

    st_locked = planner.update(occ_full, (-0.5, 0.0), now_s=0.2, committed=True)
    assert st_locked is not None and st_locked.candidate.mode == "walk"

    st_re = planner.update(occ_full, (-0.5, 0.0), now_s=0.25, committed=False)
    assert st_re is not None and st_re.candidate.mode == "right"
    assert planner.invalidation_replans == 1
    assert planner.route_modes_history == ["walk", "right"]

    hurdle_sc = FieldScene(
        id="hurdle",
        origin=origin,
        shape=shape,
        voxel_size=vs,
        boxes=(
            _box(0.0, -1.70, 0.0, 3.4, 1.20, 1.6),
            _box(0.0, 1.16, 0.0, 3.4, 0.12, 1.6),
            _box(0.0, 0.0, 0.0, 0.18, 2.20, 0.100),
            _box(0.0, 2.30, 0.0, 3.4, 2.20, 1.6),
        ),
        starts=((-2.8, 0.0, 0.8),),
        goals=((2.8, 0.0, 0.8),),
    )
    p2 = OnlineStaticPlanner(origin=origin, voxel_size=vs, goal_xy=(2.8, 0.0))
    st_h = p2.update(voxelize_scene(hurdle_sc), (-2.8, 0.0), now_s=0.1)
    assert st_h is not None and st_h.candidate.mode == "cross"
    assert st_h.obs_span is not None
    xmin, xmax, _ = st_h.obs_span
    assert -0.15 <= xmin <= -0.05 and 0.05 <= xmax <= 0.15


def test_online_planner_near_wall_snap_keeps_detour():
    origin = (-3.4, -3.4, -0.2)
    shape = (171, 171, 51)
    vs = 0.04
    boxes = (
        _box(-0.15, -1.16, 0.0, 3.30, 0.12, 1.6),
        _box(-0.15, 1.16, 0.0, 3.30, 0.12, 1.6),
        _box(1.35, 0.0, 0.0, 0.20, 2.20, 1.6),
        _box(-0.15, 2.30, 0.0, 3.30, 2.20, 1.6),
    )
    sc = FieldScene(
        id="dead_end_snap",
        origin=origin,
        shape=shape,
        voxel_size=vs,
        boxes=boxes,
        starts=((-2.8, 0.0, 0.8),),
        goals=((2.8, 0.0, 0.8),),
    )
    occ = voxelize_scene(sc)
    planner = OnlineStaticPlanner(
        origin=origin,
        voxel_size=vs,
        goal_xy=(2.8, 0.0),
        config=OnlineStaticPlannerConfig(
            replan_period_s=0.45,
            min_route_wall_clear_m=0.32,
        ),
        profile=ExpertCalibrationProfile(robot_radius_m=0.50),
    )
    st0 = planner.update(occ, (-2.8, 0.0), now_s=0.1)
    assert st0 is not None and st0.candidate.mode == "right"
    # Robot at y=-0.74 is only 0.36 m from wall_s inner face (y=-1.10); snapping
    # preserves a valid detour instead of dropping state=None.
    st1 = planner.update(occ, (-2.04, -0.74), now_s=0.6)
    assert st1 is not None and st1.candidate.mode == "right"


def test_online_field_blackout_deduplicates_and_supports_xyz_weights():
    shape = (16, 16, 12)
    vs = 0.04
    origin = (0.0, 0.0, 0.0)
    mapper = OccupancyMapper(
        1, shape, voxel_size=vs, origin=origin, device="cpu", backend="torch"
    )
    fmap = OnlineFieldMap(
        mapper,
        update_period=0.05,
        max_age=0.5,
        source_interpolation="xyz_weights_v1",
    )
    occ = torch.zeros((1, *shape), dtype=torch.bool)
    known = torch.ones((1, *shape), dtype=torch.bool)
    snap = OccupancySnapshot(
        log_odds=torch.zeros((1, *shape)),
        occupied=occ,
        known_mask=known,
        observed=known,
        origin=torch.tensor([origin], dtype=torch.float32),
        voxel_size=vs,
    )
    g1 = torch.tensor([[0.48, 0.48, 0.24]], dtype=torch.float32)
    fmap.publish_snapshot(snap, g1, timestamp=0.1)
    pos = torch.tensor([[[0.13, 0.21, 0.11]]], dtype=torch.float32)
    q = fmap.sample(pos, timestamp=0.12)
    assert fmap._fields[0] is not None
    ref = sample_source_field(fmap._fields[0], pos, correct_weights=True)
    torch.testing.assert_close(q.sample.guidance, ref.guidance)

    # Simulate single-buffer goal change (clears field) and query twice at ts=0.2.
    g2 = torch.tensor([[0.12, 0.48, 0.24]], dtype=torch.float32)
    fmap._goals.copy_(g1)
    fmap.goal_switch_count[0] = 1
    fmap._fields[0] = None
    fmap.sample(pos, timestamp=0.20)
    fmap.sample(pos, timestamp=0.20)
    assert int(fmap.goal_switch_blackout_steps[0]) == 1
    fmap.sample(pos, timestamp=0.22)
    assert int(fmap.goal_switch_blackout_steps[0]) == 2
    assert (fmap._goals != g2).any()


def test_cat_task_state_accepts_risk_guidance_on_online_bank():
    from embodied_learning.data.field_scenes import SceneManifest
    from embodied_learning.tasks.cat_traversal import CatTaskState

    sc = FieldScene(
        id="online_rg",
        origin=(-1.0, -1.0, 0.0),
        shape=(51, 51, 26),
        voxel_size=0.04,
        boxes=(),
        starts=((-0.4, 0.0, 0.8),),
        goals=((0.4, 0.0, 0.8),),
    )
    manifest = SceneManifest(scenes=(sc,))
    bank = CatOnlineFields(
        manifest,
        num_envs=1,
        device="cpu",
        execution="sync",
        field_backend="source",
        mapping_backend="torch",
        source_interpolation="xyz_weights_v1",
    )
    risk = dict(
        version="sdf_predictive_blend_v1",
        near_m=0.05,
        far_m=0.35,
        margin_m=0.05,
        horizon_s=0.2,
        free_gain=0.25,
    )
    state = CatTaskState(
        manifest,
        bank,
        (0,),
        1,
        "cpu",
        {"noise_level": 0.0},
        risk_guidance=risk,
    )
    assert state.risk_guidance is not None


def test_online_planner_at_goal_skips_zero_length_replan():
    origin = (-3.4, -3.4, -0.2)
    shape = (171, 171, 51)
    vs = 0.04
    occ = torch.zeros(shape, dtype=torch.bool).numpy()
    planner = OnlineStaticPlanner(
        origin=origin,
        voxel_size=vs,
        goal_xy=(2.8, 0.0),
        config=OnlineStaticPlannerConfig(replan_period_s=0.45),
    )
    st0 = planner.update(occ, (-2.8, 0.0), now_s=0.1)
    assert st0 is not None
    st_goal = planner.update(occ, (2.8, 0.0), now_s=2.0)
    assert st_goal is not None and st_goal.at_final_goal
