"""Tests for automatic P3 candidate generation from 3D occupancy voxel grids."""

from math import inf

from embodied_learning.data.field_scenes import FieldScene, SceneBox, voxelize_scene
from embodied_learning.tasks.cat_static_route_generator import (
    plan_from_occupancy_grid,
    select_geometric_shortest,
)


def _box(
    x: float,
    y: float,
    bottom: float,
    l_m: float,
    w_m: float,
    h_m: float,
) -> SceneBox:
    return SceneBox(
        center=(x, y, bottom + h_m / 2),
        half_size=(l_m / 2, w_m / 2, h_m / 2),
    )


def _make_scene(scene_id: str, boxes: list[SceneBox]) -> FieldScene:
    return FieldScene(
        id=scene_id,
        origin=(-3.4, -3.4, -0.2),
        shape=(171, 171, 51),
        voxel_size=0.04,
        boxes=tuple(boxes),
        starts=((-2.8, 0.0, 0.8),),
        goals=((2.8, 0.0, 0.8),),
    )


def test_mixed_layout_rejects_118_roof_and_selects_short_detour():
    # Center 4-bar 12 cm (2.20 m) + left 1.18 m roof + open right short detour.
    boxes = [
        _box(0.0, -1.16, 0.0, 2.6, 0.12, 1.6),
        _box(0.0, 1.16, 0.0, 2.6, 0.12, 1.6),
        _box(-0.95, 0.0, 0.0, 0.18, 2.20, 0.102),
        _box(-0.25, 0.0, 0.0, 0.18, 2.20, 0.084),
        _box(0.38, 0.0, 0.0, 0.20, 2.20, 0.120),
        _box(1.00, 0.0, 0.0, 0.18, 2.20, 0.102),
        _box(0.0, 2.26, 1.18, 2.6, 2.16, 0.14),
        _box(0.0, 3.36, 0.0, 2.6, 0.12, 1.6),
    ]
    scene = _make_scene("v1_mixed", boxes)
    occ = voxelize_scene(scene)
    result = plan_from_occupancy_grid(
        occ,
        origin=scene.origin,
        voxel_size=scene.voxel_size,
        start_xy=scene.starts[0][:2],
        goal_xy=scene.goals[0][:2],
    )
    assert result.planning_ms < 50.0
    assert result.selected is not None
    assert result.selected.mode == "right"
    duck = next(c for c in result.candidates if c.mode == "duck")
    assert not duck.admissible
    assert duck.rejection_reason == "roof_below_12dof_limit"
    geo = select_geometric_shortest(result)
    assert geo is not None and geo.mode == "cross"


def test_long_detour_prefers_single_10cm_hurdle():
    # Center 1-bar 10 cm (2.20 m wide) + wide blocks pushing detours outside.
    boxes = [
        _box(0.0, -1.70, 0.0, 3.4, 1.20, 1.6),
        _box(0.0, 1.16, 0.0, 3.4, 0.12, 1.6),
        _box(0.0, 0.0, 0.0, 0.18, 2.20, 0.100),
        _box(0.0, 2.30, 0.0, 3.4, 2.20, 1.6),
    ]
    scene = _make_scene("v2_long_detour_vs_hurdle", boxes)
    occ = voxelize_scene(scene)
    result = plan_from_occupancy_grid(
        occ,
        origin=scene.origin,
        voxel_size=scene.voxel_size,
        start_xy=scene.starts[0][:2],
        goal_xy=scene.goals[0][:2],
    )
    assert result.planning_ms < 50.0
    assert result.selected is not None
    assert result.selected.mode == "cross"
    assert result.selected.bar_count == 1


def test_viable_135_roof_selected_over_blocked_center_and_long_detour():
    boxes = [
        _box(0.0, -1.16, 0.0, 2.8, 0.12, 1.6),
        _box(0.0, 1.16, 0.0, 2.8, 0.12, 1.6),
        _box(0.0, 0.0, 0.0, 0.40, 2.20, 1.6),
        _box(0.0, 2.26, 1.35, 1.30, 2.20, 0.14),
        _box(0.0, 3.36, 0.0, 2.8, 0.12, 1.6),
        _box(0.0, -1.75, 0.0, 2.8, 1.30, 1.6),
    ]
    scene = _make_scene("v3_roof_135", boxes)
    occ = voxelize_scene(scene)
    result = plan_from_occupancy_grid(
        occ,
        origin=scene.origin,
        voxel_size=scene.voxel_size,
        start_xy=scene.starts[0][:2],
        goal_xy=scene.goals[0][:2],
    )
    assert result.planning_ms < 50.0
    assert result.selected is not None
    assert result.selected.mode == "duck"
    assert 1.34 <= result.selected.min_roof_height_m < inf


def test_constrained_bar_exit_is_rejected_for_safe_detour():
    boxes = [
        _box(-0.80, -1.55, 0.0, 1.60, 0.90, 1.6),
        _box(-0.40, 1.16, 0.0, 2.40, 0.12, 1.6),
        _box(-0.10, 0.0, 0.0, 0.20, 2.20, 0.100),
        _box(0.82, 0.0, 0.0, 0.20, 2.20, 1.6),
        _box(0.0, 2.30, 0.0, 3.0, 2.20, 1.6),
    ]
    scene = _make_scene("v4_constrained_exit", boxes)
    occ = voxelize_scene(scene)
    result = plan_from_occupancy_grid(
        occ,
        origin=scene.origin,
        voxel_size=scene.voxel_size,
        start_xy=scene.starts[0][:2],
        goal_xy=scene.goals[0][:2],
    )
    assert result.planning_ms < 50.0
    assert result.selected is not None
    assert result.selected.mode == "right"
    cross = next(c for c in result.candidates if c.mode == "cross")
    assert not cross.admissible
    assert cross.rejection_reason == "insufficient_exit_space"
    geo = select_geometric_shortest(result)
    assert geo is not None and geo.mode == "cross"


def test_narrow_150_hurdle_corridor_is_rejected():
    boxes = [
        _box(0.0, -0.81, 0.0, 3.2, 0.12, 1.6),
        _box(0.0, 0.81, 0.0, 3.2, 0.12, 1.6),
        _box(0.0, 0.0, 0.0, 0.18, 1.50, 0.100),
        _box(0.0, 2.00, 0.0, 3.2, 2.20, 1.6),
        _box(0.0, -2.00, 0.0, 3.2, 2.20, 1.6),
    ]
    scene = _make_scene("narrow_150_hurdle", boxes)
    occ = voxelize_scene(scene)
    result = plan_from_occupancy_grid(
        occ,
        origin=scene.origin,
        voxel_size=scene.voxel_size,
        start_xy=scene.starts[0][:2],
        goal_xy=scene.goals[0][:2],
    )
    assert result.selected is None
    cross = next(c for c in result.candidates if c.mode == "cross")
    assert not cross.admissible
    assert cross.rejection_reason == "narrow_hurdle_corridor"
