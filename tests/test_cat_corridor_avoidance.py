import numpy as np
import pytest

from embodied_learning.tasks.cat_corridor_avoidance import (
    CorridorTracker,
    compute_unitree_waypoint_command,
    detect_corridor_obstacle,
)
from embodied_learning.tasks.cat_high_level_planner import (
    Bounds,
    BrakingOption,
    Motion,
    MotionCandidate,
    TimedSweep,
    choose_dynamic_motion,
)


def test_detection_requires_a_cluster_inside_the_walkable_corridor():
    floor = [[1.0, 0, 0.0]] * 8
    wall = [[1.0, 1.59, 1.0]] * 8
    isolated = [[0.2, 0.2, 1.0]]
    obstacle = [[1.2, y, 1.0] for y in (-0.2, -0.1, 0, 0.1, 0.2)]
    assert detect_corridor_obstacle(np.array(floor + wall + isolated), 1.6) is None
    detected = detect_corridor_obstacle(
        np.array(floor + wall + isolated + obstacle), 1.6
    )
    assert detected == pytest.approx((1.2, 0.0))


def test_track_estimates_velocity_and_keeps_unobserved_occupancy_until_expiration():
    tracker = CorridorTracker()
    first = tracker.observe((1.0, -0.2), 1.0)
    assert first.velocity_m_s == (0.0, 0.0)
    assert not tracker.has_velocity
    tracker.observe((1.0, -0.15), 1.1)
    track = tracker.observe((1.0, -0.1), 1.2)
    assert tracker.has_velocity
    assert track.velocity_m_s == pytest.approx((0.0, 0.5))
    assert tracker.observe(None, 1.3) == track
    assert tracker.observe(None, 1.51) is None
    assert not tracker.has_velocity


def test_partial_face_change_does_not_report_stationary_obstacle_as_moving():
    tracker = CorridorTracker()
    positions = [
        (-0.22, 1.38),
        (-0.22, 1.36),
        (-0.22, 1.37),
        (-0.22, 1.36),
        (-0.22, 1.31),
        (-0.21, 1.35),
        (-0.22, 1.32),
        (-0.21, 1.27),
        (-0.05, 1.26),
    ]
    for index, measured in enumerate(positions):
        result = tracker.observe(measured, 0.1 * index)
    assert result is not None
    assert abs(result.velocity_m_s[0]) < 0.15
    assert abs(result.velocity_m_s[1]) < 0.20


def test_lateral_crossing_retains_front_face_when_observed_from_side():
    tracker = CorridorTracker(lateral_only=True)
    tracker.observe((-0.22, 0.1), 0.0)
    tracker.observe((-0.12, 0.15), 0.1)
    track = tracker.observe((0.0, 0.2), 0.2)
    assert track is not None
    assert track.bounds.lower[0] == pytest.approx(-0.26)
    assert track.velocity_m_s == pytest.approx((0.0, 0.5))


def test_instant_occupancy_keeps_timing_but_zeros_velocity():
    predicted = CorridorTracker(lateral_only=True, estimate_velocity=True)
    instant = CorridorTracker(lateral_only=True, estimate_velocity=False)
    for t, pt in ((1.0, (-0.2, -0.2)), (1.1, (-0.2, -0.15)), (1.2, (-0.2, -0.1))):
        p_out = predicted.observe(pt, t)
        i_out = instant.observe(pt, t)
        assert predicted.has_velocity == instant.has_velocity
    assert p_out is not None and i_out is not None
    assert p_out.velocity_m_s == pytest.approx((0.0, 0.5))
    assert i_out.velocity_m_s == (0.0, 0.0)
    assert i_out.bounds == p_out.bounds
    assert instant.observe(None, 1.51) is None


def test_predicted_vs_instant_occupancy_changes_crossing_decision():
    predicted = CorridorTracker(lateral_only=True, estimate_velocity=True)
    instant = CorridorTracker(lateral_only=True, estimate_velocity=False)
    for t, y in ((0.0, -0.5), (0.1, -0.4), (0.2, -0.3)):
        p_pred = predicted.observe((0.0, y), t)
        i_pred = instant.observe((0.0, y), t)
    assert p_pred is not None and i_pred is not None
    straight = (
        TimedSweep(0.0, 1.0, Bounds((-1.8, -0.37), (-0.4, 0.37))),
        TimedSweep(1.0, 2.5, Bounds((-0.4, -0.37), (1.0, 0.37))),
    )
    slow_sweeps = (
        TimedSweep(0.0, 2.0, Bounds((-1.8, -0.37), (-0.4, 0.37))),
        TimedSweep(2.0, 4.0, Bounds((-0.4, -0.37), (1.0, 0.37))),
    )
    right_sweeps = (
        TimedSweep(0.0, 1.0, Bounds((-1.8, -1.8), (-0.4, -0.8))),
        TimedSweep(1.0, 2.5, Bounds((-0.4, -1.8), (1.0, -0.8))),
    )
    brake = BrakingOption(
        TimedSweep(0.0, 4.0, Bounds((-1.8, -0.37), (-1.1, 0.37))),
        gap_m=1.7,
        response_m=0.1,
        braking_m=0.8,
        margin_m=0.1,
    )
    candidates = (
        MotionCandidate(Motion.CONTINUE, straight, 0.0),
        MotionCandidate(Motion.SLOW, slow_sweeps, 1.0),
        MotionCandidate(Motion.RIGHT, right_sweeps, 2.0),
    )
    pred_choice = choose_dynamic_motion(candidates, (p_pred,), brake, now_s=0.2)
    inst_choice = choose_dynamic_motion(
        (candidates[0], candidates[2]), (i_pred,), brake, now_s=0.2
    )
    assert pred_choice.motion is Motion.SLOW
    assert inst_choice.motion is Motion.RIGHT


def test_deadband_rejects_stationary_lidar_jitter():
    tracker = CorridorTracker(lateral_only=True, estimate_velocity=True)
    for t, y in ((0.0, 0.00), (0.1, 0.015), (0.2, 0.030)):
        track = tracker.observe((-0.22, y), t)
    assert track is not None
    assert track.velocity_m_s == (0.0, 0.0)


def test_waypoint_command_preserves_direction_and_throttles_heading_error():
    limits = ((-0.5, 1.0), (-0.3, 0.3), (-0.2, 0.2))
    assert compute_unitree_waypoint_command(
        (0.0, 0.0), (1.0, 1.0), 0.0, 0.0, limits
    ) == (0.0, 0.0, 0.0)
    vx, vy, wz = compute_unitree_waypoint_command(
        (-1.0, -1.1), (1.15, -1.12), -0.8, 1.0, limits
    )
    assert np.hypot(vx, vy) == pytest.approx(0.52 * 0.25)
    assert vx < 0.15
    assert wz == pytest.approx(0.2)
    vx0, vy0, wz0 = compute_unitree_waypoint_command(
        (0.0, 0.0), (1.0, 1.0), 0.0, 1.0, limits
    )
    assert vy0 == pytest.approx(0.3)
    assert vx0 == pytest.approx(0.3)
    assert wz0 == pytest.approx(0.0)
    vx1, vy1, _ = compute_unitree_waypoint_command(
        (0.0, 0.0), (0.2, 1.0), 0.0, 1.0, limits
    )
    assert vy1 == pytest.approx(0.3)
    assert vx1 / vy1 == pytest.approx(0.2)
