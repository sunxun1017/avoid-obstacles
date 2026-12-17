import pytest

from embodied_learning.tasks.cat_high_level_planner import (
    Bounds,
    BrakingOption,
    Motion,
    MotionCandidate,
    OccupancyPrediction,
    Passage,
    PassageCalibration,
    StaticRoute,
    TimedSweep,
    choose_dynamic_motion,
    plan_static_route,
)


def passage(name, start, end, seconds, successes=32, *, observed=True):
    calibration = PassageCalibration(32, successes, seconds)
    return Passage(name, start, end, "walk", (1,), observed, calibration)


def test_static_search_compares_whole_routes_and_excludes_unknown_space():
    candidate_edges = (
        passage("short_but_unknown", "start", "goal", 1, observed=False),
        passage("fast_start", "start", "left", 1),
        passage("slow_end", "left", "goal", 6),
        passage("right_start", "start", "right", 2),
        passage("right_end", "right", "goal", 3),
    )
    plan = plan_static_route(candidate_edges, "start", "goal", min_success_rate=0.75)
    assert plan.route is not None
    assert tuple(edge.name for edge in plan.route) == ("right_start", "right_end")
    assert plan.total_cost_s == 5
    assert plan.rejected == {"short_but_unknown": "unverified_clearance"}


def test_static_cost_accounts_for_failure_risk_and_requires_evidence():
    candidate_edges = (
        passage("short_risky", "start", "goal", 3, successes=24),
        passage("long_reliable", "start", "goal", 4),
        Passage("unmeasured", "start", "goal", "cross", (0,), True, None),
        passage("failed", "start", "goal", None, successes=0),
    )
    plan = plan_static_route(candidate_edges, "start", "goal", min_success_rate=0.75)
    assert plan.route == (candidate_edges[1],)
    assert plan.rejected == {
        "unmeasured": "insufficient_trials",
        "failed": "insufficient_success_rate",
    }
    assert (
        plan_static_route(
            candidate_edges[:1], "start", "goal", min_success_rate=0.8
        ).route
        is None
    )


def test_static_waypoints_switch_early_and_only_inside_the_selected_lane():
    route = StaticRoute((1, 2, 0), ((0.0, 0.0), (1.0, -1.5), (3.0, -1.5)))
    assert route.advance((1.0, -0.9)) == 1
    assert route.advance((1.0, -1.2), is_fresh=False) == 1
    assert route.advance((1.0, -1.2), in_corridor=False) == 1
    assert route.advance((1.0, -1.2), in_corridor=True) == 2
    assert route.advance((3.0, -1.4)) == 0
    assert route.advance((0.0, 0.0)) == 0
    route.reset()
    assert route.goal == 1


def motion(mode, seconds, bounds, cost=1.0):
    return MotionCandidate(mode, (TimedSweep(*seconds, bounds),), cost)


def forecast(velocity=(0.0, 0.0), *, valid_until=6.0):
    return OccupancyPrediction(
        Bounds((1.0, -0.3), (1.5, 0.3)),
        velocity,
        observed_at_s=0.0,
        valid_until_s=valid_until,
        error_m=0.05,
    )


def brake(*, gap=1.0):
    sweep = TimedSweep(0, 1.5, Bounds((0.0, -0.3), (0.8, 0.3)))
    return BrakingOption(sweep, gap, response_m=0.2, braking_m=0.3, margin_m=0.1)


def test_moving_obstacle_can_call_for_a_slow_approach():
    path = Bounds((0.9, -0.3), (1.6, 0.3))
    approach = TimedSweep(0, 1.5, Bounds((0.0, -0.3), (0.8, 0.3)))
    motions = (
        motion(Motion.CONTINUE, (0.0, 1.0), path),
        MotionCandidate(Motion.SLOW, (approach, TimedSweep(1.5, 2.5, path)), 1.0),
    )
    obstacle = forecast((0, 0.75))
    assert choose_dynamic_motion(motions, (obstacle,), brake(), now_s=0).motion == (
        Motion.SLOW
    )
    assert choose_dynamic_motion(motions, (obstacle,), None, now_s=0).motion == (
        Motion.UNAVAILABLE
    )


def test_dynamic_chooses_clear_side_or_verified_stop():
    obstacle = forecast()
    direct = motion(Motion.CONTINUE, (0, 1), Bounds((0.9, -0.3), (1.6, 0.3)))
    left = motion(Motion.LEFT, (0, 1), Bounds((0.9, 0.1), (1.6, 0.8)))
    right = motion(Motion.RIGHT, (0, 1), Bounds((0.9, -1.2), (1.6, -0.5)))
    assert (
        choose_dynamic_motion(
            (direct, left, right), (obstacle,), brake(), now_s=0
        ).motion
        == Motion.RIGHT
    )
    assert (
        choose_dynamic_motion((direct, left), (obstacle,), brake(), now_s=0).motion
        == Motion.STOP
    )
    assert (
        choose_dynamic_motion(
            (direct, left), (obstacle,), brake(gap=0.2), now_s=0
        ).motion
        == Motion.UNAVAILABLE
    )

    clear_left = motion(Motion.LEFT, (0, 1), Bounds((0.9, 0.5), (1.6, 1.2)))
    blocked_right = motion(Motion.RIGHT, (0, 1), Bounds((0.9, -0.8), (1.6, -0.1)))
    assert (
        choose_dynamic_motion(
            (direct, blocked_right, clear_left), (obstacle,), brake(), now_s=0
        ).motion
        == Motion.LEFT
    )


def test_uncovered_prediction_and_unverified_sweep_cannot_be_used():
    route = motion(Motion.RIGHT, (0, 1.0), Bounds((0.2, -1.2), (1.6, -0.5)))
    not_observed = MotionCandidate(Motion.LEFT, route.sweeps, 0.2, observed=False)
    decision = choose_dynamic_motion(
        (route, not_observed), (forecast(valid_until=0.25),), None, now_s=0
    )
    assert decision.motion == Motion.UNAVAILABLE
    assert decision.rejected[Motion.RIGHT] == "prediction_unavailable"
    assert decision.rejected[Motion.LEFT] == "unverified_clearance"


def test_dynamic_sweep_detects_a_between_endpoints_crossing():
    prediction = OccupancyPrediction(
        Bounds((1.0, -2.0), (1.2, -1.8)), (0, 4), 0.0, 2.0, 0.0
    )
    route = motion(Motion.CONTINUE, (0, 1), Bounds((1.0, -0.1), (1.2, 0.1)))
    decision = choose_dynamic_motion((route,), (prediction,), None, now_s=0)
    assert decision.rejected[Motion.CONTINUE] == "predicted_conflict"


def test_old_observation_does_not_clear_a_maneuver():
    route = motion(Motion.RIGHT, (0, 1), Bounds((0.0, -1.2), (1.6, -0.5)))
    result = choose_dynamic_motion((route,), (forecast(),), brake(), now_s=0.5)
    assert result.motion == Motion.UNAVAILABLE
    assert result.rejected[Motion.RIGHT] == "prediction_unavailable"


def test_planning_and_sensor_time_agree_at_the_observation_age_limit():
    route = motion(Motion.RIGHT, (0, 1), Bounds((0.0, -1.2), (1.6, -0.5)))
    track = OccupancyPrediction(
        Bounds((1.0, -0.3), (1.5, 0.3)), (0.0, 0.0), 7.68, 9.0, 0.05
    )
    assert (
        choose_dynamic_motion((route,), (track,), None, now_s=7.98).motion
        == Motion.RIGHT
    )


def test_approach_sweep_cannot_be_omitted():
    with pytest.raises(ValueError, match="motion candidate"):
        motion(Motion.RIGHT, (0.5, 1), Bounds((0.0, -1.2), (1.6, -0.5)))


def test_rejects_nonfinite_geometry_and_invalid_calibration():
    with pytest.raises(ValueError, match="bounds"):
        Bounds((float("nan"), 0), (1, 1))
    with pytest.raises(ValueError, match="calibration"):
        PassageCalibration(32, 0, 1)
