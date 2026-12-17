"""Calibrated route selection and short-horizon planning for frozen CAT."""

from collections import defaultdict
from dataclasses import dataclass
from enum import Enum
from heapq import heappop, heappush
from itertools import count, pairwise
from math import dist, inf, isclose, isfinite
from typing import Literal

XY = tuple[float, float]
PassageMode = Literal["walk", "cross", "left", "right", "duck"]


@dataclass(frozen=True)
class PassageCalibration:
    """Outcome counts and mean elapsed time for successful executions."""

    trials: int
    successes: int
    mean_success_s: float | None

    def __post_init__(self) -> None:
        seconds = self.mean_success_s
        if (
            self.trials <= 0
            or not 0 <= self.successes <= self.trials
            or (self.successes > 0) != (seconds is not None)
            or (seconds is not None and (not isfinite(seconds) or seconds <= 0))
        ):
            raise ValueError("Invalid passage calibration.")

    @property
    def success_rate(self) -> float:
        return self.successes / self.trials


@dataclass(frozen=True)
class Passage:
    """A graph edge with checked entry, sweep, exit, and CAT field goal IDs."""

    name: str
    start: str
    end: str
    mode: PassageMode
    goal_ids: tuple[int, ...]
    observed_clear: bool
    calibration: PassageCalibration | None

    def __post_init__(self) -> None:
        if not self.goal_ids or any(goal < 0 for goal in self.goal_ids):
            raise ValueError("A passage needs valid CAT field goal IDs.")


@dataclass(frozen=True)
class StaticPlan:
    route: tuple[Passage, ...] | None
    total_cost_s: float | None
    rejected: dict[str, str]


def plan_static_route(
    passages: tuple[Passage, ...],
    start: str,
    goal: str,
    *,
    min_success_rate: float,
    min_trials: int = 32,
    failure_penalty_s: float = 5.0,
) -> StaticPlan:
    """Find a minimum-cost path through observed, empirically admitted passages.

    The producer of the graph must check that every outgoing edge at a node
    accepts the incoming edge's measured exit conditions.
    """
    if (
        not 0 <= min_success_rate <= 1
        or min_trials <= 0
        or not isfinite(failure_penalty_s)
        or failure_penalty_s < 0
        or len({edge.name for edge in passages}) != len(passages)
    ):
        raise ValueError("Invalid planner thresholds or duplicate passage names.")
    graph = defaultdict(list)
    rejected = {}
    for edge in passages:
        fit = edge.calibration
        if not edge.observed_clear:
            rejected[edge.name] = "unverified_clearance"
        elif fit is None or fit.trials < min_trials:
            rejected[edge.name] = "insufficient_trials"
        elif fit.mean_success_s is None or fit.success_rate < min_success_rate:
            rejected[edge.name] = "insufficient_success_rate"
        else:
            cost = fit.mean_success_s + failure_penalty_s * (1 - fit.success_rate)
            graph[edge.start].append((edge, cost))

    order = count()
    queue = [(0.0, next(order), start)]
    best = {start: 0.0}
    incoming = {}
    while queue:
        cost, _, node = heappop(queue)
        if cost != best[node]:
            continue
        if node == goal:
            route = []
            while node != start:
                edge = incoming[node]
                route.append(edge)
                node = edge.start
            return StaticPlan(tuple(reversed(route)), cost, rejected)
        for edge, weight in graph[node]:
            new_cost = cost + weight
            if new_cost < best.get(edge.end, inf):
                best[edge.end] = new_cost
                incoming[edge.end] = edge
                heappush(queue, (new_cost, next(order), edge.end))
    return StaticPlan(None, None, rejected)


class StaticRoute:
    """Advance the selected CAT field goal before its arrival deadband."""

    def __init__(
        self,
        goal_ids: tuple[int, ...],
        goals: tuple[XY, ...],
        *,
        switch_radius_m: float = 0.36,
    ) -> None:
        if (
            not goal_ids
            or any(not 0 <= goal < len(goals) for goal in goal_ids)
            or any(len(xy) != 2 or not all(map(isfinite, xy)) for xy in goals)
            or not isfinite(switch_radius_m)
            or switch_radius_m <= 0
        ):
            raise ValueError("Invalid route goals or switch radius.")
        self._goal_ids = goal_ids
        self._goals = goals
        self._switch_radius_m = switch_radius_m
        self._index = 0

    @property
    def goal(self) -> int:
        return self._goal_ids[self._index]

    def reset(self) -> None:
        self._index = 0

    def advance(
        self, xy: XY, *, is_fresh: bool = True, in_corridor: bool = True
    ) -> int:
        """Switch a single waypoint on a fresh step inside the selected corridor."""
        if (
            self._index + 1 < len(self._goal_ids)
            and is_fresh
            and in_corridor
            and dist(xy, self._goals[self.goal]) < self._switch_radius_m
        ):
            self._index += 1
        return self.goal


@dataclass(frozen=True)
class Bounds:
    """Axis-aligned XY footprint for an upright corridor maneuver."""

    lower: XY
    upper: XY

    def __post_init__(self) -> None:
        if (
            len(self.lower) != 2
            or len(self.upper) != 2
            or not all(isfinite(value) for value in (*self.lower, *self.upper))
            or any(lo > hi for lo, hi in zip(self.lower, self.upper, strict=True))
        ):
            raise ValueError("Invalid planar bounds.")

    def intersects(self, other: "Bounds") -> bool:
        return all(
            self.lower[i] <= other.upper[i] and other.lower[i] <= self.upper[i]
            for i in range(2)
        )


@dataclass(frozen=True)
class TimedSweep:
    """Robot footprint envelope over a time interval relative to planning time."""

    start_s: float
    end_s: float
    bounds: Bounds

    def __post_init__(self) -> None:
        if not (isfinite(self.end_s) and 0 <= self.start_s < self.end_s):
            raise ValueError("Invalid sweep interval.")


@dataclass(frozen=True)
class OccupancyPrediction:
    """Bounded linear forecast, expressed in the same frame and clock as sweeps."""

    bounds: Bounds
    velocity_m_s: XY
    observed_at_s: float
    valid_until_s: float
    error_m: float

    def __post_init__(self) -> None:
        if (
            len(self.velocity_m_s) != 2
            or not all(
                isfinite(value)
                for value in (
                    *self.velocity_m_s,
                    self.observed_at_s,
                    self.valid_until_s,
                    self.error_m,
                )
            )
            or self.valid_until_s < self.observed_at_s
            or self.error_m < 0
        ):
            raise ValueError("Invalid occupancy prediction.")

    def during(self, start_s: float, end_s: float) -> Bounds | None:
        """Return conservative swept occupancy, with a calibrated error bound."""
        if not self.observed_at_s <= start_s <= end_s <= self.valid_until_s:
            return None
        a, b = start_s - self.observed_at_s, end_s - self.observed_at_s
        vx, vy = self.velocity_m_s
        return Bounds(
            (
                self.bounds.lower[0] + min(vx * a, vx * b) - self.error_m,
                self.bounds.lower[1] + min(vy * a, vy * b) - self.error_m,
            ),
            (
                self.bounds.upper[0] + max(vx * a, vx * b) + self.error_m,
                self.bounds.upper[1] + max(vy * a, vy * b) + self.error_m,
            ),
        )

    def is_fresh(self, now_s: float, max_age_s: float) -> bool:
        """Judge age consistently at a sampled-clock deadline."""
        age = now_s - self.observed_at_s
        return age >= 0 and (
            age <= max_age_s or isclose(age, max_age_s, rel_tol=0.0, abs_tol=1e-9)
        )


class Motion(str, Enum):
    CONTINUE = "continue"
    SLOW = "slow"
    LEFT = "left"
    RIGHT = "right"
    STOP = "stop"
    UNAVAILABLE = "unavailable"


@dataclass(frozen=True)
class MotionCandidate:
    """An executable ordinary-walking maneuver and its bounded swept geometry."""

    motion: Motion
    sweeps: tuple[TimedSweep, ...]
    cost_s: float
    observed: bool = True

    def __post_init__(self) -> None:
        if (
            self.motion
            not in (Motion.CONTINUE, Motion.SLOW, Motion.LEFT, Motion.RIGHT)
            or not self.sweeps
            or self.sweeps[0].start_s != 0
            or any(
                not isclose(a.end_s, b.start_s, rel_tol=0.0, abs_tol=1e-9)
                for a, b in pairwise(self.sweeps)
            )
            or not isfinite(self.cost_s)
            or self.cost_s < 0
        ):
            raise ValueError("Invalid motion candidate.")


@dataclass(frozen=True)
class BrakingOption:
    """Measured stopping envelope for the current state and available distance."""

    sweep: TimedSweep
    gap_m: float
    response_m: float
    braking_m: float
    margin_m: float

    def __post_init__(self) -> None:
        distances = (self.gap_m, self.response_m, self.braking_m, self.margin_m)
        if self.sweep.start_s != 0 or any(
            not isfinite(d) or d < 0 for d in distances
        ):
            raise ValueError("Invalid stopping envelope.")

    @property
    def has_stopping_distance(self) -> bool:
        return self.gap_m >= self.response_m + self.braking_m + self.margin_m


@dataclass(frozen=True)
class DynamicDecision:
    motion: Motion
    rejected: dict[Motion, str]


def _sweep_conflict(
    sweeps: tuple[TimedSweep, ...],
    predictions: tuple[OccupancyPrediction, ...],
    now_s: float,
    max_observation_age_s: float,
) -> str | None:
    for sweep in sweeps:
        for prediction in predictions:
            if not prediction.is_fresh(now_s, max_observation_age_s):
                return "prediction_unavailable"
            occupied = prediction.during(now_s + sweep.start_s, now_s + sweep.end_s)
            if occupied is None:
                return "prediction_unavailable"
            if sweep.bounds.intersects(occupied):
                return "predicted_conflict"
    return None


def choose_dynamic_motion(
    candidates: tuple[MotionCandidate, ...],
    predictions: tuple[OccupancyPrediction, ...],
    braking: BrakingOption | None,
    *,
    now_s: float,
    max_observation_age_s: float = 0.3,
) -> DynamicDecision:
    """Select a verified walk, slow, detour, or stop over swept time intervals.

    Each candidate must cover the portion of the upcoming maneuver being
    authorized, including its approach. A verified slow approach also needs a
    feasible stopping fallback. Unavailable implies no checked motion remains.
    """
    if (
        not isfinite(now_s)
        or not isfinite(max_observation_age_s)
        or max_observation_age_s < 0
        or len({item.motion for item in candidates}) != len(candidates)
    ):
        raise ValueError("Invalid decision time or duplicate motions.")
    rejected = {}
    if braking is None or not braking.has_stopping_distance:
        stop_failure = "insufficient_braking_distance"
    else:
        stop_failure = _sweep_conflict(
            (braking.sweep,), predictions, now_s, max_observation_age_s
        )
    feasible = []
    for item in candidates:
        if not item.observed:
            failure = "unverified_clearance"
        elif item.motion is Motion.SLOW and stop_failure is not None:
            failure = "no_stopping_fallback"
        else:
            failure = _sweep_conflict(
                item.sweeps, predictions, now_s, max_observation_age_s
            )
        if failure is None:
            feasible.append(item)
        else:
            rejected[item.motion] = failure
    if stop_failure is not None:
        rejected[Motion.STOP] = stop_failure
    if feasible:
        return DynamicDecision(
            min(feasible, key=lambda item: item.cost_s).motion, rejected
        )
    return DynamicDecision(
        Motion.STOP if stop_failure is None else Motion.UNAVAILABLE, rejected
    )
