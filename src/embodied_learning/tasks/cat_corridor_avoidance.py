"""Foreground obstacle detection and tracking for mapped, flat corridors."""

from collections import deque
from itertools import combinations
from math import cos, hypot, isfinite, sin
from statistics import median

import numpy as np
from numpy.typing import NDArray

from embodied_learning.tasks.cat_high_level_planner import (
    XY,
    Bounds,
    OccupancyPrediction,
)


def detect_corridor_obstacle(
    hits: NDArray[np.floating], half_width_m: float, *, min_hits: int = 5
) -> XY | None:
    """Return the front face and lateral center of the closest foreground cluster.

    Inputs are world-aligned corridor XYZ hits from a forward scanner. The static
    corridor walls and ground are excluded by their mapped locations. The first
    implementation targets a single upright, robot-sized foreground obstacle.
    """
    if hits.ndim != 2 or hits.shape[1] != 3 or half_width_m <= 0 or min_hits <= 0:
        raise ValueError(
            "Expected XYZ hits and a positive corridor width/hit count."
        )
    mask = (
        (hits[:, 2] > 0.65)
        & (hits[:, 2] < 1.25)
        & (np.abs(hits[:, 1]) < half_width_m - 0.07)
        & np.isfinite(hits).all(axis=1)
    )
    visible = hits[mask]
    if len(visible) < min_hits:
        return None
    ordered = visible[np.argsort(visible[:, 0])]
    # Independent isolated returns must not hide a coherent farther cluster.
    for index in range(len(ordered) - min_hits + 1):
        x, y, _ = ordered[index]
        close = ordered[
            (np.abs(ordered[:, 0] - x) < 0.20) & (np.abs(ordered[:, 1] - y) < 0.65)
        ]
        if len(close) >= min_hits:
            return float(np.quantile(close[:, 0], 0.1)), float(
                (close[:, 1].min() + close[:, 1].max()) / 2
            )
    return None


class CorridorTracker:
    """Estimate translation with a short history of single-cluster observations."""

    def __init__(
        self,
        *,
        half_width_m: float = 0.32,
        max_age_s: float = 0.3,
        lateral_only: bool = False,
        estimate_velocity: bool = True,
    ):
        if not all(isfinite(v) and v > 0 for v in (half_width_m, max_age_s)):
            raise ValueError("Tracking parameters must be positive and finite.")
        self.half_width_m = half_width_m
        self.max_age_s = max_age_s
        self.lateral_only = lateral_only
        self.estimate_velocity = estimate_velocity
        self.samples: deque[tuple[float, XY]] = deque(maxlen=9)
        self.prediction: OccupancyPrediction | None = None

    @property
    def has_velocity(self) -> bool:
        return len(self.samples) >= 3

    def observe(self, hit: XY | None, now_s: float) -> OccupancyPrediction | None:
        """Update the track, retaining short gaps without refreshing their age."""
        if not isfinite(now_s) or (self.samples and now_s < self.samples[-1][0]):
            raise ValueError("Observations must have monotonically increasing time.")
        if self.prediction is not None and not self.prediction.is_fresh(
            now_s, self.max_age_s
        ):
            self.samples.clear()
            self.prediction = None
        if hit is None or (self.samples and now_s == self.samples[-1][0]):
            return self.prediction
        self.samples.append((now_s, hit))
        velocity: XY = (0.0, 0.0)
        if self.estimate_velocity and self.has_velocity:
            # The ray-visible face can change as the observer passes an object.
            # Median slopes keep a few such changes from driving the forecast.
            spans = [
                (b - a, p, q) for (a, p), (b, q) in combinations(self.samples, 2)
            ]
            baseline = max(dt for dt, _, _ in spans) / 2
            vx, vy = (
                median((q[i] - p[i]) / dt for dt, p, q in spans if dt >= baseline)
                for i in range(2)
            )
            velocity = (
                0.0 if abs(vx) < 0.18 else vx,
                0.0 if abs(vy) < 0.18 else vy,
            )
        x, y = hit
        if self.lateral_only:
            # At a lateral crossing the longitudinal station is fixed. The
            # near side of the obstacle can disappear from the scan as we pass.
            x = min(point[0] for _, point in self.samples)
            velocity = (0.0, velocity[1])
        half = self.half_width_m
        self.prediction = OccupancyPrediction(
            Bounds((x - 0.04, y - half), (x + 0.48, y + half)),
            velocity,
            now_s,
            now_s + 7.0,
            error_m=0.10,
        )
        return self.prediction


def compute_unitree_waypoint_command(
    xy: XY,
    target: XY,
    heading: float,
    gain: float,
    limits: tuple[tuple[float, float], tuple[float, float], tuple[float, float]],
) -> tuple[float, float, float]:
    """Map a planar waypoint to direction-preserving Unitree body commands."""
    if gain <= 0.0:
        return (0.0, 0.0, 0.0)
    delta_x, delta_y = target[0] - xy[0], target[1] - xy[1]
    distance = max(0.36, hypot(delta_x, delta_y))
    heading_scale = max(0.25, 1.0 - max(0.0, abs(heading) - 0.15) / 0.35)
    speed_gain = 0.52 * gain * heading_scale / distance
    c, s = cos(heading), sin(heading)
    vx = speed_gain * (c * delta_x + s * delta_y)
    vy = speed_gain * (c * delta_y - s * delta_x)
    (vx_min, vx_max), (vy_min, vy_max), (wz_min, wz_max) = limits
    scale = 1.0
    if vx > vx_max and vx > 0.0:
        scale = min(scale, vx_max / vx)
    elif vx < vx_min and vx < 0.0:
        scale = min(scale, vx_min / vx)
    if vy > vy_max and vy > 0.0:
        scale = min(scale, vy_max / vy)
    elif vy < vy_min and vy < 0.0:
        scale = min(scale, vy_min / vy)
    vx *= scale
    vy *= scale
    wz = max(wz_min, min(wz_max, -1.6 * heading))
    return (vx, vy, wz)
