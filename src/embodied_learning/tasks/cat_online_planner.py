"""Online incremental replanning from live 3D occupancy voxel snapshots."""

from __future__ import annotations

from dataclasses import dataclass
from math import ceil, hypot, inf

import numpy as np
from numpy.typing import NDArray
from scipy.ndimage import binary_closing, distance_transform_edt

from embodied_learning.tasks.cat_high_level_planner import XY
from embodied_learning.tasks.cat_static_route_generator import (
    ExpertCalibrationProfile,
    GeneratedRouteCandidate,
    _sample_polyline,
    _to_fine_idx,
    plan_from_occupancy_grid,
)

_CLOSING_3X3 = np.ones((3, 3), dtype=bool)
_CLOSING_3X3X1 = np.ones((3, 3, 1), dtype=bool)


@dataclass(frozen=True)
class OnlineStaticPlannerConfig:
    """Cadence, switching hysteresis, and safety checks for online replanning."""

    replan_period_s: float = 0.45
    hysteresis_s: float = 1.50
    switch_radius_m: float = 0.35
    min_route_wall_clear_m: float = 0.40
    min_success_rate: float = 0.75
    failure_penalty_s: float = 5.0


@dataclass
class OnlineRouteState:
    """Currently active online route and measured obstacle extent."""

    candidate: GeneratedRouteCandidate
    waypoints: tuple[XY, ...]
    waypoint_index: int
    obs_span: tuple[float, float, float] | None
    cost_s: float

    @property
    def current_waypoint(self) -> XY:
        return self.waypoints[self.waypoint_index]

    @property
    def at_final_goal(self) -> bool:
        return self.waypoint_index >= len(self.waypoints) - 1


def _classify_bands(
    raw_occupied: NDArray[np.bool_],
    origin: tuple[float, float, float],
    voxel_size: float,
    *,
    close_xy: bool = False,
) -> tuple[
    NDArray[np.bool_],
    NDArray[np.bool_],
    NDArray[np.bool_],
    NDArray[np.float64],
    NDArray[np.float64],
]:
    nz = raw_occupied.shape[2]
    zs = origin[2] + np.arange(nz, dtype=np.float64) * voxel_size
    bar_band = (zs >= 0.02 - 1e-9) & (zs <= 0.14 + 1e-9)
    wall_band = (zs > 0.14 + 1e-9) & (zs < 1.05 - 1e-9)
    overhead_band = (zs >= 1.05 - 1e-9) & (zs <= 1.65 + 1e-9)
    wall_raw = raw_occupied[:, :, wall_band].any(-1)
    bar_raw = raw_occupied[:, :, bar_band].any(-1)
    roof_raw = raw_occupied[:, :, overhead_band].any(-1)
    if close_xy:
        wall_raw = binary_closing(wall_raw, structure=_CLOSING_3X3)
        bar_raw = binary_closing(bar_raw, structure=_CLOSING_3X3)
        roof_raw = binary_closing(roof_raw, structure=_CLOSING_3X3)
    wall_occ = wall_raw
    bar_occ = bar_raw & ~wall_occ
    roof_occ = roof_raw & ~wall_occ & ~bar_occ
    over_z = np.where(
        raw_occupied[:, :, overhead_band], zs[overhead_band][None, None, :], inf
    )
    roof_bottom_m = over_z.min(-1)
    wall_dist_m = distance_transform_edt(~wall_occ) * voxel_size
    return wall_occ, bar_occ, roof_occ, wall_dist_m, roof_bottom_m


def _safe_start_xy(
    wall_dist_m: NDArray[np.float64],
    origin: tuple[float, float, float],
    voxel_size: float,
    robot_xy: XY,
    min_clear_m: float,
    search_radius_m: float = 0.48,
) -> XY:
    """Snap near-wall start positions into the nearest wall-clear fine cell."""
    nx, ny = wall_dist_m.shape
    ix = int(np.clip(round((robot_xy[0] - origin[0]) / voxel_size), 0, nx - 1))
    iy = int(np.clip(round((robot_xy[1] - origin[1]) / voxel_size), 0, ny - 1))
    if wall_dist_m[ix, iy] >= min_clear_m:
        return robot_xy
    rad = max(1, int(ceil(search_radius_m / voxel_size)))
    ix0, ix1 = max(0, ix - rad), min(nx, ix + rad + 1)
    iy0, iy1 = max(0, iy - rad), min(ny, iy + rad + 1)
    xs = origin[0] + np.arange(ix0, ix1, dtype=np.float64) * voxel_size
    ys = origin[1] + np.arange(iy0, iy1, dtype=np.float64) * voxel_size
    dx = xs[:, None] - robot_xy[0]
    dy = ys[None, :] - robot_xy[1]
    d2 = dx * dx + dy * dy
    within = d2 <= search_radius_m * search_radius_m + 1e-9
    wd = wall_dist_m[ix0:ix1, iy0:iy1]
    safe = within & (wd >= min_clear_m)
    if safe.any():
        best = int(np.argmin(np.where(safe, d2, inf)))
    else:
        best = int(np.argmax(np.where(within, wd, -inf)))
    bi, bj = divmod(best, iy1 - iy0)
    return float(xs[bi]), float(ys[bj])


def _extract_obstacle_span(
    raw_occupied: NDArray[np.bool_],
    origin: tuple[float, float, float],
    voxel_size: float,
    robot_xy: XY,
    waypoints: tuple[XY, ...],
    mode: str,
) -> tuple[float, float, float] | None:
    """Measure (xmin, xmax, y_mid) along planned path strictly from live voxels."""
    if mode not in ("cross", "duck"):
        return None
    _, bar_occ, roof_occ, _, _ = _classify_bands(raw_occupied, origin, voxel_size)
    samples, _ = _sample_polyline([robot_xy, *waypoints], ds=0.02)
    ix, iy = _to_fine_idx(samples, origin, voxel_size, bar_occ.shape)
    hits = bar_occ[ix, iy] if mode == "cross" else roof_occ[ix, iy]
    if not hits.any():
        return None
    hit_x = samples[hits, 0]
    hit_y = samples[hits, 1]
    return float(hit_x.min()), float(hit_x.max()), float(hit_y.mean())


def _remaining_cost_s(
    robot_xy: XY,
    state: OnlineRouteState,
    profile: ExpertCalibrationProfile,
    failure_penalty_s: float,
) -> float:
    rem = [robot_xy, *state.waypoints[state.waypoint_index :]]
    _, length = _sample_polyline(rem, ds=0.04)
    mode = state.candidate.mode
    speed = (
        profile.hurdle_speed_m_s
        if mode == "cross"
        else (profile.roof_speed_m_s if mode == "duck" else profile.walk_speed_m_s)
    )
    cal = state.candidate.passage.calibration
    fail_rate = 1.0 - (cal.successes / max(cal.trials, 1))
    return length / speed + failure_penalty_s * fail_rate


class OnlineStaticPlanner:
    """Incremental 3D voxel replanner on live LiDAR occupancy snapshots."""

    def __init__(
        self,
        *,
        origin: tuple[float, float, float],
        voxel_size: float,
        goal_xy: XY,
        config: OnlineStaticPlannerConfig | None = None,
        profile: ExpertCalibrationProfile | None = None,
    ) -> None:
        self.origin = origin
        self.voxel_size = voxel_size
        self.goal_xy = goal_xy
        self.config = config or OnlineStaticPlannerConfig()
        self.profile = profile or ExpertCalibrationProfile()
        self.state: OnlineRouteState | None = None
        self._last_plan_s = -inf
        self.planning_times_ms: list[float] = []
        self.replan_count = 0
        self.invalidation_replans = 0
        self.route_modes_history: list[str] = []

    def reset(self) -> None:
        self.state = None
        self._last_plan_s = -inf
        self.planning_times_ms.clear()
        self.replan_count = 0
        self.invalidation_replans = 0
        self.route_modes_history.clear()

    def advance_waypoint(
        self, robot_xy: XY, *, switch_radius_m: float | None = None
    ) -> XY:
        if self.state is None:
            return self.goal_xy
        st = self.state
        radius = (
            self.config.switch_radius_m
            if switch_radius_m is None
            else switch_radius_m
        )
        while not st.at_final_goal:
            wx, wy = st.current_waypoint
            if hypot(robot_xy[0] - wx, robot_xy[1] - wy) < radius:
                st.waypoint_index += 1
            else:
                break
        return st.current_waypoint

    def _route_invalidated(
        self,
        raw_occupied: NDArray[np.bool_],
        robot_xy: XY,
        remaining_waypoints: tuple[XY, ...],
        mode: str,
        *,
        close_xy: bool = False,
    ) -> bool:
        _, bar_occ, roof_occ, wall_dist_m, roof_bottom_m = _classify_bands(
            raw_occupied, self.origin, self.voxel_size, close_xy=close_xy
        )
        samples, _ = _sample_polyline([robot_xy, *remaining_waypoints], ds=0.04)
        ix, iy = _to_fine_idx(samples, self.origin, self.voxel_size, bar_occ.shape)
        check_slice = slice(3, None) if len(samples) > 4 else slice(None)
        if (
            wall_dist_m[ix[check_slice], iy[check_slice]]
            < self.config.min_route_wall_clear_m
        ).any():
            return True
        hits_bar = bar_occ[ix, iy]
        hits_roof = roof_occ[ix, iy]
        if mode in ("walk", "left", "right") and (
            hits_bar.any() or hits_roof.any()
        ):
            return True
        if mode == "cross" and hits_roof.any():
            return True
        if mode == "duck" and hits_roof.any():
            min_roof = float(roof_bottom_m[ix[hits_roof], iy[hits_roof]].min())
            if min_roof < self.profile.roof_min_clearance_m - 1e-6:
                return True
        return False

    def update(
        self,
        raw_occupied: NDArray[np.bool_],
        robot_xy: XY,
        *,
        now_s: float,
        committed: bool = False,
        switch_radius_m: float | None = None,
    ) -> OnlineRouteState | None:
        if committed and self.state is not None:
            self.advance_waypoint(robot_xy, switch_radius_m=switch_radius_m)
            if self.state.obs_span is None and self.state.candidate.mode in (
                "cross",
                "duck",
            ):
                closed = binary_closing(raw_occupied, structure=_CLOSING_3X3X1)
                span = _extract_obstacle_span(
                    closed,
                    self.origin,
                    self.voxel_size,
                    robot_xy,
                    self.state.waypoints,
                    self.state.candidate.mode,
                )
                if span is not None:
                    self.state.obs_span = span
            return self.state

        if (
            self.state is not None
            and hypot(
                robot_xy[0] - self.goal_xy[0], robot_xy[1] - self.goal_xy[1]
            )
            < 0.35
        ):
            self.state.waypoint_index = len(self.state.waypoints) - 1
            return self.state

        if self.state is not None:
            self.advance_waypoint(robot_xy, switch_radius_m=switch_radius_m)
            invalidated = self._route_invalidated(
                raw_occupied,
                robot_xy,
                self.state.waypoints[self.state.waypoint_index :],
                self.state.candidate.mode,
                close_xy=True,
            )
        else:
            invalidated = True

        due = invalidated or (
            now_s - self._last_plan_s >= self.config.replan_period_s - 1e-9
        )
        if not due:
            return self.state

        occ = binary_closing(raw_occupied, structure=_CLOSING_3X3X1)
        _, _, _, wall_dist_m, _ = _classify_bands(
            occ, self.origin, self.voxel_size
        )
        plan_start = _safe_start_xy(
            wall_dist_m,
            self.origin,
            self.voxel_size,
            robot_xy,
            self.profile.robot_radius_m + 0.08,
        )
        if (
            self.state is not None
            and hypot(
                plan_start[0] - self.goal_xy[0], plan_start[1] - self.goal_xy[1]
            )
            < 0.25
        ):
            self.state.waypoint_index = len(self.state.waypoints) - 1
            return self.state
        prior_exists = self.state is not None
        generated = plan_from_occupancy_grid(
            occ,
            origin=self.origin,
            voxel_size=self.voxel_size,
            start_xy=plan_start,
            goal_xy=self.goal_xy,
            profile=self.profile,
            min_success_rate=self.config.min_success_rate,
            failure_penalty_s=self.config.failure_penalty_s,
        )
        self._last_plan_s = now_s
        self.planning_times_ms.append(float(generated.planning_ms))
        self.replan_count += 1
        if invalidated and prior_exists:
            self.invalidation_replans += 1

        if generated.selected is None:
            return self.state

        cand = generated.selected
        assert generated.plan.total_cost_s is not None
        new_cost = float(generated.plan.total_cost_s)
        span = _extract_obstacle_span(
            occ,
            self.origin,
            self.voxel_size,
            robot_xy,
            cand.waypoints,
            cand.mode,
        )
        new_state = OnlineRouteState(
            candidate=cand,
            waypoints=cand.waypoints,
            waypoint_index=0,
            obs_span=span,
            cost_s=new_cost,
        )
        if invalidated or self.state is None:
            self.state = new_state
            if (
                not self.route_modes_history
                or self.route_modes_history[-1] != cand.mode
            ):
                self.route_modes_history.append(cand.mode)
            return self.state

        if cand.mode == self.state.candidate.mode:
            if span is not None:
                self.state.obs_span = span
            return self.state

        cur_cost = _remaining_cost_s(
            robot_xy, self.state, self.profile, self.config.failure_penalty_s
        )
        if new_cost + self.config.hysteresis_s < cur_cost:
            self.state = new_state
            if (
                not self.route_modes_history
                or self.route_modes_history[-1] != cand.mode
            ):
                self.route_modes_history.append(cand.mode)
        return self.state


__all__ = [
    "OnlineRouteState",
    "OnlineStaticPlanner",
    "OnlineStaticPlannerConfig",
]
