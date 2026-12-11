"""Unified online supervisor: Stage 4 static planning + P4a dynamic avoidance."""

from __future__ import annotations

import time
from collections import deque
from dataclasses import dataclass
from math import hypot, isfinite
from statistics import median

import numpy as np
from numpy.typing import NDArray
from scipy.ndimage import (
    binary_closing,
    binary_dilation,
    binary_erosion,
    binary_opening,
    label,
)

from embodied_learning.tasks.cat_high_level_planner import (
    XY,
    Bounds,
    BrakingOption,
    Motion,
    MotionCandidate,
    OccupancyPrediction,
    TimedSweep,
    choose_dynamic_motion,
)
from embodied_learning.tasks.cat_online_planner import (
    OnlineRouteState,
    OnlineStaticPlanner,
    _classify_bands,
)
from embodied_learning.tasks.cat_static_route_generator import _sample_polyline

_STRUCT_3X3 = np.ones((3, 3), dtype=int)


@dataclass(frozen=True)
class DynamicClusterConfig:
    """LiDAR foreground compact-cluster filter parameters."""

    z_min_m: float = 0.55
    z_max_m: float = 1.30
    min_robot_dist_m: float = 0.35
    max_range_m: float = 3.15
    cell_size_m: float = 0.11
    min_hits: int = 6
    max_span_xy_m: float = 1.05
    route_corridor_half_width_m: float = 1.55


@dataclass(frozen=True)
class UnifiedSupervisorConfig:
    """Thresholds balancing dynamic safety, rerouting, and skill entry."""

    robot_radius_m: float = 0.40
    lookahead_m: float = 3.20
    velocity_min_samples: int = 4
    velocity_deadband_m_s: float = 0.16
    track_max_age_s: float = 0.35
    stall_promote_s: float = 1.20
    clear_scans_to_resume: int = 2
    ramp_duration_s: float = 0.80
    ramp_travel_m: float = 0.50
    ramp_slow_travel_m: float = 0.38
    detour_offset_m: float = 0.95
    min_detour_wall_clear_m: float = 0.48
    estimate_velocity: bool = True
    dynamic_enabled: bool = True


@dataclass(frozen=True)
class DetectedCluster:
    """Compact upright dynamic obstacle candidate from live LiDAR points."""

    center_xy: XY
    bounds: Bounds
    hit_count: int
    span_xy_m: float


@dataclass(frozen=True)
class UnifiedDecision:
    """Step-level supervisory output over Unitree/CAT experts."""

    motion: Motion
    gain: float
    target_xy: XY
    allow_cat_entry: bool
    detour_active: bool
    dynamic_detected: bool
    dynamic_promoted_static: bool
    track: OccupancyPrediction | None
    supervisor_ms: float


def _point_to_polyline_dist(xy: XY, poly_samples: NDArray[np.float64]) -> float:
    dx = poly_samples[:, 0] - xy[0]
    dy = poly_samples[:, 1] - xy[1]
    return float(np.sqrt(np.min(dx * dx + dy * dy)))


def _compute_static_wall_mask(
    raw_occupied: NDArray[np.bool_],
    hits_xyz: NDArray[np.floating],
    origin: tuple[float, float, float],
    voxel_size: float,
) -> NDArray[np.bool_]:
    """Identify extended walls in 2D via directional morphology."""
    nx, ny, nz = raw_occupied.shape
    zs = origin[2] + np.arange(nz, dtype=np.float64) * voxel_size
    wall_z = (zs >= 0.25 - 1e-9) & (zs <= 1.15 + 1e-9)
    raw_2d = raw_occupied[:, :, wall_z].any(-1)

    hits_2d = np.zeros((nx, ny), dtype=bool)
    pts = np.asarray(hits_xyz, dtype=np.float64)
    if pts.ndim == 2 and pts.shape[1] == 3 and len(pts) > 0:
        finite = np.isfinite(pts).all(axis=1)
        in_z = finite & (pts[:, 2] >= 0.25) & (pts[:, 2] <= 1.15)
        sub = pts[in_z]
        if len(sub) > 0:
            ix = np.rint((sub[:, 0] - origin[0]) / voxel_size).astype(np.intp)
            iy = np.rint((sub[:, 1] - origin[1]) / voxel_size).astype(np.intp)
            in_grid = (ix >= 0) & (ix < nx) & (iy >= 0) & (iy < ny)
            hits_2d[ix[in_grid], iy[in_grid]] = True

    def _x_walls(mask_2d: NDArray[np.bool_], close_len: int) -> NDArray[np.bool_]:
        y3 = binary_dilation(mask_2d, structure=np.ones((1, 3), dtype=bool))
        cl = binary_closing(y3, structure=np.ones((close_len, 1), dtype=bool))
        return binary_opening(cl, structure=np.ones((28, 1), dtype=bool))

    x_walls = _x_walls(raw_2d, 5) | _x_walls(hits_2d, 9)
    x_guard = binary_dilation(x_walls, structure=np.ones((3, 3), dtype=bool))

    def _y_walls(mask_2d: NDArray[np.bool_]) -> NDArray[np.bool_]:
        no_x = mask_2d & ~x_guard
        cl = binary_closing(no_x, structure=np.ones((1, 5), dtype=bool))
        yw = binary_opening(cl, structure=np.ones((1, 28), dtype=bool))
        return binary_dilation(yw, structure=np.ones((3, 3), dtype=bool))

    y_walls = _y_walls(raw_2d) | _y_walls(hits_2d)
    return x_guard | y_walls


def _bounds_intersect_padded(a: Bounds, b: Bounds, pad: float = 0.20) -> bool:
    return not (
        a.upper[0] < b.lower[0] - pad
        or a.lower[0] > b.upper[0] + pad
        or a.upper[1] < b.lower[1] - pad
        or a.lower[1] > b.upper[1] + pad
    )


def extract_foreground_clusters(
    hits_xyz: NDArray[np.floating],
    robot_xy: XY,
    route_points: list[XY],
    config: DynamicClusterConfig | None = None,
    *,
    static_wall_mask: NDArray[np.bool_] | None = None,
    dynamic_roi_mask: NDArray[np.bool_] | None = None,
    origin: tuple[float, float, float] | None = None,
    voxel_size: float | None = None,
    ignored_boxes: tuple[Bounds, ...] = (),
) -> list[DetectedCluster]:
    """Extract compact dynamic-obstacle clusters near the planned corridor."""
    cfg = config or DynamicClusterConfig()
    if hits_xyz.size == 0:
        return []
    pts = np.asarray(hits_xyz, dtype=np.float64)
    if pts.ndim != 2 or pts.shape[1] != 3:
        raise ValueError("hits_xyz must have shape [N, 3].")
    finite = np.isfinite(pts).all(axis=1)
    pts = pts[finite]
    if len(pts) == 0:
        return []
    dx = pts[:, 0] - robot_xy[0]
    dy = pts[:, 1] - robot_xy[1]
    r2 = dx * dx + dy * dy
    in_band = (
        (pts[:, 2] >= cfg.z_min_m)
        & (pts[:, 2] <= cfg.z_max_m)
        & (r2 >= cfg.min_robot_dist_m * cfg.min_robot_dist_m)
        & (r2 <= cfg.max_range_m * cfg.max_range_m)
    )
    pts_xy = pts[in_band, :2]
    if (
        len(pts_xy) > 0
        and dynamic_roi_mask is not None
        and origin is not None
        and voxel_size is not None
    ):
        wx = np.rint((pts_xy[:, 0] - origin[0]) / voxel_size).astype(np.intp)
        wy = np.rint((pts_xy[:, 1] - origin[1]) / voxel_size).astype(np.intp)
        gx, gy = dynamic_roi_mask.shape
        in_grid = (wx >= 0) & (wx < gx) & (wy >= 0) & (wy < gy)
        keep = np.zeros(len(pts_xy), dtype=bool)
        keep[in_grid] = dynamic_roi_mask[wx[in_grid], wy[in_grid]]
        pts_xy = pts_xy[keep]
    elif (
        len(pts_xy) > 0
        and static_wall_mask is not None
        and origin is not None
        and voxel_size is not None
    ):
        wx = np.rint((pts_xy[:, 0] - origin[0]) / voxel_size).astype(np.intp)
        wy = np.rint((pts_xy[:, 1] - origin[1]) / voxel_size).astype(np.intp)
        gx, gy = static_wall_mask.shape
        in_grid = (wx >= 0) & (wx < gx) & (wy >= 0) & (wy < gy)
        keep = np.ones(len(pts_xy), dtype=bool)
        keep[in_grid] = ~static_wall_mask[wx[in_grid], wy[in_grid]]
        pts_xy = pts_xy[keep]
    for b in ignored_boxes:
        if len(pts_xy) == 0:
            break
        in_b = (
            (pts_xy[:, 0] >= b.lower[0] - 0.20)
            & (pts_xy[:, 0] <= b.upper[0] + 0.20)
            & (pts_xy[:, 1] >= b.lower[1] - 0.20)
            & (pts_xy[:, 1] <= b.upper[1] + 0.20)
        )
        pts_xy = pts_xy[~in_b]
    if len(pts_xy) < cfg.min_hits:
        return []

    cs = cfg.cell_size_m
    x0 = float(pts_xy[:, 0].min())
    y0 = float(pts_xy[:, 1].min())
    ix = np.floor((pts_xy[:, 0] - x0) / cs).astype(np.intp)
    iy = np.floor((pts_xy[:, 1] - y0) / cs).astype(np.intp)
    nx, ny = int(ix.max()) + 1, int(iy.max()) + 1
    grid = np.zeros((nx, ny), dtype=bool)
    grid[ix, iy] = True
    labels_grid, n_comp = label(grid, structure=_STRUCT_3X3)
    if n_comp == 0:
        return []

    pt_labels = labels_grid[ix, iy]
    poly_samples = (
        _sample_polyline(route_points, ds=0.10)[0]
        if len(route_points) >= 2
        else np.asarray([route_points[0]], dtype=np.float64)
    )
    clusters: list[DetectedCluster] = []
    for cid in range(1, n_comp + 1):
        sel = pt_labels == cid
        cnt = int(sel.sum())
        if cnt < cfg.min_hits:
            continue
        sub = pts_xy[sel]
        xmin, ymin = float(sub[:, 0].min()), float(sub[:, 1].min())
        xmax, ymax = float(sub[:, 0].max()), float(sub[:, 1].max())
        span = max(xmax - xmin, ymax - ymin)
        if span > cfg.max_span_xy_m:
            continue
        cx, cy = 0.5 * (xmin + xmax), 0.5 * (ymin + ymax)
        if _point_to_polyline_dist((cx, cy), poly_samples) > (
            cfg.route_corridor_half_width_m
        ):
            continue
        clusters.append(
            DetectedCluster(
                center_xy=(cx, cy),
                bounds=Bounds((xmin, ymin), (xmax, ymax)),
                hit_count=cnt,
                span_xy_m=span,
            )
        )
    clusters.sort(
        key=lambda c: hypot(
            c.center_xy[0] - robot_xy[0], c.center_xy[1] - robot_xy[1]
        )
    )
    return clusters


class DynamicObstacleTracker:
    """Short-horizon velocity estimator and stalled-vs-moving classifier."""

    def __init__(self, config: UnifiedSupervisorConfig | None = None) -> None:
        self.config = config or UnifiedSupervisorConfig()
        self.samples: deque[tuple[float, XY, Bounds]] = deque(maxlen=10)
        self.prediction: OccupancyPrediction | None = None
        self.stationary_since_s: float | None = None
        self._stationary_anchor: XY | None = None
        self.recent_bounds: deque[tuple[float, Bounds]] = deque(maxlen=12)
        self._first_xy: XY | None = None
        self._trail_seeded = False
        self.moving_trail: deque[Bounds] = deque(maxlen=64)

    @property
    def has_stable_velocity(self) -> bool:
        return len(self.samples) >= self.config.velocity_min_samples

    def reset(self) -> None:
        self.samples.clear()
        self.prediction = None
        self.stationary_since_s = None
        self._stationary_anchor = None
        self.recent_bounds.clear()
        self._first_xy = None
        self._trail_seeded = False
        self.moving_trail.clear()

    def observe(
        self, cluster: DetectedCluster | None, now_s: float
    ) -> tuple[OccupancyPrediction | None, bool]:
        if not isfinite(now_s) or (self.samples and now_s < self.samples[-1][0]):
            raise ValueError("Tracker timestamps must be finite and monotonic.")
        cfg = self.config
        if self.prediction is not None and not self.prediction.is_fresh(
            now_s, cfg.track_max_age_s
        ):
            self.samples.clear()
            self.prediction = None
            self.stationary_since_s = None
            self._stationary_anchor = None
            self._first_xy = None
            self._trail_seeded = False
        while self.recent_bounds and now_s - self.recent_bounds[0][0] > 0.70:
            self.recent_bounds.popleft()

        if cluster is None or (self.samples and now_s == self.samples[-1][0]):
            moving_vel = (
                cfg.estimate_velocity
                and self.has_stable_velocity
                and self.prediction is not None
                and hypot(*self.prediction.velocity_m_s)
                >= cfg.velocity_deadband_m_s
            )
            promoted = (
                not moving_vel
                and self.stationary_since_s is not None
                and now_s - self.stationary_since_s >= cfg.stall_promote_s - 1e-9
            )
            return self.prediction, promoted

        if self.samples:
            prev_xy = self.samples[-1][1]
            if (
                hypot(
                    cluster.center_xy[0] - prev_xy[0],
                    cluster.center_xy[1] - prev_xy[1],
                )
                > 0.70
            ):
                self.samples.clear()
                self.stationary_since_s = None
                self._stationary_anchor = None
                self._first_xy = cluster.center_xy
                self._trail_seeded = False

        if self._first_xy is None:
            self._first_xy = cluster.center_xy

        self.samples.append((now_s, cluster.center_xy, cluster.bounds))
        self.recent_bounds.append((now_s, cluster.bounds))

        vx = vy = 0.0
        if cfg.estimate_velocity and len(self.samples) >= 3:
            pts = [(t, xy) for t, xy, _ in self.samples]
            spans = [
                (tb - ta, pa, pb)
                for i, (ta, pa) in enumerate(pts[:-1])
                for tb, pb in pts[i + 1 :]
                if tb > ta
            ]
            if spans:
                baseline = max(dt for dt, _, _ in spans) * 0.5
                usable = [(dt, pa, pb) for dt, pa, pb in spans if dt >= baseline]
                raw_vx = median((pb[0] - pa[0]) / dt for dt, pa, pb in usable)
                raw_vy = median((pb[1] - pa[1]) / dt for dt, pa, pb in usable)
                vx = 0.0 if abs(raw_vx) < cfg.velocity_deadband_m_s else raw_vx
                vy = 0.0 if abs(raw_vy) < cfg.velocity_deadband_m_s else raw_vy

        if self._stationary_anchor is None:
            self._stationary_anchor = cluster.center_xy
            self.stationary_since_s = now_s
        else:
            anchor_disp = hypot(
                cluster.center_xy[0] - self._stationary_anchor[0],
                cluster.center_xy[1] - self._stationary_anchor[1],
            )
            if anchor_disp >= 0.14:
                self._stationary_anchor = cluster.center_xy
                self.stationary_since_s = now_s

        if (
            hypot(
                cluster.center_xy[0] - self._first_xy[0],
                cluster.center_xy[1] - self._first_xy[1],
            )
            >= 0.20
            or hypot(vx, vy) >= cfg.velocity_deadband_m_s
        ):
            if not self._trail_seeded:
                for _, _, prev_b in self.samples:
                    self.moving_trail.append(prev_b)
                self._trail_seeded = True
            else:
                self.moving_trail.append(cluster.bounds)

        moving_vel = (
            cfg.estimate_velocity
            and self.has_stable_velocity
            and hypot(vx, vy) >= cfg.velocity_deadband_m_s
        )
        promoted = (
            not moving_vel
            and self.stationary_since_s is not None
            and now_s - self.stationary_since_s >= cfg.stall_promote_s - 1e-9
        )
        # Expand thin visible face slightly to approximate physical body box.
        b = cluster.bounds
        half_x = max(0.23, 0.5 * (b.upper[0] - b.lower[0]))
        half_y = max(0.30, 0.5 * (b.upper[1] - b.lower[1]))
        cx, cy = cluster.center_xy
        expanded = Bounds((cx - half_x, cy - half_y), (cx + half_x, cy + half_y))
        self.prediction = OccupancyPrediction(
            expanded,
            (vx, vy),
            now_s,
            now_s + 5.0,
            error_m=0.10,
        )
        return self.prediction, promoted


def _footprint(a: XY, b: XY, radius: float) -> Bounds:
    return Bounds(
        (min(a[0], b[0]) - radius, min(a[1], b[1]) - radius),
        (max(a[0], b[0]) + radius, max(a[1], b[1]) + radius),
    )


def _polyline_sweeps(
    points: list[XY],
    speed_m_s: float,
    radius: float,
    *,
    max_len_m: float = 3.20,
    horizon_s: float = 4.50,
) -> tuple[TimedSweep, ...]:
    """Convert a planar polyline into contiguous <=250 ms TimedSweeps."""
    if len(points) < 2:
        p = points[0]
        return (TimedSweep(0.0, horizon_s, _footprint(p, p, radius)),)
    trimmed: list[XY] = [points[0]]
    acc = 0.0
    for a, b in zip(points[:-1], points[1:], strict=True):
        seg = hypot(b[0] - a[0], b[1] - a[1])
        if seg < 1e-6:
            continue
        if acc + seg >= max_len_m:
            u = (max_len_m - acc) / seg
            trimmed.append((a[0] + (b[0] - a[0]) * u, a[1] + (b[1] - a[1]) * u))
            break
        trimmed.append(b)
        acc += seg
    sweeps: list[TimedSweep] = []
    time_s = 0.0
    for a, b in zip(trimmed[:-1], trimmed[1:], strict=True):
        seg = hypot(b[0] - a[0], b[1] - a[1])
        dur = max(0.05, seg / max(speed_m_s, 0.10))
        pieces = max(1, int(np.ceil(dur / 0.25)))
        dt = dur / pieces
        for k in range(pieces):
            u, v = k / pieces, (k + 1) / pieces
            p0 = (a[0] + (b[0] - a[0]) * u, a[1] + (b[1] - a[1]) * u)
            p1 = (a[0] + (b[0] - a[0]) * v, a[1] + (b[1] - a[1]) * v)
            end_s = min(horizon_s, time_s + dt)
            if end_s <= time_s + 1e-9:
                return tuple(sweeps)
            sweeps.append(TimedSweep(time_s, end_s, _footprint(p0, p1, radius)))
            time_s = end_s
            if time_s >= horizon_s - 1e-9:
                return tuple(sweeps)
    if not sweeps:
        p = trimmed[0]
        sweeps.append(TimedSweep(0.0, horizon_s, _footprint(p, p, radius)))
    return tuple(sweeps)


def _gap_along_polyline(
    points: list[XY], target: Bounds, radius: float, max_lookahead_m: float = 3.20
) -> float:
    if len(points) < 2:
        return max_lookahead_m
    samples, _ = _sample_polyline(points, ds=0.04)
    dists = np.zeros(len(samples), dtype=np.float64)
    if len(samples) > 1:
        steps = np.hypot(
            np.diff(samples[:, 0]), np.diff(samples[:, 1])
        )
        dists[1:] = np.cumsum(steps)
    for k, (sx, sy) in enumerate(samples):
        if dists[k] > max_lookahead_m:
            break
        pt = (float(sx), float(sy))
        if _footprint(pt, pt, radius).intersects(target):
            return max(0.0, float(dists[k]) - 0.02)
    return max_lookahead_m


def _union_sweep_bounds(sweeps: tuple[TimedSweep, ...]) -> Bounds:
    box = sweeps[0].bounds
    for sw in sweeps[1:]:
        box = Bounds(
            (
                min(box.lower[0], sw.bounds.lower[0]),
                min(box.lower[1], sw.bounds.lower[1]),
            ),
            (
                max(box.upper[0], sw.bounds.upper[0]),
                max(box.upper[1], sw.bounds.upper[1]),
            ),
        )
    return box


def _local_detour_candidate(
    side_motion: Motion,
    robot_xy: XY,
    track: OccupancyPrediction,
    remaining: list[XY],
    *,
    wall_dist_m: NDArray[np.float64],
    bar_occ: NDArray[np.bool_],
    roof_occ: NDArray[np.bool_],
    origin: tuple[float, float, float],
    voxel_size: float,
    cfg: UnifiedSupervisorConfig,
) -> tuple[MotionCandidate, tuple[XY, ...]] | None:
    if len(remaining) < 2:
        return None
    ax, ay = remaining[0]
    bx, by = remaining[1]
    seg_len = hypot(bx - ax, by - ay)
    if seg_len < 0.25:
        return None
    ux, uy = (bx - ax) / seg_len, (by - ay) / seg_len
    sign = 1.0 if side_motion is Motion.LEFT else -1.0
    nx, ny = -uy * sign, ux * sign
    ocx = 0.5 * (track.bounds.lower[0] + track.bounds.upper[0])
    ocy = 0.5 * (track.bounds.lower[1] + track.bounds.upper[1])
    off = cfg.detour_offset_m
    wp_entry = (ocx - 0.75 * ux + nx * off, ocy - 0.75 * uy + ny * off)
    wp_exit = (ocx + 0.95 * ux + nx * off, ocy + 0.95 * uy + ny * off)
    # Only admit detour if obstacle is ahead along tangent.
    if (ocx - robot_xy[0]) * ux + (ocy - robot_xy[1]) * uy < -0.20:
        return None
    detour_pts = [robot_xy, wp_entry, wp_exit, *remaining[1:]]
    samples, _ = _sample_polyline(detour_pts[:3], ds=0.05)
    gx, gy = wall_dist_m.shape
    gmin_x = origin[0] + 0.35
    gmax_x = origin[0] + (gx - 1) * voxel_size - 0.35
    gmin_y = origin[1] + 0.35
    gmax_y = origin[1] + (gy - 1) * voxel_size - 0.35
    for px, py in (wp_entry, wp_exit):
        if px < gmin_x or px > gmax_x or py < gmin_y or py > gmax_y:
            return None
    ix = np.clip(
        np.rint((samples[:, 0] - origin[0]) / voxel_size).astype(np.intp),
        0,
        gx - 1,
    )
    iy = np.clip(
        np.rint((samples[:, 1] - origin[1]) / voxel_size).astype(np.intp),
        0,
        gy - 1,
    )
    if (wall_dist_m[ix, iy] < cfg.min_detour_wall_clear_m).any():
        return None
    if bar_occ[ix, iy].any() or roof_occ[ix, iy].any():
        return None
    sweeps = _polyline_sweeps(
        detour_pts, 0.48, cfg.robot_radius_m, max_len_m=cfg.lookahead_m
    )
    cost = 2.0 if side_motion is Motion.RIGHT else 2.1
    return MotionCandidate(side_motion, sweeps, cost), (wp_entry, wp_exit)


class UnifiedOnlineSupervisor:
    """Unified static+dynamic supervisor over live LiDAR points and voxels."""

    def __init__(
        self,
        static_planner: OnlineStaticPlanner,
        *,
        config: UnifiedSupervisorConfig | None = None,
        cluster_config: DynamicClusterConfig | None = None,
    ) -> None:
        self.static_planner = static_planner
        self.config = config or UnifiedSupervisorConfig()
        self.cluster_config = cluster_config or DynamicClusterConfig()
        self.tracker = DynamicObstacleTracker(self.config)
        self.motion: Motion = Motion.CONTINUE
        self._detour_waypoints: list[XY] = []
        self._detour_origin_mode: str | None = None
        self._clear_scans = 0
        self._stop_started_s: float | None = None
        self._stop_start_gain = 0.68
        self._current_gain = 1.0
        self._last_promoted = False
        self._active_track: OccupancyPrediction | None = None
        self._promoted_static_boxes: list[Bounds] = []
        self._holding_pre_entry = False
        self._pre_entry_clear_scans = 0
        self._ever_free_2d: NDArray[np.bool_] | None = None
        self._static_bar_2d: NDArray[np.bool_] | None = None

        self.supervisor_times_ms: list[float] = []
        self.dynamic_yield_count = 0
        self.dynamic_detour_count = 0
        self.detour_abort_count = 0
        self.stalled_promotion_count = 0
        self.pre_entry_hold_count = 0

    def reset(self) -> None:
        self.static_planner.reset()
        self.tracker.reset()
        self.motion = Motion.CONTINUE
        self._detour_waypoints.clear()
        self._detour_origin_mode = None
        self._clear_scans = 0
        self._stop_started_s = None
        self._stop_start_gain = 0.68
        self._current_gain = 1.0
        self._last_promoted = False
        self._active_track = None
        self._promoted_static_boxes.clear()
        self._holding_pre_entry = False
        self._pre_entry_clear_scans = 0
        self._ever_free_2d = None
        self._static_bar_2d = None
        self.supervisor_times_ms.clear()
        self.dynamic_yield_count = 0
        self.dynamic_detour_count = 0
        self.detour_abort_count = 0
        self.stalled_promotion_count = 0
        self.pre_entry_hold_count = 0

    def filter_static_occupancy(
        self, raw_occupied: NDArray[np.bool_]
    ) -> NDArray[np.bool_]:
        """Mask transient dynamic obstacles; unmask once stalled."""
        if not self.config.dynamic_enabled:
            return raw_occupied
        blocked = list(self._promoted_static_boxes)
        if self._last_promoted and self._active_track is not None:
            blocked.append(self._active_track.bounds)
        bounds_to_clear: list[Bounds] = [
            b
            for b in self.tracker.moving_trail
            if not any(_bounds_intersect_padded(b, blk, 0.20) for blk in blocked)
        ]
        if self._active_track is not None and not self._last_promoted:
            recent = [b for _, b in self.tracker.recent_bounds]
            if not recent:
                recent = [self._active_track.bounds]
            bounds_to_clear.extend(recent)
        if not bounds_to_clear:
            return raw_occupied
        filtered = raw_occupied.copy()
        origin = self.static_planner.origin
        vs = self.static_planner.voxel_size
        nx, ny, nz = filtered.shape
        zs = origin[2] + np.arange(nz, dtype=np.float64) * vs
        body_z = (zs >= 0.02) & (zs <= 1.55)
        upper_z = (zs >= 0.16) & (zs <= 1.55)
        for idx, b in enumerate(bounds_to_clear):
            pad = 0.16 if idx == len(bounds_to_clear) - 1 else 0.08
            ix0 = max(0, int(np.floor((b.lower[0] - pad - origin[0]) / vs)))
            ix1 = min(nx, int(np.ceil((b.upper[0] + pad - origin[0]) / vs)) + 1)
            iy0 = max(0, int(np.floor((b.lower[1] - pad - origin[1]) / vs)))
            iy1 = min(ny, int(np.ceil((b.upper[1] + pad - origin[1]) / vs)) + 1)
            if ix0 < ix1 and iy0 < iy1:
                sub = filtered[ix0:ix1, iy0:iy1, :]
                sub[:, :, upper_z] = False
                if self._static_bar_2d is not None:
                    keep_bar = self._static_bar_2d[ix0:ix1, iy0:iy1, None]
                    sub[:, :, body_z] &= keep_bar
                else:
                    sub[:, :, body_z] = False
        return filtered

    def _update_static_bar(self, raw_occupied: NDArray[np.bool_]) -> None:
        origin = self.static_planner.origin
        vs = self.static_planner.voxel_size
        nx, ny, nz = raw_occupied.shape
        zs = origin[2] + np.arange(nz, dtype=np.float64) * vs
        bar_z = (zs >= 0.02 - 1e-9) & (zs <= 0.14 + 1e-9)
        tall_z = (zs >= 0.20 - 1e-9) & (zs <= 1.55 + 1e-9)
        bar_only = (
            raw_occupied[:, :, bar_z].any(-1)
            & ~raw_occupied[:, :, tall_z].any(-1)
        )
        dyn_boxes = list(self.tracker.moving_trail)
        dyn_boxes.extend(b for _, b in self.tracker.recent_bounds)
        if self._active_track is not None:
            dyn_boxes.append(self._active_track.bounds)
        for b in dyn_boxes:
            ix0 = max(0, int(np.floor((b.lower[0] - 0.20 - origin[0]) / vs)))
            ix1 = min(nx, int(np.ceil((b.upper[0] + 0.20 - origin[0]) / vs)) + 1)
            iy0 = max(0, int(np.floor((b.lower[1] - 0.20 - origin[1]) / vs)))
            iy1 = min(ny, int(np.ceil((b.upper[1] + 0.20 - origin[1]) / vs)) + 1)
            if ix0 < ix1 and iy0 < iy1:
                bar_only[ix0:ix1, iy0:iy1] = False
        if (
            self._static_bar_2d is None
            or self._static_bar_2d.shape != bar_only.shape
        ):
            self._static_bar_2d = bar_only.copy()
        else:
            self._static_bar_2d |= bar_only

    def _update_ever_free(
        self, raw_occupied: NDArray[np.bool_], known_mask: NDArray[np.bool_]
    ) -> None:
        origin = self.static_planner.origin
        vs = self.static_planner.voxel_size
        nz = raw_occupied.shape[2]
        zs = origin[2] + np.arange(nz, dtype=np.float64) * vs
        free_z = (zs >= 0.45 - 1e-9) & (zs <= 1.30 + 1e-9)
        wall_z = (zs >= 0.25 - 1e-9) & (zs <= 1.15 + 1e-9)
        free_now = (
            known_mask[:, :, free_z] & ~raw_occupied[:, :, free_z]
        ).any(-1) & ~raw_occupied[:, :, wall_z].any(-1)
        if self._ever_free_2d is None or self._ever_free_2d.shape != free_now.shape:
            self._ever_free_2d = free_now.copy()
        else:
            self._ever_free_2d |= free_now

    def update_static_map(
        self,
        raw_occupied: NDArray[np.bool_],
        robot_xy: XY,
        *,
        now_s: float,
        committed: bool = False,
        switch_radius_m: float | None = None,
        known_mask: NDArray[np.bool_] | None = None,
    ) -> OnlineRouteState | None:
        if known_mask is not None:
            self._update_ever_free(raw_occupied, known_mask)
        self._update_static_bar(raw_occupied)
        filtered = self.filter_static_occupancy(raw_occupied)
        prev_mode = (
            self.static_planner.state.candidate.mode
            if self.static_planner.state is not None
            else None
        )
        route_state = self.static_planner.update(
            filtered,
            robot_xy,
            now_s=now_s,
            committed=committed,
            switch_radius_m=switch_radius_m,
        )
        new_mode = (
            route_state.candidate.mode if route_state is not None else None
        )
        if self._last_promoted and route_state is not None:
            still_blocked = self.static_planner._route_invalidated(
                filtered,
                robot_xy,
                route_state.waypoints[route_state.waypoint_index :],
                route_state.candidate.mode,
                close_xy=True,
            )
            if (prev_mode is not None and new_mode != prev_mode) or (
                not still_blocked
            ):
                if self._active_track is not None:
                    self._promoted_static_boxes.append(self._active_track.bounds)
                self.tracker.reset()
                self._active_track = None
                self._last_promoted = False
                self._holding_pre_entry = False
                self._pre_entry_clear_scans = 0
                self.motion = Motion.CONTINUE
                self._current_gain = 1.0
                self._stop_started_s = None
                self._clear_scans = 0
        return route_state

    def _has_cat_crossing_conflict(
        self,
        obs_span: tuple[float, float, float] | None,
        now_s: float,
        robot_xy: XY | None = None,
    ) -> bool:
        track = self._active_track
        if track is None or obs_span is None:
            return False
        obs_xmin, obs_xmax, obs_y = obs_span
        if self.config.estimate_velocity:
            cx = 0.5 * (track.bounds.lower[0] + track.bounds.upper[0])
            cy = 0.5 * (track.bounds.lower[1] + track.bounds.upper[1])
            in_x = obs_xmin - 0.50 <= cx <= obs_xmax + 1.80
            deadband = self.config.velocity_deadband_m_s
            if not self.tracker.has_stable_velocity:
                if in_x and abs(cy - obs_y) <= 1.55:
                    return True
            elif (
                not self._last_promoted
                and abs(track.velocity_m_s[1]) < deadband
                and in_x
                and abs(cy - obs_y) <= 1.25
            ):
                return True
        start_xy = (obs_xmin - 1.35, obs_y) if robot_xy is None else robot_xy
        cross_path = [start_xy, (obs_xmax + 1.25, obs_y)]
        for speed in (0.35, 0.48, 0.68):
            sweeps = _polyline_sweeps(
                cross_path,
                speed,
                0.72,
                max_len_m=4.5,
                horizon_s=7.5,
            )
            for sw in sweeps:
                occ = track.during(now_s + sw.start_s, now_s + sw.end_s)
                if occ is not None and sw.bounds.intersects(occ):
                    return True
        return False

    def allow_cat_entry(
        self,
        obs_span: tuple[float, float, float] | None,
        now_s: float,
        robot_xy: XY | None = None,
    ) -> bool:
        """Hold before hurdle/roof if dynamic sweep intersects crossing path."""
        if not self.config.dynamic_enabled or obs_span is None:
            return True
        if self.motion is not Motion.CONTINUE and not self._holding_pre_entry:
            return False
        return not self._has_cat_crossing_conflict(
            obs_span, now_s, robot_xy=robot_xy
        )

    def _apply_pre_entry_hold(
        self,
        span: tuple[float, float, float] | None,
        route_mode: str,
        robot_xy: XY,
        now_s: float,
        settled_stop: bool,
        *,
        allow_release: bool,
    ) -> bool:
        conflict = (
            self.config.dynamic_enabled
            and span is not None
            and self._has_cat_crossing_conflict(
                span, now_s, robot_xy=robot_xy
            )
        )
        near_cat = span is not None and (
            (route_mode == "cross" and span[0] - 2.00 <= robot_xy[0] < span[1])
            or (
                route_mode == "duck"
                and span[0] - 1.65 <= robot_xy[0] < span[1]
                and abs(robot_xy[1] - span[2]) < 0.80
            )
        )
        if conflict and near_cat:
            self._pre_entry_clear_scans = 0
            if not self._holding_pre_entry:
                self.pre_entry_hold_count += 1
                self._holding_pre_entry = True
            if self.motion not in (Motion.STOP, Motion.UNAVAILABLE):
                self.motion = Motion.STOP
                self._stop_start_gain = min(self._current_gain, 0.68)
                self._stop_started_s = now_s
                self._detour_waypoints.clear()
            self._current_gain = self._compute_ramp_gain(now_s, settled_stop)
            return False
        if self._holding_pre_entry:
            if allow_release and not conflict:
                self._pre_entry_clear_scans += 1
                if self._pre_entry_clear_scans >= 3:
                    self.motion = Motion.CONTINUE
                    self._current_gain = 1.0
                    self._stop_started_s = None
                    self._clear_scans = 0
                    self._holding_pre_entry = False
                    self._pre_entry_clear_scans = 0
                else:
                    if self.motion is Motion.STOP:
                        self._current_gain = self._compute_ramp_gain(
                            now_s, settled_stop
                        )
                    return False
            elif self.motion is Motion.CONTINUE and not conflict:
                self._holding_pre_entry = False
                self._pre_entry_clear_scans = 0
            else:
                return False
        return (self.motion is Motion.CONTINUE) and (not conflict)

    def advance_local_detour(self, robot_xy: XY) -> None:
        while self._detour_waypoints:
            wx, wy = self._detour_waypoints[0]
            if hypot(robot_xy[0] - wx, robot_xy[1] - wy) < 0.30:
                self._detour_waypoints.pop(0)
            else:
                break
        if not self._detour_waypoints and self.motion in (Motion.LEFT, Motion.RIGHT):
            self.motion = Motion.CONTINUE
            self._current_gain = 1.0

    def _compute_ramp_gain(self, now_s: float, settled: bool) -> float:
        if settled or self._stop_started_s is None:
            return 0.0
        elapsed = max(0.0, now_s - self._stop_started_s)
        dur = max(self.config.ramp_duration_s, 1e-6)
        if elapsed >= dur:
            return 0.0
        return max(0.0, self._stop_start_gain * (1.0 - elapsed / dur))

    def step_ramp_gain(self, now_s: float, *, settled: bool = False) -> float:
        """Evaluate smooth ramp braking gain on each 50 Hz control step."""
        if self.motion is Motion.STOP:
            self._current_gain = self._compute_ramp_gain(now_s, settled)
        return self._current_gain

    def _finish(
        self,
        t0: float,
        *,
        target_xy: XY,
        allow_cat: bool,
        detected: bool,
        track: OccupancyPrediction | None,
    ) -> UnifiedDecision:
        ms = round((time.perf_counter() - t0) * 1000.0, 3)
        self.supervisor_times_ms.append(ms)
        return UnifiedDecision(
            motion=self.motion,
            gain=self._current_gain,
            target_xy=target_xy,
            allow_cat_entry=allow_cat,
            detour_active=bool(self._detour_waypoints),
            dynamic_detected=detected,
            dynamic_promoted_static=self._last_promoted,
            track=track,
            supervisor_ms=ms,
        )

    def step_dynamic(
        self,
        hits_xyz: NDArray[np.floating],
        raw_occupied: NDArray[np.bool_],
        robot_xy: XY,
        speed_m_s: float,
        now_s: float,
        route_state: OnlineRouteState | None,
        *,
        in_cat_mode: bool = False,
        settled_stop: bool = False,
        known_mask: NDArray[np.bool_] | None = None,
    ) -> UnifiedDecision:
        t0 = time.perf_counter()
        if route_state is not None:
            rem_wps = list(route_state.waypoints[route_state.waypoint_index :])
            base_target = route_state.current_waypoint
            span = route_state.obs_span
            route_mode = route_state.candidate.mode
        else:
            rem_wps = [self.static_planner.goal_xy]
            base_target = self.static_planner.goal_xy
            span = None
            route_mode = "walk"

        if not self.config.dynamic_enabled or in_cat_mode:
            self._active_track = None
            self._last_promoted = False
            self.motion = Motion.CONTINUE
            self._current_gain = 1.0
            self._detour_waypoints.clear()
            return self._finish(
                t0,
                target_xy=base_target,
                allow_cat=True,
                detected=False,
                track=None,
            )

        self.advance_local_detour(robot_xy)
        route_poly = [robot_xy, *rem_wps]
        if known_mask is not None:
            self._update_ever_free(raw_occupied, known_mask)
        if self._ever_free_2d is not None:
            roi_mask = binary_erosion(
                self._ever_free_2d, structure=np.ones((3, 3), dtype=bool)
            )
            clusters = extract_foreground_clusters(
                hits_xyz,
                robot_xy,
                route_poly,
                self.cluster_config,
                dynamic_roi_mask=roi_mask,
                origin=self.static_planner.origin,
                voxel_size=self.static_planner.voxel_size,
                ignored_boxes=tuple(self._promoted_static_boxes),
            )
        else:
            filtered_occ = self.filter_static_occupancy(raw_occupied)
            wall_mask = _compute_static_wall_mask(
                filtered_occ,
                hits_xyz,
                self.static_planner.origin,
                self.static_planner.voxel_size,
            )
            clusters = extract_foreground_clusters(
                hits_xyz,
                robot_xy,
                route_poly,
                self.cluster_config,
                static_wall_mask=wall_mask,
                origin=self.static_planner.origin,
                voxel_size=self.static_planner.voxel_size,
                ignored_boxes=tuple(self._promoted_static_boxes),
            )
        was_promoted = self._last_promoted
        track, promoted = self.tracker.observe(
            clusters[0] if clusters else None, now_s
        )
        self._active_track = track
        self._last_promoted = promoted
        if promoted and not was_promoted:
            self.stalled_promotion_count += 1

        cfg = self.config
        if track is None:
            if (
                not self._holding_pre_entry
                and self.motion in (Motion.STOP, Motion.SLOW, Motion.UNAVAILABLE)
            ):
                self._clear_scans += 1
                if self._clear_scans >= cfg.clear_scans_to_resume:
                    self.motion = Motion.CONTINUE
                    self._current_gain = 1.0
                    self._stop_started_s = None
                    self._clear_scans = 0
            if self.motion is Motion.STOP:
                self._current_gain = self._compute_ramp_gain(now_s, settled_stop)
            allow_cat = self._apply_pre_entry_hold(
                span,
                route_mode,
                robot_xy,
                now_s,
                settled_stop,
                allow_release=self._holding_pre_entry,
            )
            tgt = (
                self._detour_waypoints[0]
                if self._detour_waypoints
                else base_target
            )
            return self._finish(
                t0,
                target_xy=tgt,
                allow_cat=allow_cat,
                detected=False,
                track=None,
            )

        # Warm-up before stable velocity: slow cautiously without detour lock.
        if cfg.estimate_velocity and not self.tracker.has_stable_velocity:
            gap = _gap_along_polyline(
                route_poly, track.bounds, cfg.robot_radius_m, cfg.lookahead_m
            )
            if (
                gap < cfg.lookahead_m
                and not self._holding_pre_entry
                and self.motion not in (Motion.STOP, Motion.UNAVAILABLE)
            ):
                if self.motion is Motion.CONTINUE:
                    self.dynamic_yield_count += 1
                self.motion = Motion.SLOW
                self._current_gain = 0.60
                self._clear_scans = 0
            elif self.motion is Motion.STOP:
                self._current_gain = self._compute_ramp_gain(now_s, settled_stop)
            allow_cat = self._apply_pre_entry_hold(
                span,
                route_mode,
                robot_xy,
                now_s,
                settled_stop,
                allow_release=False,
            )
            tgt = (
                self._detour_waypoints[0]
                if self._detour_waypoints
                else base_target
            )
            return self._finish(
                t0,
                target_xy=tgt,
                allow_cat=allow_cat,
                detected=True,
                track=track,
            )

        # If currently executing a local detour, re-check against updated forecast.
        if self._detour_waypoints:
            if self._detour_origin_mode != route_mode:
                self._detour_waypoints.clear()
            else:
                detour_poly = [robot_xy, *self._detour_waypoints, *rem_wps]
                d_sweeps = _polyline_sweeps(
                    detour_poly, 0.48, cfg.robot_radius_m, max_len_m=cfg.lookahead_m
                )
                d_cand = MotionCandidate(self.motion, d_sweeps, 2.0)
                d_gap = _gap_along_polyline(
                    detour_poly,
                    track.bounds,
                    cfg.robot_radius_m,
                    cfg.lookahead_m,
                )
                d_travel = (
                    cfg.ramp_slow_travel_m
                    if speed_m_s <= 0.44
                    else cfg.ramp_travel_m
                )
                d_stop = _polyline_sweeps(
                    detour_poly,
                    max(speed_m_s, 0.35),
                    cfg.robot_radius_m,
                    max_len_m=d_travel,
                )
                d_brake = BrakingOption(
                    TimedSweep(0.0, 4.5, _union_sweep_bounds(d_stop)),
                    d_gap,
                    0.08,
                    d_travel - 0.08,
                    0.12,
                )
                recheck = choose_dynamic_motion(
                    (d_cand,),
                    (track,),
                    d_brake,
                    now_s=now_s,
                    max_observation_age_s=cfg.track_max_age_s,
                )
                if recheck.motion in (Motion.LEFT, Motion.RIGHT):
                    self._current_gain = 1.0
                    allow_cat = self._apply_pre_entry_hold(
                        span,
                        route_mode,
                        robot_xy,
                        now_s,
                        settled_stop,
                        allow_release=False,
                    )
                    tgt = (
                        self._detour_waypoints[0]
                        if self._detour_waypoints
                        else base_target
                    )
                    return self._finish(
                        t0,
                        target_xy=tgt,
                        allow_cat=allow_cat,
                        detected=True,
                        track=track,
                    )
                # Abort unsafe detour cleanly before collision!
                self._detour_waypoints.clear()
                self.detour_abort_count += 1
                self.motion = Motion.STOP
                self._stop_start_gain = min(self._current_gain, 0.68)
                self._stop_started_s = now_s
                self._current_gain = self._compute_ramp_gain(now_s, settled_stop)
                allow_cat = self._apply_pre_entry_hold(
                    span,
                    route_mode,
                    robot_xy,
                    now_s,
                    settled_stop,
                    allow_release=False,
                )
                return self._finish(
                    t0,
                    target_xy=base_target,
                    allow_cat=allow_cat,
                    detected=True,
                    track=track,
                )

        # Build route-aligned candidate maneuvers and braking fallback.
        candidates: list[MotionCandidate] = [
            MotionCandidate(
                Motion.CONTINUE,
                _polyline_sweeps(
                    route_poly, 0.52, cfg.robot_radius_m, max_len_m=cfg.lookahead_m
                ),
                0.0,
            )
        ]
        if abs(track.velocity_m_s[1]) >= cfg.velocity_deadband_m_s:
            candidates.append(
                MotionCandidate(
                    Motion.SLOW,
                    _polyline_sweeps(
                        route_poly,
                        0.34,
                        cfg.robot_radius_m,
                        max_len_m=cfg.lookahead_m,
                    ),
                    1.0,
                )
            )
        static_occ = self.filter_static_occupancy(raw_occupied)
        _, bar_occ, roof_occ, wall_dist_m, _ = _classify_bands(
            static_occ,
            self.static_planner.origin,
            self.static_planner.voxel_size,
            close_xy=True,
        )
        detour_plans: dict[Motion, tuple[XY, ...]] = {}
        for side in (Motion.RIGHT, Motion.LEFT):
            res = _local_detour_candidate(
                side,
                robot_xy,
                track,
                route_poly,
                wall_dist_m=wall_dist_m,
                bar_occ=bar_occ,
                roof_occ=roof_occ,
                origin=self.static_planner.origin,
                voxel_size=self.static_planner.voxel_size,
                cfg=cfg,
            )
            if res is not None:
                cand, wps = res
                candidates.append(cand)
                detour_plans[side] = wps

        gap = _gap_along_polyline(
            route_poly, track.bounds, cfg.robot_radius_m, cfg.lookahead_m
        )
        reduced = self.motion is Motion.SLOW and speed_m_s <= 0.44
        travel = cfg.ramp_slow_travel_m if reduced else cfg.ramp_travel_m
        stop_sweeps = _polyline_sweeps(
            route_poly, max(speed_m_s, 0.35), cfg.robot_radius_m, max_len_m=travel
        )
        brake = BrakingOption(
            TimedSweep(0.0, 4.5, _union_sweep_bounds(stop_sweeps)),
            gap,
            0.08,
            travel - 0.08,
            0.12,
        )
        decision = choose_dynamic_motion(
            tuple(candidates),
            (track,),
            brake,
            now_s=now_s,
            max_observation_age_s=cfg.track_max_age_s,
        )
        chosen_raw = decision.motion
        chosen = chosen_raw

        # Hysteresis: pre-entry hold or clear_scans controls resume to CONTINUE.
        if self._holding_pre_entry and chosen in (
            Motion.CONTINUE,
            Motion.SLOW,
            Motion.LEFT,
            Motion.RIGHT,
        ):
            chosen = self.motion
        elif (
            self.motion in (Motion.STOP, Motion.SLOW, Motion.UNAVAILABLE)
            and chosen is Motion.CONTINUE
        ):
            self._clear_scans += 1
            if self._clear_scans < cfg.clear_scans_to_resume:
                chosen = self.motion
        else:
            self._clear_scans = 0

        if chosen is not self.motion:
            if chosen in (Motion.SLOW, Motion.STOP, Motion.UNAVAILABLE):
                self.dynamic_yield_count += 1
            if chosen in (Motion.LEFT, Motion.RIGHT):
                self.dynamic_detour_count += 1
                self._detour_waypoints = list(detour_plans[chosen])
                self._detour_origin_mode = route_mode
            if chosen is Motion.STOP:
                self._stop_start_gain = min(self._current_gain, 0.68)
                self._stop_started_s = now_s
            else:
                self._stop_started_s = None
            self.motion = chosen

        if self.motion is Motion.STOP:
            self._current_gain = self._compute_ramp_gain(now_s, settled_stop)
        elif self.motion is Motion.UNAVAILABLE:
            self._current_gain = 0.0
        elif self.motion is Motion.SLOW:
            self._current_gain = 0.38
        else:
            self._current_gain = 1.0

        allow_cat = self._apply_pre_entry_hold(
            span,
            route_mode,
            robot_xy,
            now_s,
            settled_stop,
            allow_release=(chosen_raw is Motion.CONTINUE),
        )
        tgt = self._detour_waypoints[0] if self._detour_waypoints else base_target
        return self._finish(
            t0,
            target_xy=tgt,
            allow_cat=allow_cat,
            detected=True,
            track=track,
        )


__all__ = [
    "DetectedCluster",
    "DynamicClusterConfig",
    "DynamicObstacleTracker",
    "UnifiedDecision",
    "UnifiedOnlineSupervisor",
    "UnifiedSupervisorConfig",
    "extract_foreground_clusters",
]
