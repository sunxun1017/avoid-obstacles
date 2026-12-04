"""Automatic static candidate generation from 3D occupancy voxel grids."""

from __future__ import annotations

import time
from dataclasses import dataclass
from math import hypot, inf
from typing import Literal

import numpy as np
from numpy.typing import NDArray
from scipy.ndimage import distance_transform_edt
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra

from embodied_learning.tasks.cat_high_level_planner import (
    XY,
    Passage,
    PassageCalibration,
    PassageMode,
    StaticPlan,
    plan_static_route,
)

ExpertName = Literal["unitree_walk", "cat_traversal_v2"]

_NEIGHBORS_8 = (
    (1, 0, 1.0),
    (-1, 0, 1.0),
    (0, 1, 1.0),
    (0, -1, 1.0),
    (1, 1, 2**0.5),
    (1, -1, 2**0.5),
    (-1, 1, 2**0.5),
    (-1, -1, 2**0.5),
)


@dataclass(frozen=True)
class ExpertCalibrationProfile:
    """Empirical speed, clearance, and success-rate table from Stages 1-2."""

    trials: int = 32
    robot_radius_m: float = 0.44
    upright_wall_margin_m: float = 0.52
    walk_speed_m_s: float = 0.50
    walk_success_rate: float = 0.96
    hurdle_speed_m_s: float = 0.48
    hurdle_max_height_m: float = 0.13
    hurdle_max_thickness_m: float = 0.32
    hurdle_min_approach_clear_m: float = 0.55
    hurdle_min_exit_clear_m: float = 0.55
    hurdle_min_corridor_width_m: float = 1.80
    hurdle_success_by_bars: tuple[tuple[int, float], ...] = (
        (1, 0.94),
        (2, 0.90),
        (3, 0.85),
        (4, 0.63),
    )
    roof_speed_m_s: float = 0.45
    roof_min_clearance_m: float = 1.30
    roof_min_corridor_width_m: float = 1.80
    roof_min_exit_clear_m: float = 0.55
    roof_success_135: float = 0.97
    roof_success_130: float = 0.81

    def hurdle_rate(self, bar_count: int) -> float | None:
        for count, rate in self.hurdle_success_by_bars:
            if bar_count <= count:
                return rate
        return None


@dataclass(frozen=True)
class GeneratedRouteCandidate:
    """A topologically distinct candidate extracted from 3D occupancy voxels."""

    name: str
    mode: PassageMode
    expert: ExpertName
    waypoints: tuple[XY, ...]
    path_length_m: float
    min_clearance_m: float
    bar_count: int
    max_bar_height_m: float
    min_roof_height_m: float
    approach_clear_m: float
    exit_clear_m: float
    admissible: bool
    rejection_reason: str | None
    passage: Passage


@dataclass(frozen=True)
class GeneratedStaticPlan:
    """Full candidate set, admission checks, selected route, and timing."""

    candidates: tuple[GeneratedRouteCandidate, ...]
    selected: GeneratedRouteCandidate | None
    plan: StaticPlan
    planning_ms: float


def _pool_or_2x2(mask: NDArray[np.bool_]) -> NDArray[np.bool_]:
    nx_c, ny_c = mask.shape[0] // 2, mask.shape[1] // 2
    return mask[: 2 * nx_c, : 2 * ny_c].reshape(nx_c, 2, ny_c, 2).any((1, 3))


def _pool_min_2x2(arr: NDArray[np.float64]) -> NDArray[np.float64]:
    nx_c, ny_c = arr.shape[0] // 2, arr.shape[1] // 2
    return arr[: 2 * nx_c, : 2 * ny_c].reshape(nx_c, 2, ny_c, 2).min((1, 3))


def _chord_is_clear(
    p0: XY,
    p1: XY,
    wall_dist_m: NDArray[np.float64],
    origin: tuple[float, float, float],
    voxel_size: float,
    min_wall_dist: float,
) -> bool:
    samples, _ = _sample_polyline([p0, p1], ds=0.04)
    ix, iy = _to_fine_idx(samples, origin, voxel_size, wall_dist_m.shape)
    return bool((wall_dist_m[ix, iy] >= min_wall_dist - 1e-6).all())


def _rdp_safe(
    points: list[XY],
    wall_dist_m: NDArray[np.float64],
    origin: tuple[float, float, float],
    voxel_size: float,
    *,
    eps: float,
    min_wall_dist: float,
) -> list[XY]:
    if len(points) <= 2:
        return points
    x1, y1 = points[0]
    x2, y2 = points[-1]
    dx, dy = x2 - x1, y2 - y1
    denom = hypot(dx, dy)
    best_i, best_d = 1, -1.0
    for i in range(1, len(points) - 1):
        px, py = points[i]
        d = (
            hypot(px - x1, py - y1)
            if denom < 1e-9
            else abs(dx * (py - y1) - dy * (px - x1)) / denom
        )
        if d > best_d:
            best_i, best_d = i, d
    if best_d <= eps and _chord_is_clear(
        points[0], points[-1], wall_dist_m, origin, voxel_size, min_wall_dist
    ):
        return [points[0], points[-1]]
    left = _rdp_safe(
        points[: best_i + 1],
        wall_dist_m,
        origin,
        voxel_size,
        eps=eps,
        min_wall_dist=min_wall_dist,
    )
    right = _rdp_safe(
        points[best_i:],
        wall_dist_m,
        origin,
        voxel_size,
        eps=eps,
        min_wall_dist=min_wall_dist,
    )
    return left[:-1] + right


def _simplify_waypoints(
    path_xy: list[XY],
    start_xy: XY,
    goal_xy: XY,
    *,
    wall_dist_m: NDArray[np.float64],
    origin: tuple[float, float, float],
    voxel_size: float,
    min_wall_dist: float,
) -> tuple[XY, ...]:
    pts = [start_xy, *path_xy[1:-1], goal_xy]
    simplified = _rdp_safe(
        pts,
        wall_dist_m,
        origin,
        voxel_size,
        eps=0.14,
        min_wall_dist=min_wall_dist,
    )
    kept: list[XY] = []
    for pt in simplified[1:-1]:
        if hypot(pt[0] - start_xy[0], pt[1] - start_xy[1]) < 0.35:
            continue
        if hypot(pt[0] - goal_xy[0], pt[1] - goal_xy[1]) < 0.35:
            continue
        if kept and hypot(pt[0] - kept[-1][0], pt[1] - kept[-1][1]) < 0.30:
            continue
        kept.append((round(pt[0], 3), round(pt[1], 3)))
    kept.append((float(goal_xy[0]), float(goal_xy[1])))
    return tuple(kept)


def _all_pairs_coarse_paths(
    passable: NDArray[np.bool_],
    cost_field: NDArray[np.float64],
    sources_ij: list[tuple[int, int]],
    step_m: float,
) -> tuple[NDArray[np.float64], NDArray[np.int32]] | None:
    nx, ny = passable.shape
    for sij in sources_ij:
        if not passable[sij]:
            return None
    n_nodes = nx * ny
    rows, cols, weights = [], [], []
    idx_grid = np.arange(n_nodes, dtype=np.int32).reshape(nx, ny)
    for dx, dy, diag in _NEIGHBORS_8:
        sx0, sx1 = max(0, -dx), min(nx, nx - dx)
        sy0, sy1 = max(0, -dy), min(ny, ny - dy)
        valid = passable[sx0:sx1, sy0:sy1] & passable[
            sx0 + dx : sx1 + dx, sy0 + dy : sy1 + dy
        ]
        if not valid.any():
            continue
        u = idx_grid[sx0:sx1, sy0:sy1][valid]
        v = idx_grid[sx0 + dx : sx1 + dx, sy0 + dy : sy1 + dy][valid]
        w = (
            0.5
            * step_m
            * diag
            * (
                cost_field[sx0:sx1, sy0:sy1][valid]
                + cost_field[sx0 + dx : sx1 + dx, sy0 + dy : sy1 + dy][valid]
            )
        )
        rows.append(u)
        cols.append(v)
        weights.append(w)
    if not rows:
        return None
    graph = csr_matrix(
        (
            np.concatenate(weights),
            (np.concatenate(rows), np.concatenate(cols)),
        ),
        shape=(n_nodes, n_nodes),
    )
    src_nodes = [i * ny + j for i, j in sources_ij]
    dist_arr, preds = dijkstra(
        graph, directed=False, indices=src_nodes, return_predecessors=True
    )
    return dist_arr, preds


def _reconstruct_node_path(
    preds_row: NDArray[np.int32],
    src_ij: tuple[int, int],
    dst_ij: tuple[int, int],
    ny: int,
) -> list[tuple[int, int]] | None:
    src = src_ij[0] * ny + src_ij[1]
    dst = dst_ij[0] * ny + dst_ij[1]
    path: list[int] = []
    cur = dst
    while cur != src:
        if cur < 0:
            return None
        path.append(cur)
        cur = int(preds_row[cur])
    path.append(src)
    path.reverse()
    return [(p // ny, p % ny) for p in path]


def _shortest_path_coarse(
    passable: NDArray[np.bool_],
    cost_field: NDArray[np.float64],
    start_ij: tuple[int, int],
    goal_ij: tuple[int, int],
    step_m: float,
) -> list[tuple[int, int]] | None:
    solved = _all_pairs_coarse_paths(
        passable, cost_field, [start_ij], step_m
    )
    if solved is None:
        return None
    dist_arr, preds = solved
    ny = passable.shape[1]
    dst = goal_ij[0] * ny + goal_ij[1]
    if not np.isfinite(dist_arr[0, dst]):
        return None
    return _reconstruct_node_path(preds[0], start_ij, goal_ij, ny)


def _mask_corridor_mid(
    mask: NDArray[np.bool_],
    points_xy: list[XY],
    gx: NDArray[np.float64],
    gy: NDArray[np.float64],
    *,
    radius_m: float = 0.55,
) -> None:
    if len(points_xy) < 5:
        return
    lo = max(1, len(points_xy) // 6)
    hi = min(len(points_xy) - 1, (5 * len(points_xy)) // 6)
    r2 = radius_m * radius_m
    for px, py in points_xy[lo:hi]:
        ix_min = int(np.searchsorted(gx, px - radius_m, side="left"))
        ix_max = int(np.searchsorted(gx, px + radius_m, side="right"))
        iy_min = int(np.searchsorted(gy, py - radius_m, side="left"))
        iy_max = int(np.searchsorted(gy, py + radius_m, side="right"))
        if ix_min >= ix_max or iy_min >= iy_max:
            continue
        dx = gx[ix_min:ix_max, None] - px
        dy = gy[None, iy_min:iy_max] - py
        mask[ix_min:ix_max, iy_min:iy_max] &= (dx * dx + dy * dy) > r2


def _sample_polyline(
    points_xy: list[XY], ds: float = 0.02
) -> tuple[NDArray[np.float64], float]:
    total = 0.0
    samples: list[XY] = [points_xy[0]]
    for (x0, y0), (x1, y1) in zip(points_xy[:-1], points_xy[1:], strict=True):
        seg = hypot(x1 - x0, y1 - y0)
        total += seg
        steps = max(1, int(np.ceil(seg / ds)))
        for k in range(1, steps + 1):
            u = k / steps
            samples.append((x0 + (x1 - x0) * u, y0 + (y1 - y0) * u))
    return np.asarray(samples, dtype=np.float64), total


def _to_fine_idx(
    pts: NDArray[np.float64],
    origin: tuple[float, float, float],
    voxel_size: float,
    shape_xy: tuple[int, int],
) -> tuple[NDArray[np.intp], NDArray[np.intp]]:
    ix = np.clip(
        np.rint((pts[:, 0] - origin[0]) / voxel_size).astype(np.intp),
        0,
        shape_xy[0] - 1,
    )
    iy = np.clip(
        np.rint((pts[:, 1] - origin[1]) / voxel_size).astype(np.intp),
        0,
        shape_xy[1] - 1,
    )
    return ix, iy


def _measure_directional_clear(
    origin_xy: XY,
    direction_xy: XY,
    upright_free: NDArray[np.bool_],
    wall_dist_m: NDArray[np.float64],
    origin: tuple[float, float, float],
    voxel_size: float,
    *,
    max_dist_m: float = 1.20,
    min_wall_dist_m: float = 0.32,
) -> float:
    nx, ny = upright_free.shape
    step = voxel_size
    cleared = 0.0
    d = step
    while d <= max_dist_m + 1e-9:
        px = origin_xy[0] + direction_xy[0] * d
        py = origin_xy[1] + direction_xy[1] * d
        ix = int(round((px - origin[0]) / voxel_size))
        iy = int(round((py - origin[1]) / voxel_size))
        if not (0 <= ix < nx and 0 <= iy < ny):
            break
        if not upright_free[ix, iy] or wall_dist_m[ix, iy] < min_wall_dist_m:
            break
        cleared = d
        d += step
    return float(cleared)


def _measure_corridor_width(
    samples: NDArray[np.float64],
    indices: NDArray[np.intp],
    wall_occ: NDArray[np.bool_],
    origin: tuple[float, float, float],
    voxel_size: float,
    *,
    max_half_m: float = 1.60,
) -> float:
    nx, ny = wall_occ.shape
    min_width = inf
    for k in indices[:: max(1, len(indices) // 6)]:
        i0 = max(0, k - 3)
        i1 = min(len(samples) - 1, k + 3)
        tx, ty = samples[i1, 0] - samples[i0, 0], samples[i1, 1] - samples[i0, 1]
        tn = hypot(tx, ty)
        nx_dir, ny_dir = (0.0, 1.0) if tn < 1e-6 else (-ty / tn, tx / tn)
        span = 0.0
        for sign in (-1.0, 1.0):
            d = voxel_size
            clear_side = 0.0
            while d <= max_half_m + 1e-9:
                px = float(samples[k, 0]) + sign * nx_dir * d
                py = float(samples[k, 1]) + sign * ny_dir * d
                ix = int(round((px - origin[0]) / voxel_size))
                iy = int(round((py - origin[1]) / voxel_size))
                if not (0 <= ix < nx and 0 <= iy < ny) or wall_occ[ix, iy]:
                    break
                clear_side = d
                d += voxel_size
            span += clear_side
        min_width = min(min_width, span)
    return float(min_width)


def _lateral_offset(points_xy: list[XY], start_xy: XY, goal_xy: XY) -> float:
    dx, dy = goal_xy[0] - start_xy[0], goal_xy[1] - start_xy[1]
    denom = max(hypot(dx, dy), 1e-6)
    best = 0.0
    for px, py in points_xy:
        signed = (dx * (py - start_xy[1]) - dy * (px - start_xy[0])) / denom
        if abs(signed) > abs(best):
            best = signed
    return float(best)


def _build_candidate(
    *,
    name: str,
    pts_xy: list[XY],
    path_len: float,
    start_xy: XY,
    goal_xy: XY,
    origin: tuple[float, float, float],
    voxel_size: float,
    wall_occ: NDArray[np.bool_],
    bar_occ: NDArray[np.bool_],
    roof_occ: NDArray[np.bool_],
    upright_free: NDArray[np.bool_],
    wall_dist_m: NDArray[np.float64],
    any_dist_m: NDArray[np.float64],
    bar_top_m: NDArray[np.float64],
    roof_bottom_m: NDArray[np.float64],
    profile: ExpertCalibrationProfile,
) -> GeneratedRouteCandidate:
    samples, _ = _sample_polyline(pts_xy, ds=0.02)
    ix, iy = _to_fine_idx(samples, origin, voxel_size, wall_occ.shape)
    hits_bar = bar_occ[ix, iy]
    hits_roof = roof_occ[ix, iy]
    min_wall_clear = float(wall_dist_m[ix, iy].min())
    min_any_clear = float(any_dist_m[ix, iy].min())
    is_cat = bool(hits_bar.any() or hits_roof.any())
    chord_wall_clear = min(
        0.45 if is_cat else 0.58, max(min_wall_clear - 0.02, 0.32)
    )
    waypoints = _simplify_waypoints(
        pts_xy,
        start_xy,
        goal_xy,
        wall_dist_m=wall_dist_m,
        origin=origin,
        voxel_size=voxel_size,
        min_wall_dist=chord_wall_clear,
    )
    goal_ids = tuple(range(1, len(waypoints))) + (0,)

    if hits_bar.any() and not hits_roof.any():
        mode: PassageMode = "cross"
        # Group bar segments allowing at most 0.08 m discretization flicker.
        runs: list[tuple[int, int]] = []
        in_run = False
        run_start = 0
        gap = 0
        for k, flag in enumerate(hits_bar.tolist()):
            if flag:
                if not in_run:
                    in_run = True
                    run_start = k
                gap = 0
            elif in_run:
                gap += 1
                if gap > 4:
                    runs.append((run_start, k - gap))
                    in_run = False
        if in_run:
            runs.append((run_start, len(hits_bar) - gap - 1))
        bar_count = len(runs)
        max_bar_h = float(bar_top_m[ix[hits_bar], iy[hits_bar]].max())
        max_bar_t = max(
            float(
                np.linalg.norm(samples[b] - samples[a]) + voxel_size
            )
            for a, b in runs
        )
        bar_idx = np.flatnonzero(hits_bar)
        bar_width_m = _measure_corridor_width(
            samples, bar_idx, wall_occ, origin, voxel_size
        )
        first_a = runs[0][0]
        last_a, last_b = runs[-1]
        p_entry = (float(samples[first_a, 0]), float(samples[first_a, 1]))
        d_app = samples[max(first_a - 5, 0)] - samples[first_a]
        n_app = max(float(np.hypot(d_app[0], d_app[1])), 1e-6)
        app_clear = _measure_directional_clear(
            p_entry,
            (float(d_app[0] / n_app), float(d_app[1] / n_app)),
            upright_free,
            wall_dist_m,
            origin,
            voxel_size,
        )
        p_exit = (float(samples[last_b, 0]), float(samples[last_b, 1]))
        anchor_in = max(0, last_a - 2)
        d_ex = samples[last_b] - samples[anchor_in]
        n_ex = float(np.hypot(d_ex[0], d_ex[1]))
        if n_ex < 1e-6:
            d_ex = np.array([goal_xy[0] - p_exit[0], goal_xy[1] - p_exit[1]])
            n_ex = max(float(np.hypot(d_ex[0], d_ex[1])), 1e-6)
        u_ex = (float(d_ex[0] / n_ex), float(d_ex[1] / n_ex))
        exit_clear = _measure_directional_clear(
            p_exit,
            u_ex,
            upright_free,
            wall_dist_m,
            origin,
            voxel_size,
        )
        rate = profile.hurdle_rate(bar_count)
        rej = None
        if max_bar_h > profile.hurdle_max_height_m + 1e-6:
            rej = "bar_too_high"
        elif max_bar_t > profile.hurdle_max_thickness_m + 1e-6:
            rej = "bar_too_thick"
        elif app_clear < profile.hurdle_min_approach_clear_m:
            rej = "insufficient_approach_space"
        elif exit_clear < profile.hurdle_min_exit_clear_m:
            rej = "insufficient_exit_space"
        elif bar_width_m < profile.hurdle_min_corridor_width_m:
            rej = "narrow_hurdle_corridor"
        elif rate is None:
            rej = "too_many_bars"
        eff_rate = 0.25 if rate is None else rate
        cal = PassageCalibration(
            profile.trials,
            round(profile.trials * eff_rate),
            max(path_len / profile.hurdle_speed_m_s, 1e-3),
        )
        passage = Passage(name, "start", "goal", mode, goal_ids, rej is None, cal)
        return GeneratedRouteCandidate(
            name=name,
            mode=mode,
            expert="cat_traversal_v2",
            waypoints=waypoints,
            path_length_m=round(path_len, 3),
            min_clearance_m=round(min_wall_clear, 3),
            bar_count=bar_count,
            max_bar_height_m=round(max_bar_h, 3),
            min_roof_height_m=inf,
            approach_clear_m=round(app_clear, 3),
            exit_clear_m=round(exit_clear, 3),
            admissible=rej is None,
            rejection_reason=rej,
            passage=passage,
        )

    if hits_roof.any():
        mode = "duck"
        min_roof = float(roof_bottom_m[ix[hits_roof], iy[hits_roof]].min())
        roof_idx = np.flatnonzero(hits_roof)
        roof_width = _measure_corridor_width(
            samples, roof_idx, wall_occ, origin, voxel_size
        )
        first_r, last_r = int(roof_idx[0]), int(roof_idx[-1])
        p_in = (float(samples[first_r, 0]), float(samples[first_r, 1]))
        p_out = (float(samples[last_r, 0]), float(samples[last_r, 1]))
        d_in = samples[max(first_r - 5, 0)] - samples[first_r]
        n_in = max(float(np.hypot(d_in[0], d_in[1])), 1e-6)
        app_clear = _measure_directional_clear(
            p_in,
            (float(d_in[0] / n_in), float(d_in[1] / n_in)),
            upright_free,
            wall_dist_m,
            origin,
            voxel_size,
        )
        d_out = samples[min(last_r + 5, len(samples) - 1)] - samples[last_r]
        n_out = max(float(np.hypot(d_out[0], d_out[1])), 1e-6)
        exit_clear = _measure_directional_clear(
            p_out,
            (float(d_out[0] / n_out), float(d_out[1] / n_out)),
            upright_free,
            wall_dist_m,
            origin,
            voxel_size,
        )
        rej = None
        if min_roof < profile.roof_min_clearance_m - 1e-6:
            rej = "roof_below_12dof_limit"
        elif roof_width < profile.roof_min_corridor_width_m:
            rej = "narrow_roof_corridor"
        elif exit_clear < profile.roof_min_exit_clear_m:
            rej = "insufficient_exit_space"
        rate = (
            profile.roof_success_135
            if min_roof >= 1.35 - 1e-6
            else profile.roof_success_130
        )
        cal = PassageCalibration(
            profile.trials,
            round(profile.trials * rate),
            max(path_len / profile.roof_speed_m_s, 1e-3),
        )
        passage = Passage(name, "start", "goal", mode, goal_ids, rej is None, cal)
        return GeneratedRouteCandidate(
            name=name,
            mode=mode,
            expert="cat_traversal_v2",
            waypoints=waypoints,
            path_length_m=round(path_len, 3),
            min_clearance_m=round(min_wall_clear, 3),
            bar_count=0,
            max_bar_height_m=0.0,
            min_roof_height_m=round(min_roof, 3),
            approach_clear_m=round(app_clear, 3),
            exit_clear_m=round(exit_clear, 3),
            admissible=rej is None,
            rejection_reason=rej,
            passage=passage,
        )

    lat = _lateral_offset(pts_xy, start_xy, goal_xy)
    mode = "left" if lat > 0.45 else ("right" if lat < -0.45 else "walk")
    cal = PassageCalibration(
        profile.trials,
        round(profile.trials * profile.walk_success_rate),
        max(path_len / profile.walk_speed_m_s, 1e-3),
    )
    passage = Passage(name, "start", "goal", mode, goal_ids, True, cal)
    return GeneratedRouteCandidate(
        name=name,
        mode=mode,
        expert="unitree_walk",
        waypoints=waypoints,
        path_length_m=round(path_len, 3),
        min_clearance_m=round(min_any_clear, 3),
        bar_count=0,
        max_bar_height_m=0.0,
        min_roof_height_m=inf,
        approach_clear_m=round(path_len, 3),
        exit_clear_m=round(path_len, 3),
        admissible=True,
        rejection_reason=None,
        passage=passage,
    )


def plan_from_occupancy_grid(
    occupied: NDArray[np.bool_],
    *,
    origin: tuple[float, float, float],
    voxel_size: float,
    start_xy: XY,
    goal_xy: XY,
    profile: ExpertCalibrationProfile | None = None,
    min_success_rate: float = 0.75,
    failure_penalty_s: float = 5.0,
) -> GeneratedStaticPlan:
    """Discover walk/cross/duck candidates on a 3D occupancy grid and plan."""
    t0 = time.perf_counter()
    prof = profile or ExpertCalibrationProfile()
    nx, ny, nz = occupied.shape
    zs = origin[2] + np.arange(nz, dtype=np.float64) * voxel_size
    bar_band = (zs >= 0.02 - 1e-9) & (zs <= 0.14 + 1e-9)
    wall_band = (zs > 0.14 + 1e-9) & (zs < 1.05 - 1e-9)
    overhead_band = (zs >= 1.05 - 1e-9) & (zs <= 1.65 + 1e-9)

    wall_occ = occupied[:, :, wall_band].any(-1)
    bar_occ = occupied[:, :, bar_band].any(-1) & ~wall_occ
    roof_occ = occupied[:, :, overhead_band].any(-1) & ~wall_occ & ~bar_occ
    upright_free = ~wall_occ & ~bar_occ & ~roof_occ

    bar_z_vals = np.where(occupied[:, :, bar_band], zs[bar_band][None, None, :], 0.0)
    bar_top_m = bar_z_vals.max(-1)
    over_z_vals = np.where(
        occupied[:, :, overhead_band], zs[overhead_band][None, None, :], inf
    )
    roof_bottom_m = over_z_vals.min(-1)

    wall_dist_m = distance_transform_edt(~wall_occ) * voxel_size
    any_occ = wall_occ | bar_occ | roof_occ
    any_dist_m = distance_transform_edt(~any_occ) * voxel_size

    wall_occ_c = _pool_or_2x2(wall_occ)
    nx_c, ny_c = wall_occ_c.shape
    bar_occ_c = _pool_or_2x2(bar_occ) & ~wall_occ_c
    roof_occ_c = _pool_or_2x2(roof_occ) & ~wall_occ_c & ~bar_occ_c
    bar_center_c = bar_occ[: 2 * nx_c : 2, : 2 * ny_c : 2] & ~wall_occ_c
    roof_center_c = (
        roof_occ[: 2 * nx_c : 2, : 2 * ny_c : 2] & ~wall_occ_c & ~bar_occ_c
    )
    upright_c = ~wall_occ_c & ~bar_occ_c & ~roof_occ_c
    wall_dist_c = _pool_min_2x2(wall_dist_m)
    any_dist_c = _pool_min_2x2(any_dist_m)
    step_c = 2.0 * voxel_size
    gx = origin[0] + np.arange(nx_c, dtype=np.float64) * step_c
    gy = origin[1] + np.arange(ny_c, dtype=np.float64) * step_c
    start_ij = (
        int(np.clip(round((start_xy[0] - origin[0]) / step_c), 0, nx_c - 1)),
        int(np.clip(round((start_xy[1] - origin[1]) / step_c), 0, ny_c - 1)),
    )
    goal_ij = (
        int(np.clip(round((goal_xy[0] - origin[0]) / step_c), 0, nx_c - 1)),
        int(np.clip(round((goal_xy[1] - origin[1]) / step_c), 0, ny_c - 1)),
    )
    cost_field = 1.0 + 0.65 / np.maximum(any_dist_c, 0.25)

    candidates: list[GeneratedRouteCandidate] = []
    detour_mask = np.ones_like(upright_c, dtype=bool)
    wall_margin = max(prof.robot_radius_m, prof.upright_wall_margin_m)
    found_upright = upright_c & (wall_dist_c >= wall_margin)
    for k in range(2):
        search_mask = found_upright & detour_mask
        path_ij = _shortest_path_coarse(
            search_mask, cost_field, start_ij, goal_ij, step_c
        )
        if path_ij is None:
            break
        pts_xy = [(float(gx[i]), float(gy[j])) for i, j in path_ij]
        _, path_len = _sample_polyline(pts_xy, ds=0.04)
        cand = _build_candidate(
            name=f"upright_{k}",
            pts_xy=pts_xy,
            path_len=path_len,
            start_xy=start_xy,
            goal_xy=goal_xy,
            origin=origin,
            voxel_size=voxel_size,
            wall_occ=wall_occ,
            bar_occ=bar_occ,
            roof_occ=roof_occ,
            upright_free=upright_free,
            wall_dist_m=wall_dist_m,
            any_dist_m=any_dist_m,
            bar_top_m=bar_top_m,
            roof_bottom_m=roof_bottom_m,
            profile=prof,
        )
        candidates.append(cand)
        _mask_corridor_mid(detour_mask, pts_xy, gx, gy, radius_m=0.55)

    # Search hurdle and duck corridors via forced obstacle component traversal.
    detour_penalty = np.where(detour_mask, 1.0, 2.5)
    wall_cost = 1.0 + 0.65 / np.maximum(wall_dist_c, 0.25)
    for family, occ_c, center_c, base_mask, max_k in (
        (
            "cross",
            bar_occ_c,
            bar_center_c,
            (~wall_occ_c) & (~roof_occ_c) & (wall_dist_c >= 0.32),
            2,
        ),
        (
            "duck",
            roof_occ_c,
            roof_center_c,
            (~wall_occ_c) & (~bar_occ_c) & (wall_dist_c >= 0.52),
            2,
        ),
    ):
        fam_mask = base_mask.copy()
        fam_cost = wall_cost if family == "duck" else cost_field
        bias = np.where(occ_c, 0.5, 1.0) * fam_cost * detour_penalty
        for k in range(max_k):
            targets = center_c & fam_mask
            if not targets.any():
                targets = occ_c & fam_mask
            if not targets.any():
                break
            if family == "duck":
                max_w = float(wall_dist_c[targets].max())
                if max_w >= 0.65:
                    spine = targets & (wall_dist_c >= 0.85 * max_w)
                    if spine.any():
                        targets = spine
            solved = _all_pairs_coarse_paths(
                fam_mask, bias, [start_ij, goal_ij], step_c
            )
            if solved is None:
                break
            dist_sg, preds_sg = solved
            total_2way = (dist_sg[0] + dist_sg[1]).reshape(nx_c, ny_c)
            score = np.where(targets, total_2way, inf)
            best_flat = int(np.argmin(score))
            if not np.isfinite(score.flat[best_flat]):
                break
            mid_ij = (best_flat // ny_c, best_flat % ny_c)
            p1 = _reconstruct_node_path(preds_sg[0], start_ij, mid_ij, ny_c)
            p2 = _reconstruct_node_path(preds_sg[1], goal_ij, mid_ij, ny_c)
            if p1 is None or p2 is None:
                break
            path_ij = p1 + list(reversed(p2[:-1]))
            pts_xy = [(float(gx[i]), float(gy[j])) for i, j in path_ij]
            _, path_len = _sample_polyline(pts_xy, ds=0.04)
            cand = _build_candidate(
                name=f"{family}_{k}",
                pts_xy=pts_xy,
                path_len=path_len,
                start_xy=start_xy,
                goal_xy=goal_xy,
                origin=origin,
                voxel_size=voxel_size,
                wall_occ=wall_occ,
                bar_occ=bar_occ,
                roof_occ=roof_occ,
                upright_free=upright_free,
                wall_dist_m=wall_dist_m,
                any_dist_m=any_dist_m,
                bar_top_m=bar_top_m,
                roof_bottom_m=roof_bottom_m,
                profile=prof,
            )
            if cand.mode == family:
                candidates.append(cand)
            _mask_corridor_mid(fam_mask, pts_xy, gx, gy, radius_m=0.55)

    # Guarantee unique candidate names by suffixing mode when needed.
    passages = tuple(cand.passage for cand in candidates)
    static_plan = plan_static_route(
        passages,
        "start",
        "goal",
        min_success_rate=min_success_rate,
        min_trials=prof.trials,
        failure_penalty_s=failure_penalty_s,
    )
    selected = None
    if static_plan.route is not None:
        sel_name = static_plan.route[0].name
        selected = next(c for c in candidates if c.name == sel_name)
    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    return GeneratedStaticPlan(
        candidates=tuple(candidates),
        selected=selected,
        plan=static_plan,
        planning_ms=elapsed_ms,
    )


def select_geometric_shortest(
    generated: GeneratedStaticPlan,
) -> GeneratedRouteCandidate | None:
    """Baseline that ignores empirical limits and picks the shortest path."""
    if not generated.candidates:
        return None
    return min(generated.candidates, key=lambda cand: cand.path_length_m)


__all__ = [
    "ExpertCalibrationProfile",
    "GeneratedRouteCandidate",
    "GeneratedStaticPlan",
    "plan_from_occupancy_grid",
    "select_geometric_shortest",
]
