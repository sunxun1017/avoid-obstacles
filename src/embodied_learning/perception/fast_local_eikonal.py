"""Engineering-fair fast local Eikonal baseline and SLAM drift injector.

This pure-Torch module provides:
1. ``FastLocalEikonalField``: a rolling XY local-window (default 2.44 m)
   Eikonal field synchronized strictly to simulation time to isolate
   algorithmic performance from mjlab scheduling jitter.
2. ``SlamDriftInjector``: an apples-to-apples random-walk localization drift
   model corrupting world-frame mapping rays and single-step local odometry.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, fields, replace

import torch
from torch import Tensor

from embodied_learning.perception.cat_deployment import (
    build_cat_deployment_field,
    prepare_cat_occupancy,
)
from embodied_learning.perception.occupancy import OccupancyMapper
from embodied_learning.perception.online_field import (
    OnlineFieldQuery,
    default_field_sample,
)
from embodied_learning.perception.rays import RayMeasurements, validate_rays
from embodied_learning.perception.voxel_field import (
    FieldSample,
    VoxelPotentialField,
    sample_source_field,
)


@dataclass(frozen=True)
class SlamDriftConfig:
    """Random-walk localization drift rates per meter traveled."""

    pos_drift_per_m: float = 0.0
    yaw_drift_deg_per_m: float = 0.0
    seed: int = 0

    def __post_init__(self) -> None:
        if not math.isfinite(self.pos_drift_per_m) or self.pos_drift_per_m < 0.0:
            raise ValueError("pos_drift_per_m must be finite and >= 0.")
        if (
            not math.isfinite(self.yaw_drift_deg_per_m)
            or self.yaw_drift_deg_per_m < 0.0
        ):
            raise ValueError("yaw_drift_deg_per_m must be finite and >= 0.")


class SlamDriftInjector:
    """Consistent random-walk SLAM drift for world rays and 20 ms deltas."""

    def __init__(
        self,
        num_envs: int,
        device: str | torch.device,
        config: SlamDriftConfig | None = None,
    ) -> None:
        if num_envs < 1:
            raise ValueError("num_envs must be >= 1.")
        self.num_envs = num_envs
        self.device = torch.device(device)
        self.config = config or SlamDriftConfig()
        self._generator = torch.Generator(device=self.device)
        self._generator.manual_seed(self.config.seed)

        self.pos_offset_xy = torch.zeros(
            num_envs, 2, dtype=torch.float32, device=self.device
        )
        self.yaw_offset = torch.zeros(
            num_envs, dtype=torch.float32, device=self.device
        )
        self.last_step_dpos = torch.zeros_like(self.pos_offset_xy)
        self.last_step_dyaw = torch.zeros_like(self.yaw_offset)
        self._prev_pos_xy = torch.zeros_like(self.pos_offset_xy)
        self._has_prev = torch.zeros(num_envs, dtype=torch.bool, device=self.device)

    def reset(self, env_ids: Tensor | None = None) -> None:
        """Reset accumulated SLAM drift for selected environment slots."""
        if env_ids is None:
            self.pos_offset_xy.zero_()
            self.yaw_offset.zero_()
            self.last_step_dpos.zero_()
            self.last_step_dyaw.zero_()
            self._prev_pos_xy.zero_()
            self._has_prev.zero_()
            return
        if env_ids.numel() == 0:
            return
        self.pos_offset_xy[env_ids] = 0.0
        self.yaw_offset[env_ids] = 0.0
        self.last_step_dpos[env_ids] = 0.0
        self.last_step_dyaw[env_ids] = 0.0
        self._prev_pos_xy[env_ids] = 0.0
        self._has_prev[env_ids] = False

    @torch.no_grad()
    def step(self, true_pos_xy: Tensor) -> tuple[Tensor, Tensor]:
        """Advance drift proportionally to ``sqrt(distance_traveled)``."""
        if true_pos_xy.shape != (self.num_envs, 2):
            raise ValueError("true_pos_xy must have shape [B, 2].")
        pos_f = true_pos_xy.to(torch.float32)
        step_dist = torch.where(
            self._has_prev,
            (pos_f - self._prev_pos_xy).norm(dim=-1),
            torch.zeros(self.num_envs, dtype=torch.float32, device=self.device),
        )
        root_dist = torch.sqrt(step_dist.clamp_min(0.0))

        self.last_step_dpos.zero_()
        self.last_step_dyaw.zero_()
        if self.config.pos_drift_per_m > 0.0:
            noise_xy = torch.randn(
                self.pos_offset_xy.shape,
                dtype=torch.float32,
                device=self.device,
                generator=self._generator,
            )
            self.last_step_dpos = (
                noise_xy * (self.config.pos_drift_per_m * root_dist)[:, None]
            )
            self.pos_offset_xy += self.last_step_dpos

        if self.config.yaw_drift_deg_per_m > 0.0:
            yaw_rate = math.radians(self.config.yaw_drift_deg_per_m)
            noise_yaw = torch.randn(
                self.yaw_offset.shape,
                dtype=torch.float32,
                device=self.device,
                generator=self._generator,
            )
            self.last_step_dyaw = noise_yaw * (yaw_rate * root_dist)
            self.yaw_offset += self.last_step_dyaw

        self._prev_pos_xy.copy_(pos_f)
        self._has_prev.fill_(True)
        return self.pos_offset_xy.clone(), self.yaw_offset.clone()

    @torch.no_grad()
    def corrupt_rays(
        self,
        rays: RayMeasurements,
        *,
        robot_pos_xy: Tensor,
    ) -> RayMeasurements:
        """Apply accumulated XY/yaw SLAM drift to world-frame mapping rays."""
        validate_rays(rays)
        if robot_pos_xy.shape != (self.num_envs, 2):
            raise ValueError("robot_pos_xy must have shape [B, 2].")
        if (
            self.config.pos_drift_per_m == 0.0
            and self.config.yaw_drift_deg_per_m == 0.0
        ):
            return rays

        center = robot_pos_xy.to(torch.float32)[:, None, :]
        cos_y = torch.cos(self.yaw_offset)[:, None]
        sin_y = torch.sin(self.yaw_offset)[:, None]
        shift = self.pos_offset_xy[:, None, :]

        def _transform(points: Tensor) -> Tensor:
            out = points.clone()
            rel = out[..., :2] - center
            rx = cos_y * rel[..., 0] - sin_y * rel[..., 1]
            ry = sin_y * rel[..., 0] + cos_y * rel[..., 1]
            out[..., 0] = center[..., 0] + rx + shift[..., 0]
            out[..., 1] = center[..., 1] + ry + shift[..., 1]
            return out

        return RayMeasurements(
            origins=_transform(rays.origins),
            endpoints=_transform(rays.endpoints),
            valid_mask=rays.valid_mask,
            hit_mask=rays.hit_mask,
        )

    @torch.no_grad()
    def corrupt_step_delta(self, true_delta: Tensor) -> Tensor:
        """Apply only the latest single-step drift to local 20 ms deltas."""
        if true_delta.shape != (self.num_envs, 4):
            raise ValueError("true_delta must have shape [B, 4].")
        if (
            self.config.pos_drift_per_m == 0.0
            and self.config.yaw_drift_deg_per_m == 0.0
        ):
            return true_delta

        out = true_delta.clone().to(torch.float32)
        out[:, :2] = out[:, :2] + self.last_step_dpos
        dyaw = torch.atan2(out[:, 2], out[:, 3]) + self.last_step_dyaw
        out[:, 2] = torch.sin(dyaw)
        out[:, 3] = torch.cos(dyaw)
        return out


@dataclass(frozen=True)
class FastLocalEikonalConfig:
    """Configuration for the local rolling-window Eikonal baseline."""

    local_xy_cells: int = 61
    update_period: float = 0.1
    max_age: float = 0.3
    field_backend: str = "source"
    preprocess: bool = True
    foot_radius_m: float | None = 0.30
    source_interpolation: str = "xyz_weights_v1"
    goal_margin_cells: int = 3

    def __post_init__(self) -> None:
        if self.local_xy_cells < 15 or self.local_xy_cells % 2 == 0:
            raise ValueError("local_xy_cells must be an odd integer >= 15.")
        if not math.isfinite(self.update_period) or self.update_period <= 0.0:
            raise ValueError("update_period must be finite and positive.")
        if not math.isfinite(self.max_age) or self.max_age <= 0.0:
            raise ValueError("max_age must be finite and positive.")
        if self.field_backend not in ("source", "cuda"):
            raise ValueError("field_backend must be 'source' or 'cuda'.")
        if self.source_interpolation not in ("legacy_xz", "xyz_weights_v1"):
            raise ValueError("Unsupported source_interpolation.")
        if self.goal_margin_cells < 0 or (
            2 * self.goal_margin_cells >= self.local_xy_cells
        ):
            raise ValueError("goal_margin_cells exceeds local grid half-width.")


def project_goal_into_local_grid(
    occupied_local: Tensor,
    *,
    origin: tuple[float, float, float],
    voxel_size: float,
    robot_xyz: tuple[float, float, float],
    goal_xyz: tuple[float, float, float],
    margin_cells: int = 3,
) -> tuple[float, float, float]:
    """Project a global goal onto the free interior of a local XY window."""
    nx, ny, nz = occupied_local.shape
    ox, oy, oz = origin
    min_x = ox + margin_cells * voxel_size
    max_x = ox + (nx - 1 - margin_cells) * voxel_size
    min_y = oy + margin_cells * voxel_size
    max_y = oy + (ny - 1 - margin_cells) * voxel_size
    min_z = oz
    max_z = oz + (nz - 1) * voxel_size

    rx = min(max(robot_xyz[0], min_x), max_x)
    ry = min(max(robot_xyz[1], min_y), max_y)
    dx = goal_xyz[0] - rx
    dy = goal_xyz[1] - ry

    t_max = 1.0
    for val, delta, lo, hi in (
        (rx, dx, min_x, max_x),
        (ry, dy, min_y, max_y),
    ):
        if delta > 1e-9:
            t_max = min(t_max, (hi - val) / delta)
        elif delta < -1e-9:
            t_max = min(t_max, (lo - val) / delta)
    t_max = max(0.0, min(1.0, t_max))

    px = min(max(rx + t_max * dx, min_x), max_x)
    py = min(max(ry + t_max * dy, min_y), max_y)
    pz = min(max(goal_xyz[2], min_z), max_z)

    ix = min(max(round((px - ox) / voxel_size), 0), nx - 1)
    iy = min(max(round((py - oy) / voxel_size), 0), ny - 1)
    iz = min(max(round((pz - oz) / voxel_size), 0), nz - 1)
    if not bool(occupied_local[ix, iy, iz]):
        return (px, py, pz)

    best_pos: tuple[float, float, float] | None = None
    best_dist_sq = math.inf
    for radius in range(1, 7):
        x0 = max(margin_cells, ix - radius)
        x1 = min(nx - 1 - margin_cells, ix + radius)
        y0 = max(margin_cells, iy - radius)
        y1 = min(ny - 1 - margin_cells, iy + radius)
        z0 = max(0, iz - 1)
        z1 = min(nz - 1, iz + 1)
        for cx in range(x0, x1 + 1):
            for cy in range(y0, y1 + 1):
                for cz in range(z0, z1 + 1):
                    if bool(occupied_local[cx, cy, cz]):
                        continue
                    wx = ox + cx * voxel_size
                    wy = oy + cy * voxel_size
                    wz = oz + cz * voxel_size
                    d_sq = (wx - px) ** 2 + (wy - py) ** 2 + (wz - pz) ** 2
                    if d_sq < best_dist_sq:
                        best_dist_sq = d_sq
                        best_pos = (wx, wy, wz)
        if best_pos is not None:
            return best_pos
    return (px, py, pz)


@torch.no_grad()
def _reblend_guidance(
    field: VoxelPotentialField,
    goal: tuple[float, float, float],
    *,
    influence_radius: float,
) -> Tensor:
    """Reblend geodesic guidance near obstacles for foot clearance."""
    sdf = field.sdf
    bf = field.sdf_gradient
    bnorm = bf.norm(dim=-1, keepdim=True)
    unit = torch.where(bnorm > 1e-9, bf / bnorm.clamp_min(1e-9), 0.0)
    g = -field.geodesic_gradient
    tangent = g - (g * unit).sum(dim=-1, keepdim=True) * unit
    frac = (sdf.clamp_min(0.0) / (influence_radius + 1e-9)).clamp(0.0, 1.0)
    weight = (1.0 - frac * frac * (3.0 - 2.0 * frac))[..., None]
    mixed = torch.where(
        field.occupied[..., None], unit, (1.0 - weight) * g + weight * tangent
    )
    mag = mixed.norm(dim=-1, keepdim=True)
    direction = torch.where(mag > 1e-9, mixed / mag.clamp_min(1e-9), 0.0)

    x = (
        field.origin[0]
        + torch.arange(sdf.shape[0], device=sdf.device, dtype=torch.float32)
        * field.voxel_size
        - goal[0]
    )
    y = (
        field.origin[1]
        + torch.arange(sdf.shape[1], device=sdf.device, dtype=torch.float32)
        * field.voxel_size
        - goal[1]
    )
    xy = torch.sqrt(x[:, None, None] ** 2 + y[None, :, None] ** 2)
    speed = torch.where(xy > 0.3, 0.6, 0.6 * (xy / 0.3) ** 3).to(torch.float32)
    return direction * speed[..., None]


class FastLocalEikonalField:
    """Simulation-clock-locked local rolling-window Eikonal baseline."""

    def __init__(
        self,
        mapper: OccupancyMapper,
        *,
        config: FastLocalEikonalConfig | None = None,
    ) -> None:
        if mapper.dtype != torch.float32:
            raise ValueError("FastLocalEikonalField requires float32 mapping.")
        self.mapper = mapper
        self.config = config or FastLocalEikonalConfig()
        self.time = -math.inf
        self._builder = None

        n = mapper.num_envs
        device = mapper.device
        self._fields: list[VoxelPotentialField | None] = [None] * n
        self._foot_fields: list[VoxelPotentialField | None] = [None] * n
        self._local_known: list[Tensor | None] = [None] * n
        self._goals = torch.full((n, 3), torch.nan, device=device)
        self._last_capture = torch.full(
            (n,), -torch.inf, dtype=torch.float64, device=device
        )
        self._stamp = self._last_capture.clone()
        self.versions = torch.zeros(n, dtype=torch.long, device=device)
        self.build_counts = torch.zeros_like(self.versions)
        self.errors = ["No measurement."] * n

    def _ids(self, env_ids: Tensor | None) -> Tensor:
        if env_ids is None:
            return torch.arange(self.mapper.num_envs, device=self.mapper.device)
        if (
            env_ids.ndim != 1
            or env_ids.dtype != torch.long
            or env_ids.device != self.mapper.device
            or (env_ids < 0).any()
            or (env_ids >= self.mapper.num_envs).any()
            or env_ids.unique().numel() != env_ids.numel()
        ):
            raise ValueError("env_ids must be unique valid int64 slots.")
        return env_ids

    @torch.no_grad()
    def reset(self, env_ids: Tensor | None = None) -> None:
        """Reset selected episode maps without resetting the shared clock."""
        ids = self._ids(env_ids)
        self.mapper.reset(ids)
        self._goals[ids] = torch.nan
        self._last_capture[ids] = -torch.inf
        self._stamp[ids] = -torch.inf
        self.versions[ids] = 0
        self.build_counts[ids] = 0
        for idx in ids.tolist():
            self._fields[idx] = None
            self._foot_fields[idx] = None
            self._local_known[idx] = None
            self.errors[idx] = "No measurement."

    def _extract_local_window(
        self,
        global_occ: Tensor,
        global_known: Tensor,
        *,
        global_origin: tuple[float, float, float],
        robot_xy: tuple[float, float],
    ) -> tuple[Tensor, Tensor, tuple[float, float, float]]:
        nx, ny, nz = global_occ.shape
        l_cells = self.config.local_xy_cells
        half = l_cells // 2
        vs = self.mapper.voxel_size
        ox, oy, oz = global_origin

        cx = round((robot_xy[0] - ox) / vs)
        cy = round((robot_xy[1] - oy) / vs)
        sx = cx - half
        sy = cy - half

        local_occ = torch.zeros(
            (l_cells, l_cells, nz),
            dtype=torch.bool,
            device=global_occ.device,
        )
        local_known = torch.zeros_like(local_occ)

        gx0, gx1 = max(0, sx), min(nx, sx + l_cells)
        gy0, gy1 = max(0, sy), min(ny, sy + l_cells)
        if gx0 < gx1 and gy0 < gy1:
            lx0, lx1 = gx0 - sx, gx1 - sx
            ly0, ly1 = gy0 - sy, gy1 - sy
            local_occ[lx0:lx1, ly0:ly1, :] = global_occ[gx0:gx1, gy0:gy1, :]
            local_known[lx0:lx1, ly0:ly1, :] = global_known[gx0:gx1, gy0:gy1, :]

        local_origin = (ox + sx * vs, oy + sy * vs, oz)
        return local_occ, local_known, local_origin

    @torch.no_grad()
    def update(
        self,
        rays: RayMeasurements,
        goals: Tensor,
        robot_positions: Tensor,
        *,
        timestamp: float,
        capture_mask: Tensor | None = None,
    ) -> Tensor:
        """Fuse rays at simulation-clock cadence and rebuild local fields."""
        if not math.isfinite(timestamp) or timestamp < self.time:
            raise ValueError("timestamp must be finite and monotonic.")
        validate_rays(rays)
        if goals.shape != self._goals.shape or robot_positions.shape != (
            self.mapper.num_envs,
            3,
        ):
            raise ValueError("goals and robot_positions must have shape [B, 3].")

        goal_changed = (goals != self._goals).any(dim=-1)
        due = (
            timestamp - self._last_capture >= self.config.update_period - 1e-9
        ) | goal_changed
        if capture_mask is not None:
            if (
                capture_mask.shape != (self.mapper.num_envs,)
                or capture_mask.dtype != torch.bool
            ):
                raise ValueError("capture_mask must be boolean [B].")
            due = due & capture_mask

        self.time = timestamp
        if not due.any():
            return due

        filtered = RayMeasurements(
            rays.origins,
            rays.endpoints,
            rays.valid_mask & due[:, None],
            rays.hit_mask,
        )
        measured = self.mapper.update(filtered)
        self._last_capture[due] = timestamp

        selected = torch.nonzero(measured & due, as_tuple=True)[0]
        if selected.numel() == 0:
            return due

        snapshot = self.mapper.snapshot()
        vs = snapshot.voxel_size
        nz = self.mapper.shape[2]
        local_shape = (
            self.config.local_xy_cells,
            self.config.local_xy_cells,
            nz,
        )

        for idx in selected.tolist():
            self._goals[idx] = goals[idx]
            g_origin = tuple(snapshot.origin[idx].cpu().tolist())
            r_xyz = tuple(robot_positions[idx].cpu().tolist())
            g_xyz = tuple(goals[idx].cpu().tolist())
            local_occ, local_known, l_origin = self._extract_local_window(
                snapshot.occupied[idx],
                snapshot.known_mask[idx],
                global_origin=g_origin,
                robot_xy=(r_xyz[0], r_xyz[1]),
            )
            occ_proc = (
                prepare_cat_occupancy(local_occ[None])[0]
                if self.config.preprocess
                else local_occ
            )
            local_goal = project_goal_into_local_grid(
                occ_proc,
                origin=l_origin,
                voxel_size=vs,
                robot_xyz=(r_xyz[0], r_xyz[1], r_xyz[2]),
                goal_xyz=(g_xyz[0], g_xyz[1], g_xyz[2]),
                margin_cells=self.config.goal_margin_cells,
            )

            try:
                if self.config.field_backend == "cuda":
                    from embodied_learning.perception.cat_gpu import (
                        CudaCatFieldBuilder,
                    )

                    if self._builder is None:
                        self._builder = CudaCatFieldBuilder(
                            local_shape, self.mapper.device
                        )
                    candidate = self._builder.build(
                        occ_proc,
                        origin=l_origin,
                        voxel_size=vs,
                        goal=local_goal,
                    )
                else:
                    candidate = build_cat_deployment_field(
                        occ_proc,
                        origin=l_origin,
                        voxel_size=vs,
                        goal=local_goal,
                    )
                foot_candidate: VoxelPotentialField | None = None
                if self.config.foot_radius_m is not None:
                    foot_candidate = replace(
                        candidate,
                        guidance=_reblend_guidance(
                            candidate,
                            local_goal,
                            influence_radius=self.config.foot_radius_m,
                        ),
                    )
            except ValueError as error:
                self._fields[idx] = None
                self._foot_fields[idx] = None
                self.errors[idx] = str(error)
                continue

            self._fields[idx] = candidate
            self._foot_fields[idx] = foot_candidate
            self._local_known[idx] = local_known
            self._stamp[idx] = timestamp
            self.versions[idx] += 1
            self.build_counts[idx] += 1
            self.errors[idx] = ""

        return due

    @torch.no_grad()
    def sample(
        self,
        positions: Tensor,
        *,
        timestamp: float,
    ) -> OnlineFieldQuery:
        """Query local rolling Eikonal fields with freshness and coverage."""
        if not math.isfinite(timestamp) or timestamp < self.time:
            raise ValueError("timestamp must be finite and monotonic.")
        if (
            positions.ndim != 3
            or positions.shape[0] != self.mapper.num_envs
            or positions.shape[-1] != 3
            or positions.dtype != torch.float32
            or positions.device != self.mapper.device
        ):
            raise ValueError("positions must be float32 [B, K, 3].")

        result = default_field_sample(positions)
        observed = torch.zeros(
            positions.shape[:2], dtype=torch.bool, device=positions.device
        )
        age = timestamp - self._stamp
        correct_weights = self.config.source_interpolation == "xyz_weights_v1"

        for idx, field in enumerate(self._fields):
            if field is None or age[idx] > self.config.max_age:
                continue
            p = positions[idx : idx + 1]
            finite = torch.isfinite(p).all(-1)
            safe = torch.where(finite[..., None], p, 0.0)
            grid_idx = (safe - p.new_tensor(field.origin)) / field.voxel_size
            maximum = p.new_tensor(field.sdf.shape) - 1
            valid = finite & (grid_idx >= 0).all(-1) & (grid_idx <= maximum).all(-1)
            source = sample_source_field(
                field, safe, correct_weights=correct_weights
            )
            for item in fields(FieldSample):
                dst, src = getattr(result, item.name), getattr(source, item.name)
                mask = valid[..., None] if src.ndim == 3 else valid
                dst[idx : idx + 1] = torch.where(mask, src, dst[idx : idx + 1])
            foot_field = self._foot_fields[idx]
            if (
                foot_field is not None
                and self.config.foot_radius_m is not None
                and positions.shape[1] == 11
            ):
                foot_s = sample_source_field(
                    foot_field, safe[:, 3:5], correct_weights=correct_weights
                )
                foot_mask = valid[:, 3:5] & foot_s.guidance_valid
                result.guidance[idx : idx + 1, 3:5] = torch.where(
                    foot_mask[..., None],
                    foot_s.guidance,
                    result.guidance[idx : idx + 1, 3:5],
                )

            known_grid = self._local_known[idx]
            if known_grid is not None:
                base = torch.minimum(grid_idx.clamp_min(0), maximum - 1).long()[0]
                covered = valid[0].clone()
                for dx in (0, 1):
                    for dy in (0, 1):
                        for dz in (0, 1):
                            covered &= known_grid[
                                base[:, 0] + dx,
                                base[:, 1] + dy,
                                base[:, 2] + dz,
                            ]
                observed[idx] = covered

        return OnlineFieldQuery(result, observed, age.clone(), self.versions.clone())

    def query(
        self,
        positions: Tensor,
        *,
        timestamp: float,
    ) -> OnlineFieldQuery:
        """Alias for ``sample()`` preserving OnlineFieldMap parity."""
        return self.sample(positions, timestamp=timestamp)
