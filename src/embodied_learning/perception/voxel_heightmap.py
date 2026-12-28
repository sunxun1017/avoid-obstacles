"""Pure-PyTorch 2D voxel heightmap extraction and foot guidance rebuilding."""

from __future__ import annotations

import math

import torch
from torch import Tensor

from embodied_learning.data.field_scenes import FieldScene
from embodied_learning.perception.voxel_field import VoxelPotentialField

GROUND_DX: tuple[float, ...] = (
    -0.20,
    -0.10,
    0.00,
    0.10,
    0.20,
    0.30,
    0.40,
    0.50,
    0.60,
    0.70,
    0.80,
    0.90,
    1.00,
)
GROUND_DY: tuple[float, ...] = (-0.30, -0.15, 0.00, 0.15, 0.30)
GROUND_HEIGHTMAP_DIM: int = len(GROUND_DX) * len(GROUND_DY)

CEIL_DX: tuple[float, ...] = (-0.20, 0.00, 0.20, 0.40, 0.60, 0.80, 1.00)
CEIL_DY: tuple[float, ...] = (-0.25, 0.00, 0.25)
CEIL_HEIGHTMAP_DIM: int = len(CEIL_DX) * len(CEIL_DY)

FOOT_AHEAD_DX: tuple[float, ...] = (-0.14, -0.06, 0.00, 0.06, 0.12, 0.18, 0.24)


def rebuild_voxel_foot_guidance(
    field: VoxelPotentialField, *, foot_radius_m: float = 0.35
) -> Tensor:
    """Reblend voxel guidance with a larger tangent radius for foot swing."""
    if not math.isfinite(foot_radius_m) or foot_radius_m <= 0.0:
        raise ValueError("foot_radius_m must be finite and positive.")

    normal = torch.where(
        torch.isfinite(field.sdf_gradient),
        field.sdf_gradient,
        torch.zeros_like(field.sdf_gradient),
    )
    unit_normal = normal / normal.norm(dim=-1, keepdim=True).clamp_min(1e-9)
    geo_grad = torch.where(
        torch.isfinite(field.geodesic_gradient),
        field.geodesic_gradient,
        torch.zeros_like(field.geodesic_gradient),
    )
    attraction = -geo_grad
    tangent = (
        attraction
        - (attraction * unit_normal).sum(dim=-1, keepdim=True) * unit_normal
    )
    sdf_safe = torch.where(
        torch.isfinite(field.sdf), field.sdf, torch.full_like(field.sdf, 1e6)
    )
    t = (sdf_safe.clamp_min(0.0) / foot_radius_m).clamp(0.0, 1.0)
    weight = (1.0 - t * t * (3.0 - 2.0 * t)).unsqueeze(-1)
    mixed = (1.0 - weight) * attraction + weight * tangent
    occ_known = field.occupied & field.known
    mixed = torch.where(occ_known.unsqueeze(-1), unit_normal, mixed)
    mixed = torch.where(field.known.unsqueeze(-1), mixed, torch.zeros_like(mixed))
    direction = mixed / mixed.norm(dim=-1, keepdim=True).clamp_min(1e-9)
    orig_speed = field.guidance.norm(dim=-1, keepdim=True)
    return (direction * orig_speed).to(dtype=torch.float32)


def _grid_offsets(
    dx_vals: tuple[float, ...], dy_vals: tuple[float, ...], device: torch.device
) -> Tensor:
    xs = torch.tensor(dx_vals, dtype=torch.float32, device=device)
    ys = torch.tensor(dy_vals, dtype=torch.float32, device=device)
    gx, gy = torch.meshgrid(xs, ys, indexing="ij")
    return torch.stack((gx, gy), dim=-1).reshape(-1, 2)


def _box_heightmaps(
    scene: FieldScene, device: torch.device, cutoff: float, open_ceiling: float
) -> tuple[Tensor, Tensor]:
    """Rasterize physical top and bottom elevations without rounding z to voxels."""
    nx, ny = scene.shape[:2]
    x = scene.origin[0] + torch.arange(nx, device=device) * scene.voxel_size
    y = scene.origin[1] + torch.arange(ny, device=device) * scene.voxel_size
    ground = torch.zeros((nx, ny), device=device)
    ceiling = torch.full_like(ground, open_ceiling)
    for box in scene.boxes:
        cx, cy, cz = box.center
        hx, hy, hz = box.half_size
        dx = x[:, None] - cx
        dy = y[None, :] - cy
        if box.yaw != 0.0:
            cos_y, sin_y = math.cos(box.yaw), math.sin(box.yaw)
            lx = cos_y * dx + sin_y * dy
            ly = -sin_y * dx + cos_y * dy
        else:
            lx, ly = dx, dy
        if box.roll != 0.0:
            cos_r, sin_r = math.cos(box.roll), math.sin(box.roll)
            hy_eff = hy * abs(cos_r) + hz * abs(sin_r)
            inside = (lx.abs() <= hx + 1e-6) & (ly.abs() <= hy_eff + 1e-6)
            slope_z = ly * math.tan(box.roll)
            dz = hz / max(abs(cos_r), 1e-3)
            bottom_grid = (cz + slope_z - dz).clamp_min(0.0)
            top_grid = (cz + slope_z + dz).clamp_min(0.0)
            low_mask = inside & (bottom_grid <= cutoff)
            high_mask = inside & (top_grid > cutoff)
            ground = torch.where(
                low_mask, torch.maximum(ground, top_grid.clamp_max(0.65)), ground
            )
            ceiling = torch.where(
                high_mask,
                torch.minimum(ceiling, bottom_grid.clamp_min(cutoff)),
                ceiling,
            )
        else:
            inside = (lx.abs() <= hx + 1e-6) & (ly.abs() <= hy + 1e-6)
            bottom, top = cz - hz, cz + hz
            if bottom <= cutoff:
                ground = torch.where(
                    inside, ground.clamp_min(min(top, 0.65)), ground
                )
            if top > cutoff:
                ceiling = torch.where(
                    inside, ceiling.clamp_max(max(bottom, cutoff)), ceiling
                )
    return ground, ceiling


class VoxelHeightmapBank:
    """Use physical elevations for known boxes, or voxel estimates by default."""

    def __init__(
        self,
        fields: tuple[VoxelPotentialField, ...],
        *,
        device: str | torch.device = "cpu",
        scenes: tuple[FieldScene, ...] | None = None,
        low_z_cutoff_m: float = 0.60,
        open_ceiling_m: float = 2.0,
        batched: bool = False,
    ) -> None:
        if not fields:
            raise ValueError("VoxelHeightmapBank requires at least one field.")
        if scenes is not None and len(scenes) != len(fields):
            raise ValueError("Expected exactly one scene per heightmap field.")
        self.device = torch.device(device)
        self.ground_grids: list[Tensor] = []
        self.ceil_grids: list[Tensor] = []
        self.origins_xy: list[tuple[float, float]] = []
        self.voxel_sizes: list[float] = []

        for i, field in enumerate(fields):
            vs = float(field.voxel_size)
            ox, oy, oz = (float(c) for c in field.origin)
            self.origins_xy.append((ox, oy))
            self.voxel_sizes.append(vs)
            if scenes is not None:
                scene = scenes[i]
                if (
                    scene.origin != (ox, oy, oz)
                    or scene.shape != tuple(field.occupied.shape)
                    or scene.voxel_size != vs
                ):
                    raise ValueError(f"Heightmap geometry mismatch for {scene.id}.")
                ground_h, ceil_h = _box_heightmaps(
                    scene, self.device, low_z_cutoff_m, open_ceiling_m
                )
                self.ground_grids.append(ground_h)
                self.ceil_grids.append(ceil_h)
                continue
            occ = field.occupied.to(device=self.device, dtype=torch.bool)
            nz = occ.shape[2]
            z_coords = (
                oz + torch.arange(nz, device=self.device, dtype=torch.float32) * vs
            )
            z_grid = z_coords.view(1, 1, nz).expand_as(occ)

            low_occ = occ & (z_grid <= low_z_cutoff_m)
            low_vals = torch.where(low_occ, z_grid, torch.full_like(z_grid, -1e6))
            has_low = low_occ.any(dim=-1)
            ground_h = torch.where(
                has_low,
                (low_vals.amax(dim=-1) + 0.5 * vs).clamp(0.0, 0.65),
                torch.zeros_like(low_vals[..., 0]),
            )

            ceil_occ = occ & (z_grid > low_z_cutoff_m)
            ceil_vals = torch.where(ceil_occ, z_grid, torch.full_like(z_grid, 1e6))
            has_ceil = ceil_occ.any(dim=-1)
            ceil_h = torch.where(
                has_ceil,
                (ceil_vals.amin(dim=-1) - 0.5 * vs).clamp(
                    low_z_cutoff_m, open_ceiling_m
                ),
                torch.full_like(ceil_vals[..., 0], open_ceiling_m),
            )

            self.ground_grids.append(ground_h.contiguous())
            self.ceil_grids.append(ceil_h.contiguous())

        # Joint training uses the same grid for all layouts. Gather each row
        # directly, avoiding a GPU synchronization per scene and per query.
        self.batched = batched
        if batched:
            if len(set(self.origins_xy)) != 1 or len(set(self.voxel_sizes)) != 1:
                raise ValueError("Batched height queries need one XY grid.")
            self.ground_stack = torch.stack(self.ground_grids)
            self.ceil_stack = torch.stack(self.ceil_grids)

        self.ground_offsets = _grid_offsets(GROUND_DX, GROUND_DY, self.device)
        self.ceil_offsets = _grid_offsets(CEIL_DX, CEIL_DY, self.device)
        self.foot_ahead_dx = torch.tensor(
            FOOT_AHEAD_DX, dtype=torch.float32, device=self.device
        )

    @property
    def num_scenes(self) -> int:
        return len(self.ground_grids)

    def _sample_2d(
        self, grids: list[Tensor], points_xy: Tensor, scene_ids: Tensor
    ) -> Tensor:
        if self.batched:
            stack = (
                self.ground_stack if grids is self.ground_grids else self.ceil_stack
            )
            return self._bilinear(stack, points_xy, 0, scene_ids[:, None])
        batch, num_pts, _ = points_xy.shape
        out = torch.zeros((batch, num_pts), dtype=torch.float32, device=self.device)
        for scene_id, grid in enumerate(grids):
            sel = torch.nonzero(scene_ids == scene_id, as_tuple=True)[0]
            if sel.numel():
                out[sel] = self._bilinear(
                    grid.unsqueeze(0), points_xy[sel], scene_id, 0
                )
        return out

    def _bilinear(
        self, grids: Tensor, pts: Tensor, grid_id: int, rows: Tensor | int
    ) -> Tensor:
        ox, oy = self.origins_xy[grid_id]
        vs = self.voxel_sizes[grid_id]
        nx, ny = grids.shape[-2:]
        ix = ((pts[..., 0] - ox) / vs).clamp(0.0, nx - 1.0001)
        iy = ((pts[..., 1] - oy) / vs).clamp(0.0, ny - 1.0001)
        x0 = ix.long()
        y0 = iy.long()
        x1 = (x0 + 1).clamp_max(nx - 1)
        y1 = (y0 + 1).clamp_max(ny - 1)
        fx = ix - x0.to(ix.dtype)
        fy = iy - y0.to(iy.dtype)
        return (
            grids[rows, x0, y0] * (1.0 - fx) * (1.0 - fy)
            + grids[rows, x1, y0] * fx * (1.0 - fy)
            + grids[rows, x0, y1] * (1.0 - fx) * fy
            + grids[rows, x1, y1] * fx * fy
        )

    def _unit_heading(self, heading_xy: Tensor) -> Tensor:
        norm = heading_xy.norm(dim=-1, keepdim=True).clamp_min(1e-6)
        return heading_xy / norm

    def _local_to_world(
        self, origin_xy: Tensor, heading_xy: Tensor, offsets: Tensor
    ) -> Tensor:
        h = self._unit_heading(heading_xy)
        hx = h[:, 0:1]
        hy = h[:, 1:2]
        dx = offsets[:, 0].unsqueeze(0)
        dy = offsets[:, 1].unsqueeze(0)
        wx = origin_xy[:, 0:1] + dx * hx - dy * hy
        wy = origin_xy[:, 1:2] + dx * hy + dy * hx
        return torch.stack((wx, wy), dim=-1)

    def sample_local_maps(
        self, root_xy: Tensor, heading_xy: Tensor, scene_ids: Tensor
    ) -> tuple[Tensor, Tensor]:
        """Sample yaw-aligned local ground [B, 65] and ceiling [B, 21] maps."""
        g_pts = self._local_to_world(root_xy, heading_xy, self.ground_offsets)
        c_pts = self._local_to_world(root_xy, heading_xy, self.ceil_offsets)
        ground_h = self._sample_2d(self.ground_grids, g_pts, scene_ids)
        ceil_h = self._sample_2d(self.ceil_grids, c_pts, scene_ids)
        return ground_h, ceil_h

    def sample_foot_obstacle_height(
        self, feet_xy: Tensor, heading_xy: Tensor, scene_ids: Tensor
    ) -> tuple[Tensor, Tensor]:
        """Sample ground height under each foot and max height ahead of it."""
        foot_under_h = self._sample_2d(self.ground_grids, feet_xy, scene_ids)
        h = self._unit_heading(heading_xy)
        # [B, 1, 6, 2]
        delta = self.foot_ahead_dx.view(1, 1, -1, 1) * h.view(-1, 1, 1, 2)
        ahead_pts = feet_xy.unsqueeze(2) + delta
        batch, n_feet, n_ahead, _ = ahead_pts.shape
        sampled = self._sample_2d(
            self.ground_grids,
            ahead_pts.reshape(batch, n_feet * n_ahead, 2),
            scene_ids,
        )
        foot_ahead_max_h = sampled.reshape(batch, n_feet, n_ahead).amax(dim=-1)
        return foot_under_h, foot_ahead_max_h
