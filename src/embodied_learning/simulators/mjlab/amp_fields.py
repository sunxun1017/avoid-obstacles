"""Batched trilinear lookup for the common grid of joint AMP training scenes."""

from __future__ import annotations

import math

import torch
from torch import Tensor

from embodied_learning.tasks.field_assets import FieldBank


def project_foot_sites(positions: Tensor, ground_grid: Tensor) -> Tensor:
    """Return v6 field queries with shallow sole penetration mapped to z=0.

    G1 foot sites sit about 2 mm below the collision soles. Allow up to
    1 cm including contact compliance, only on grids starting at ground.
    Keep invalid points, deeper excursions and all other sites unchanged.
    """
    result = positions.clone()
    z = positions[:, 3:5, 2]
    contact = ground_grid[:, None] & (z >= -0.01) & (z < 0)
    result[:, 3:5, 2] = torch.where(contact, 0.0, z)
    return result


class BatchedAmpFields:
    """Stack only the field components used by the AMP environment."""

    def __init__(self, bank: FieldBank, foot_bank: FieldBank) -> None:
        if (
            not bank.fields
            or not bank.fields[0]
            or len(set(bank.num_goals)) != 1
            or bank.num_goals != foot_bank.num_goals
            or bank.scene_names != foot_bank.scene_names
            or bank.identity != foot_bank.identity
        ):
            raise ValueError("Expected aligned AMP scenes with equal goal counts.")
        fields = [f for goals in bank.fields for f in goals]
        feet = [f for goals in foot_bank.fields for f in goals]
        ref = fields[0]
        if any(
            f.origin != ref.origin
            or f.voxel_size != ref.voxel_size
            or f.sdf.shape != ref.sdf.shape
            or f.sdf.device != ref.sdf.device
            or f.sdf.dtype != ref.sdf.dtype
            for f in fields + feet
        ):
            raise ValueError("Batched AMP fields require a common voxel grid.")
        self.scenes = bank.num_scenes
        self.goals = bank.num_goals[0]
        self.origin = ref.sdf.new_tensor(ref.origin)
        self.spacing = ref.voxel_size
        self.maximum = ref.sdf.new_tensor(ref.sdf.shape) - 1
        self.last_cell = self.maximum.long() - 1
        self.tolerance = 8 * torch.finfo(ref.sdf.dtype).eps * self.maximum
        self.offsets = torch.tensor(
            [[x, y, z] for x in (0, 1) for y in (0, 1) for z in (0, 1)],
            device=ref.sdf.device,
        )
        self.upper = self.offsets.bool()
        self.sdf = torch.stack([f.sdf for f in fields])
        self.gradient = torch.stack([f.sdf_gradient for f in fields])
        self.known = torch.stack([f.known for f in fields])
        # The upper half is selected only for the two foot sites.
        self.guidance = torch.stack([f.guidance for f in fields + feet])
        self.valid = torch.stack(
            [f.known & (f.reachable | f.occupied) for f in fields + feet]
        )

    def sample(
        self, positions: Tensor, scene_ids: Tensor, goal_ids: Tensor
    ) -> tuple[Tensor, Tensor, Tensor]:
        """Query [B,K,3] local sites, replacing only guidance at sites 3 and 4."""
        if (
            positions.ndim != 3
            or positions.shape[-1] != 3
            or not len(positions)
            or positions.device != self.sdf.device
            or positions.dtype != self.sdf.dtype
        ):
            raise ValueError("Expected nonempty [B,K,3] with map dtype and device.")
        for ids in (scene_ids, goal_ids):
            if (
                ids.shape != (len(positions),)
                or ids.dtype != torch.int64
                or ids.device != positions.device
            ):
                raise ValueError("Expected matching int64 scene and goal IDs.")
        if (
            (scene_ids < 0)
            | (scene_ids >= self.scenes)
            | (goal_ids < 0)
            | (goal_ids >= self.goals)
        ).any():
            raise ValueError("Scene or goal ID outside the AMP field bank.")
        field = (scene_ids * self.goals + goal_ids)[:, None, None]
        guide = field.expand(-1, positions.shape[1], -1).clone()
        guide[:, 3:5] += len(self.sdf)

        # Match VoxelPotentialField.sample including the XYZ product order,
        # boundary tolerance and validity of all eight corners.
        index = (positions - self.origin) / self.spacing
        inside = (
            torch.isfinite(index).all(-1)
            & (index >= -self.tolerance).all(-1)
            & (index <= self.maximum + self.tolerance).all(-1)
        )
        index = torch.where(inside[..., None], index, 0.0).clamp_min(0)
        index = torch.minimum(index, self.maximum)
        base = torch.minimum(index.floor().long(), self.last_cell)
        fraction = (index - base)[..., None, :]
        weights = torch.where(self.upper, fraction, 1 - fraction).prod(-1)
        ix, iy, iz = (base[..., None, :] + self.offsets).unbind(-1)
        body = (field, ix, iy, iz)
        motion = (guide, ix, iy, iz)
        distance_valid = inside & self.known[body].all(-1)
        guidance_valid = inside & self.valid[motion].all(-1)

        values = self.sdf[body]
        finite = torch.where(torch.isfinite(values), values, 0.0)
        infinite = (torch.isposinf(values) & (weights > 0)).any(-1)
        sdf = torch.where(infinite, math.inf, (finite * weights).sum(-1))

        def vector(corners: Tensor, valid: Tensor) -> Tensor:
            # Vector grids are finite by construction in VoxelPotentialField.
            result = (corners * weights[..., None]).sum(-2)
            return torch.where(valid[..., None], result, 0.0)

        return (
            torch.where(distance_valid, sdf, 0.0),
            vector(self.gradient[body], distance_valid),
            vector(self.guidance[motion], guidance_valid),
        )
