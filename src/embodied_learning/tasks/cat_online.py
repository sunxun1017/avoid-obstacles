"""CAT task adapter over independent measured maps; contains no simulator code."""

import math
import time
from dataclasses import fields, replace

import torch
from torch import Tensor

from embodied_learning.perception.occupancy import OccupancyMapper
from embodied_learning.perception.online_field import (
    OnlineFieldMap,
    default_field_sample,
)
from embodied_learning.perception.rays import RayMeasurements
from embodied_learning.perception.voxel_field import (
    FieldSample,
    VoxelPotentialField,
    sample_source_field,
)


@torch.no_grad()
def rebuild_guidance_gpu(
    field: VoxelPotentialField,
    goal: Tensor,
    *,
    influence_radius: float,
) -> Tensor:
    """Reblend voxel GF near obstacles in pure Torch, matching foot guidance."""
    if not math.isfinite(influence_radius) or influence_radius <= 0:
        raise ValueError("Guidance radius must be positive and finite.")
    sdf = field.sdf
    bf = field.sdf_gradient
    bnorm = bf.norm(dim=-1, keepdim=True)
    unit = torch.where(bnorm > 1e-9, bf / bnorm.clamp_min(1e-9), 0.0)
    g = -field.geodesic_gradient
    tangent = g - (g * unit).sum(dim=-1, keepdim=True) * unit
    fraction = (sdf.clamp_min(0.0) / (influence_radius + 1e-9)).clamp(0.0, 1.0)
    weight = (1.0 - fraction * fraction * (3.0 - 2.0 * fraction))[..., None]
    mixed = torch.where(
        field.occupied[..., None], unit, (1.0 - weight) * g + weight * tangent
    )
    magnitude = mixed.norm(dim=-1, keepdim=True)
    direction = torch.where(
        magnitude > 1e-9, mixed / magnitude.clamp_min(1e-9), 0.0
    )
    goal_t = goal.to(device=sdf.device, dtype=torch.float32)
    x = (
        field.origin[0]
        + torch.arange(sdf.shape[0], device=sdf.device, dtype=torch.float32)
        * field.voxel_size
        - goal_t[0]
    )
    y = (
        field.origin[1]
        + torch.arange(sdf.shape[1], device=sdf.device, dtype=torch.float32)
        * field.voxel_size
        - goal_t[1]
    )
    xy = torch.sqrt(x[:, None, None] ** 2 + y[None, :, None] ** 2)
    speed = torch.where(xy > 0.3, 0.6, 0.6 * (xy / 0.3) ** 3).to(torch.float32)
    return direction * speed[..., None]


class CatOnlineFields:
    """FieldBank-compatible inference adapter, with no offline cache identity."""

    deployment = True
    cache_identity = None
    source_profile = {"version": "cat_source_v1"}

    def __init__(
        self,
        manifest,
        *,
        num_envs,
        device,
        update_period=0.1,
        max_age=0.3,
        execution="sync",
        field_backend="source",
        mapping_backend="torch",
        max_rays=4096,
        double_buffer_goal_switch=False,
        foot_radius_m=None,
        source_interpolation="legacy_xz",
    ):
        if execution not in ("sync", "async"):
            raise ValueError("execution must be sync or async.")
        if field_backend == "cuda" and torch.device(device).type != "cuda":
            raise ValueError("CUDA fields require a CUDA device.")
        if foot_radius_m is not None and (
            not math.isfinite(foot_radius_m) or foot_radius_m <= 0
        ):
            raise ValueError("foot_radius_m must be positive and finite.")
        if source_interpolation not in ("legacy_xz", "xyz_weights_v1"):
            raise ValueError(
                "source_interpolation must be legacy_xz or xyz_weights_v1."
            )
        self.execution = execution
        self.foot_radius_m = foot_radius_m
        self.source_interpolation = source_interpolation
        first = manifest.scenes[0]
        if any(
            s.shape != first.shape
            or s.voxel_size != first.voxel_size
            or s.origin != first.origin
            for s in manifest.scenes
        ):
            raise ValueError(
                "Online scene batches require one grid origin/shape/resolution."
            )
        if first.voxel_size != 0.04:
            raise ValueError("CAT deployment morphology requires 0.04 m voxels.")
        self.manifest = manifest
        self.identity = manifest.identity
        online_type = OnlineFieldMap
        extra = {
            "double_buffer_goal_switch": double_buffer_goal_switch,
            "source_interpolation": source_interpolation,
        }
        if execution == "async":
            from embodied_learning.perception.async_field import AsyncFieldMap

            online_type = AsyncFieldMap
            extra["max_rays"] = max_rays
        self.online = online_type(
            OccupancyMapper(
                num_envs=num_envs,
                shape=first.shape,
                voxel_size=first.voxel_size,
                origin=first.origin,
                device=device,
                backend=mapping_backend,
            ),
            update_period=update_period,
            max_age=max_age,
            field_backend=field_backend,
            **extra,
        )
        self.timestamp = 0.0
        self.last_query = None
        self.last_update_seconds = 0.0
        self.ray_counts = torch.zeros(num_envs, dtype=torch.long, device=device)
        self.query_available = torch.zeros(num_envs, dtype=torch.bool, device=device)
        self._foot_cache: list[
            tuple[int, Tensor, VoxelPotentialField] | None
        ] = [None] * num_envs

    def start(self):
        if self.execution == "async":
            self.online.start()

    def close(self):
        if self.execution == "async":
            self.online.close()

    def reset(self, env_ids, scene_ids):
        self.online.reset(env_ids)
        self.ray_counts[env_ids] = 0
        self.query_available[env_ids] = False
        for i in env_ids.tolist():
            self._foot_cache[i] = None

    def latest_occupancy(self, slot: int = 0):
        """Return (raw_occupied, known_mask) from live online mapping."""
        return self.online.latest_occupancy(slot)

    def update(self, rays, goals, *, timestamp, env_origins, capture_mask=None):
        """Convert world rays; an explicit capture mask owns scan admission.

        The simulator already schedules acquisition. Reapplying map cadence can
        discard fresh scans after a rejected mailbox submission or partial reset.
        Callers without a capture mask retain the map's original admission policy.
        """
        started = time.perf_counter()
        valid = rays.valid_mask
        if capture_mask is None:
            due = self.online.due(timestamp, goals)
        else:
            if (
                capture_mask.shape != valid.shape[:1]
                or capture_mask.dtype != torch.bool
                or capture_mask.device != valid.device
            ):
                raise ValueError("capture_mask must be boolean [B] on ray device.")
            due = capture_mask
            valid = valid & capture_mask[:, None]
        local = RayMeasurements(
            rays.origins - env_origins[:, None],
            rays.endpoints - env_origins[:, None],
            valid,
            rays.hit_mask,
        )
        accepted = self.online.update(
            local, goals, timestamp=timestamp, apply_cadence=capture_mask is None
        )
        if accepted is not False:
            self.ray_counts[due] = rays.valid_mask.sum(-1)[due]
        self.timestamp = timestamp
        self.last_update_seconds = time.perf_counter() - started

    def sample_source(self, positions, scene_ids, goal_ids):
        self.last_query = self.online.sample(positions, timestamp=self.timestamp)
        sample = self.last_query.sample
        guidance = sample.guidance
        if self.foot_radius_m is not None and positions.shape[1] == 11:
            guidance = guidance.clone()
            for i, field in enumerate(self.online._fields):
                if (
                    field is None
                    or float(self.last_query.age[i]) > self.online.max_age
                ):
                    continue
                goal = self.online._goals[i]
                if not torch.isfinite(goal).all():
                    continue
                cached = self._foot_cache[i]
                if (
                    cached is None
                    or cached[0] != id(field)
                    or not torch.equal(cached[1], goal)
                ):
                    foot_g = rebuild_guidance_gpu(
                        field, goal, influence_radius=self.foot_radius_m
                    )
                    foot_field = replace(field, guidance=foot_g)
                    self._foot_cache[i] = (id(field), goal.clone(), foot_field)
                else:
                    foot_field = cached[2]
                feet_pos = positions[i : i + 1, 3:5]
                safe = torch.where(
                    torch.isfinite(feet_pos).all(-1)[..., None], feet_pos, 0.0
                )
                foot_s = sample_source_field(
                    foot_field,
                    safe,
                    correct_weights=(
                        self.source_interpolation == "xyz_weights_v1"
                    ),
                )
                guidance[i : i + 1, 3:5] = torch.where(
                    foot_s.guidance_valid[..., None],
                    foot_s.guidance,
                    guidance[i : i + 1, 3:5],
                )
            sample = replace(sample, guidance=guidance)
        # A body partly outside the field must not keep a previous moving command.
        usable = sample.guidance_valid.all(-1)
        default = default_field_sample(positions)
        return FieldSample(
            **{
                f.name: torch.where(
                    usable.reshape(-1, *([1] * (getattr(sample, f.name).ndim - 1))),
                    getattr(sample, f.name),
                    getattr(default, f.name),
                )
                for f in fields(FieldSample)
            }
        )

    def diagnostics(self):
        measured, occupied = self.online.map_counts()
        return dict(
            execution=self.execution,
            field_backend=self.online.field_backend,
            mapping_backend=self.online.mapper.backend,
            versions=self.online.versions.cpu().tolist(),
            build_counts=self.online.build_counts.cpu().tolist(),
            valid_rays=self.ray_counts.cpu().tolist(),
            measured_voxels=measured,
            occupied_voxels=occupied,
            last_update_seconds=self.last_update_seconds,
            field_available=self.query_available.cpu().tolist(),
            field_age_seconds=(
                self.last_query.age.cpu().tolist()
                if self.last_query is not None
                else None
            ),
            errors=list(self.online.errors),
            worker=self.online.diagnostics() if self.execution == "async" else None,
        )
