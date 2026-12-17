"""Pure-Torch local sensor encoding and ego-frame geometry helpers.

This module converts simulator-independent LiDAR ranges, depth frames, and
short-horizon odometry updates into normalized ego-centric tensors for the
recurrent field world model without importing any simulator package.
"""

from __future__ import annotations

import math

import torch
from torch import Tensor


def _validate_positive_finite(value: float, name: str) -> None:
    if not math.isfinite(value) or value <= 0.0:
        raise ValueError(f"{name} must be finite and positive.")


def _rotate_xy_to_frame(xy: Tensor, yaw: Tensor) -> Tensor:
    """Rotate world-frame 2D vectors into the frame with heading ``yaw``."""
    cos_y = torch.cos(yaw)
    sin_y = torch.sin(yaw)
    local_x = cos_y * xy[..., 0] + sin_y * xy[..., 1]
    local_y = -sin_y * xy[..., 0] + cos_y * xy[..., 1]
    return torch.stack((local_x, local_y), dim=-1)


def _randn_like(
    tensor: Tensor,
    generator: torch.Generator | None,
) -> Tensor:
    if generator is None:
        return torch.randn_like(tensor)
    return torch.randn(
        tensor.shape,
        dtype=tensor.dtype,
        device=tensor.device,
        generator=generator,
    )


def _rand_like(
    tensor: Tensor,
    generator: torch.Generator | None,
) -> Tensor:
    if generator is None:
        return torch.rand_like(tensor)
    return torch.rand(
        tensor.shape,
        dtype=tensor.dtype,
        device=tensor.device,
        generator=generator,
    )


def encode_lidar_range_image(
    distances: Tensor,
    *,
    self_hits: Tensor,
    ground_hits: Tensor,
    max_range: float,
    elevation_count: int = 32,
    azimuth_count: int = 128,
) -> Tensor:
    """Encode spherical LiDAR distances into a 2-channel ``[B, 2, E, A]`` image.

    Channel 0 stores normalized obstacle range ``clip(d / max_range, 0, 1)``
    with ``1.0`` elsewhere. Channel 1 stores ``+1.0`` for obstacle hits,
    ``0.0`` for confirmed free or ground-cleared rays, and ``-1.0`` for
    self-occluded or non-finite returns.

    Args:
        distances: Metric beam distances of shape ``[B, E * A]`` or
            ``[B, E, A]``. Finite negative values mark confirmed no-return rays.
        self_hits: Boolean mask matching ``distances`` for robot self hits.
        ground_hits: Boolean mask matching ``distances`` for support ground.
        max_range: Maximum valid sensor range in meters.
        elevation_count: Number of vertical elevation rings ``E``.
        azimuth_count: Number of horizontal azimuth bins ``A``.

    Returns:
        Float32 tensor of shape ``[B, 2, E, A]``.

    Raises:
        ValueError: If tensor shapes, dtypes, or configuration are invalid.
    """
    _validate_positive_finite(max_range, "max_range")
    if elevation_count < 2 or azimuth_count < 2:
        raise ValueError("Sensor counts must be >= 2.")
    if distances.ndim == 2:
        if distances.shape[1] != elevation_count * azimuth_count:
            raise ValueError("Flat LiDAR distances must match E * A.")
        expected_shape = distances.shape
        d_grid = distances.reshape(-1, elevation_count, azimuth_count)
    elif distances.ndim == 3:
        if distances.shape[1:] != (elevation_count, azimuth_count):
            raise ValueError("3D LiDAR distances must have shape [B, E, A].")
        expected_shape = distances.shape
        d_grid = distances
    else:
        raise ValueError("distances must have shape [B, E * A] or [B, E, A].")

    if self_hits.shape != expected_shape or ground_hits.shape != expected_shape:
        raise ValueError("self_hits and ground_hits must match distances shape.")
    if self_hits.dtype != torch.bool or ground_hits.dtype != torch.bool:
        raise ValueError("self_hits and ground_hits must be boolean tensors.")

    d_float = d_grid.to(torch.float32)
    self_grid = self_hits.reshape_as(d_float)
    ground_grid = ground_hits.reshape_as(d_float)

    finite = torch.isfinite(d_float)
    obstacle_hit = (
        finite
        & (d_float >= 0.0)
        & (d_float <= max_range)
        & ~self_grid
        & ~ground_grid
    )
    confirmed_free = finite & ~self_grid & ~obstacle_hit

    safe_dist = torch.where(obstacle_hit, d_float / max_range, 1.0).clamp(0.0, 1.0)
    mask = torch.where(
        obstacle_hit,
        1.0,
        torch.where(confirmed_free, 0.0, -1.0),
    )
    return torch.stack((safe_dist, mask), dim=1).to(torch.float32)


def encode_depth_image(
    depth: Tensor,
    *,
    valid_mask: Tensor | None = None,
    max_range: float = 5.0,
) -> Tensor:
    """Encode depth frames ``[B, H, W]`` into a 2-channel tensor.

    Args:
        depth: Metric depth images of shape ``[B, H, W]``.
        valid_mask: Optional boolean mask of valid pixels matching ``depth``.
        max_range: Maximum valid sensor range in meters.

    Returns:
        Float32 tensor of shape ``[B, 2, H, W]`` with normalized depth and
        tri-state validity mask (``+1.0`` hit, ``0.0`` far, ``-1.0`` invalid).

    Raises:
        ValueError: If shapes, mask dtype, or ``max_range`` are invalid.
    """
    _validate_positive_finite(max_range, "max_range")
    if depth.ndim != 3:
        raise ValueError("depth must have shape [B, H, W].")
    d_float = depth.to(torch.float32)
    finite = torch.isfinite(d_float)
    if valid_mask is not None:
        if valid_mask.shape != depth.shape or valid_mask.dtype != torch.bool:
            raise ValueError("valid_mask must be boolean with shape [B, H, W].")
        finite = finite & valid_mask

    valid_pos = finite & (d_float > 0.0)
    obstacle_hit = valid_pos & (d_float <= max_range)
    confirmed_free = valid_pos & (d_float > max_range)

    norm_depth = torch.where(obstacle_hit, d_float / max_range, 1.0).clamp(0.0, 1.0)
    mask = torch.where(
        obstacle_hit,
        1.0,
        torch.where(confirmed_free, 0.0, -1.0),
    )
    return torch.stack((norm_depth, mask), dim=1).to(torch.float32)


def apply_sensor_noise(
    image: Tensor,
    *,
    range_noise_std: float = 0.0,
    dropout_prob: float = 0.0,
    generator: torch.Generator | None = None,
) -> Tensor:
    """Inject normalized range noise and random pixel dropouts into ``[B, 2, H, W]``.

    Args:
        image: Encoded 2-channel sensor tensor of shape ``[B, 2, H, W]``.
        range_noise_std: Gaussian std added to normalized obstacle ranges.
        dropout_prob: Independent probability of dropping a pixel to invalid.
        generator: Optional PyTorch random generator.

    Returns:
        Noisy clone of ``image`` with identical shape and float32 dtype.

    Raises:
        ValueError: If tensor rank/channels or noise parameters are invalid.
    """
    if image.ndim != 4 or image.shape[1] != 2:
        raise ValueError("image must have shape [B, 2, H, W].")
    if range_noise_std < 0.0 or not (0.0 <= dropout_prob <= 1.0):
        raise ValueError("Invalid range_noise_std or dropout_prob.")

    out = image.clone().to(torch.float32)
    ch0, ch1 = out[:, 0], out[:, 1]
    hits = ch1 > 0.5
    if range_noise_std > 0.0:
        noise = _randn_like(ch0, generator) * range_noise_std
        ch0 = torch.where(hits, (ch0 + noise).clamp(0.0, 1.0), ch0)
    if dropout_prob > 0.0:
        dropped = _rand_like(ch0, generator) < dropout_prob
        ch0 = torch.where(dropped, 1.0, ch0)
        ch1 = torch.where(dropped, -1.0, ch1)
    return torch.stack((ch0, ch1), dim=1)


def compute_local_step_delta(
    prev_pos_xy: Tensor,
    prev_yaw: Tensor,
    curr_pos_xy: Tensor,
    curr_yaw: Tensor,
    *,
    scale_noise_std: float = 0.0,
    pos_noise_std: float = 0.0,
    yaw_noise_std: float = 0.0,
    generator: torch.Generator | None = None,
) -> Tensor:
    """Compute ego-frame 20 ms step delta ``[dx, dy, sin(dyaw), cos(dyaw)]``.

    Args:
        prev_pos_xy: Previous base XY positions of shape ``[B, 2]``.
        prev_yaw: Previous base yaw angles in radians of shape ``[B]``.
        curr_pos_xy: Current base XY positions of shape ``[B, 2]``.
        curr_yaw: Current base yaw angles in radians of shape ``[B]``.
        scale_noise_std: Optional multiplicative odometry scale noise std.
        pos_noise_std: Optional additive XY step noise std in meters.
        yaw_noise_std: Optional additive yaw step noise std in radians.
        generator: Optional PyTorch random generator.

    Returns:
        Float32 tensor of shape ``[B, 4]``.

    Raises:
        ValueError: If input shapes do not match ``[B, 2]`` and ``[B]``.
    """
    if (
        prev_pos_xy.ndim != 2
        or prev_pos_xy.shape[1] != 2
        or curr_pos_xy.shape != prev_pos_xy.shape
    ):
        raise ValueError("prev_pos_xy and curr_pos_xy must have shape [B, 2].")
    batch = prev_pos_xy.shape[0]
    if prev_yaw.shape != (batch,) or curr_yaw.shape != (batch,):
        raise ValueError("prev_yaw and curr_yaw must have shape [B].")

    delta_world = (curr_pos_xy - prev_pos_xy).to(torch.float32)
    local_xy = _rotate_xy_to_frame(delta_world, prev_yaw.to(torch.float32))
    dyaw = (curr_yaw - prev_yaw).to(torch.float32)
    dyaw = torch.atan2(torch.sin(dyaw), torch.cos(dyaw))

    if scale_noise_std > 0.0:
        scale = 1.0 + _randn_like(local_xy[:, :1], generator) * scale_noise_std
        local_xy = local_xy * scale.clamp(0.5, 1.5)
    if pos_noise_std > 0.0:
        local_xy = local_xy + _randn_like(local_xy, generator) * pos_noise_std
    if yaw_noise_std > 0.0:
        dyaw = dyaw + _randn_like(dyaw, generator) * yaw_noise_std

    return torch.cat(
        (local_xy, torch.sin(dyaw)[:, None], torch.cos(dyaw)[:, None]),
        dim=-1,
    )


def compute_local_goal_features(
    root_pos_xy: Tensor,
    root_yaw: Tensor,
    goal_xy: Tensor,
    *,
    max_dist: float = 5.0,
) -> Tensor:
    """Compute clipped ego-frame local subgoal features ``[dx, dy, dist]``.

    Args:
        root_pos_xy: Current base XY positions of shape ``[B, 2]``.
        root_yaw: Current base yaw angles in radians of shape ``[B]``.
        goal_xy: Target subgoal XY positions of shape ``[B, 2]``.
        max_dist: Clipping horizon in meters.

    Returns:
        Float32 tensor of shape ``[B, 3]``.

    Raises:
        ValueError: If shapes or ``max_dist`` are invalid.
    """
    _validate_positive_finite(max_dist, "max_dist")
    if (
        root_pos_xy.ndim != 2
        or root_pos_xy.shape[1] != 2
        or goal_xy.shape != root_pos_xy.shape
    ):
        raise ValueError("root_pos_xy and goal_xy must have shape [B, 2].")
    if root_yaw.shape != (root_pos_xy.shape[0],):
        raise ValueError("root_yaw must have shape [B].")

    delta_world = (goal_xy - root_pos_xy).to(torch.float32)
    local_xy = _rotate_xy_to_frame(delta_world, root_yaw.to(torch.float32))
    dist = local_xy.norm(dim=-1, keepdim=True).clamp(0.0, max_dist)
    clipped_xy = local_xy.clamp(-max_dist, max_dist)
    return torch.cat((clipped_xy, dist), dim=-1)
