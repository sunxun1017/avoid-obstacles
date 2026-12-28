"""Sagittal reflection for 175-D CAT obs, 83-D AMP frames and 29-D G1 joints."""

from __future__ import annotations

from functools import lru_cache

import torch
from torch import Tensor

# CAT order is legs, waist, then arms. Pitch axes preserve their signs;
# roll and yaw are axial vectors and change sign across the XZ plane.
_JOINT_ORDER = (*range(6, 12), *range(6), 12, 13, 14, *range(22, 29), *range(15, 22))
_JOINT_SIGN = (1, -1, -1, 1, 1, -1) * 2 + (-1, -1, 1) + (1, -1, -1, 1, -1, 1, -1) * 2
_SITE_ORDER = (0, 1, 2, 4, 3, 6, 5, 8, 7, 10, 9)
_AMP_KEY_BODY_ORDER = (1, 0, 3, 2, 4)
_VECTOR_SIGN = (1, -1, 1)


@lru_cache(maxsize=32)
def _indices(
    size: int, device: torch.device, dtype: torch.dtype
) -> tuple[Tensor, Tensor]:
    """Cache per-device maps to avoid host transfers inside PPO updates."""
    if size == 29:
        order = list(_JOINT_ORDER)
        sign = list(_JOINT_SIGN)
    elif size == 83:
        # AMP layout: q (29), dq (29), root_z (1), proj_grav (3), lin_vel (3),
        # ang_vel (3, axial), and 5 key-body positions in root frame (15).
        order = []
        sign = []
        for offset in (0, 29):
            order.extend(offset + i for i in _JOINT_ORDER)
            sign.extend(_JOINT_SIGN)
        order.extend(range(58, 68))
        sign.extend([1, *_VECTOR_SIGN, *_VECTOR_SIGN, -1, 1, -1])
        for body in _AMP_KEY_BODY_ORDER:
            order.extend(68 + body * 3 + axis for axis in range(3))
            sign.extend(_VECTOR_SIGN)
    else:
        # Root angular velocity is axial; projected gravity is polar.
        order = list(range(6))
        sign = [-1, 1, -1, *_VECTOR_SIGN]
        for offset in (6, 35, 64):
            order.extend(offset + i for i in _JOINT_ORDER)
            sign.extend(_JOINT_SIGN)
        # Guidance and SDF gradients are polar vectors at the body sites.
        for offset in (93, 126):
            for site in _SITE_ORDER:
                order.extend(offset + site * 3 + axis for axis in range(3))
                sign.extend(_VECTOR_SIGN)
        order.extend(159 + i for i in _SITE_ORDER)
        sign.extend([1] * 11)
        # Direction to goal, speed, and distance.
        order.extend(range(170, 175))
        sign.extend((*_VECTOR_SIGN, 1, 1))
    # A cache first populated by inference must remain usable in autograd.
    with torch.inference_mode(False):
        return (
            torch.tensor(order, device=device, dtype=torch.long),
            torch.tensor(sign, device=device, dtype=dtype),
        )


def _reflect(x: Tensor, size: int) -> Tensor:
    if x.ndim == 0 or x.shape[-1] != size:
        raise ValueError(f"Expected {size} features in the last dimension.")
    order, sign = _indices(size, x.device, x.dtype)
    return x.index_select(-1, order) * sign


def mirror_joints(x: Tensor) -> Tensor:
    """Reflect CAT-ordered G1 joint positions, velocities or actions."""
    return _reflect(x, 29)


def mirror_obs(x: Tensor) -> Tensor:
    """Reflect a compact G1 policy observation before normalization."""
    return _reflect(x, 175)


def mirror_amp_obs(x: Tensor) -> Tensor:
    """Reflect an 83-D G1 AMP observation frame across the sagittal plane."""
    return _reflect(x, 83)


def symmetrize_joint_scale(x: Tensor) -> Tensor:
    """Average left/right pairs of an unsigned 29-D joint vector (e.g. log_std)."""
    if x.ndim == 0 or x.shape[-1] != 29:
        raise ValueError("Expected 29 features in the last dimension.")
    order, _ = _indices(29, x.device, x.dtype)
    return 0.5 * (x + x.index_select(-1, order))
