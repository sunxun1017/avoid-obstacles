"""XY/yaw-invariant 29-DoF AMP observation feature extraction for Unitree G1."""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import Tensor

AMP_JOINT_DIM = 29
AMP_KEY_BODY_NAMES: tuple[str, ...] = (
    "left_ankle_roll_link",
    "right_ankle_roll_link",
    "left_wrist_yaw_link",
    "right_wrist_yaw_link",
    "torso_link",
)
AMP_FRAME_DIM = (
    AMP_JOINT_DIM + AMP_JOINT_DIM + 1 + 3 + 3 + 3 + 3 * len(AMP_KEY_BODY_NAMES)
)
AMP_TRANSITION_DIM = 2 * AMP_FRAME_DIM
AMP_CATEGORIES: tuple[str, ...] = (
    "low_obstacle",
    "irregular",
    "overhead",
    "dodge",
    "locomotion",
    "stand",
)
AMP_CONTACT_TYPES: tuple[str, ...] = ("bipedal", "hand_contact")


@dataclass(frozen=True)
class AmpFeatureSpec:
    """Frozen schema contract shared by offline motion clips and online env."""

    version: str = "g1_amp_29dof_v1"
    fps: float = 50.0
    joint_dim: int = AMP_JOINT_DIM
    key_body_names: tuple[str, ...] = AMP_KEY_BODY_NAMES
    frame_dim: int = AMP_FRAME_DIM
    transition_dim: int = AMP_TRANSITION_DIM


def quat_normalize_wxyz(quat: Tensor, eps: float = 1e-8) -> Tensor:
    """Normalize wxyz quaternions along the last dimension."""
    return quat / quat.norm(dim=-1, keepdim=True).clamp_min(eps)


def quat_conjugate_wxyz(quat: Tensor) -> Tensor:
    """Return conjugate (inverse for unit quaternions) in wxyz convention."""
    return torch.cat([quat[..., :1], -quat[..., 1:]], dim=-1)


def quat_rotate_wxyz(quat: Tensor, vec: Tensor) -> Tensor:
    """Rotate 3D vector(s) `vec` by unit quaternion(s) `quat` (wxyz)."""
    q = quat_normalize_wxyz(quat)
    w = q[..., :1]
    xyz = q[..., 1:]
    t = 2.0 * torch.cross(xyz, vec, dim=-1)
    return vec + w * t + torch.cross(xyz, t, dim=-1)


def quat_rotate_inverse_wxyz(quat: Tensor, vec: Tensor) -> Tensor:
    """Rotate 3D vector(s) `vec` from world frame into body frame (wxyz)."""
    return quat_rotate_wxyz(quat_conjugate_wxyz(quat), vec)


def extract_amp_observation(
    *,
    joint_pos: Tensor,
    joint_vel: Tensor,
    root_pos_w: Tensor,
    root_quat_wxyz: Tensor,
    root_lin_vel_w: Tensor,
    root_ang_vel_w: Tensor,
    key_body_pos_w: Tensor,
) -> Tensor:
    """Build 83-dim XY/yaw-invariant AMP frame features in root body frame.

    All inputs share leading batch dimensions `...`:
      - joint_pos: [..., 29] (CAT_JOINT_NAMES order)
      - joint_vel: [..., 29]
      - root_pos_w: [..., 3]
      - root_quat_wxyz: [..., 4]
      - root_lin_vel_w: [..., 3]
      - root_ang_vel_w: [..., 3]
      - key_body_pos_w: [..., 5, 3] (AMP_KEY_BODY_NAMES order)
    """
    if joint_pos.shape[-1] != AMP_JOINT_DIM or joint_vel.shape[-1] != AMP_JOINT_DIM:
        raise ValueError(f"Expected {AMP_JOINT_DIM}-DoF joint_pos and joint_vel.")
    if key_body_pos_w.shape[-2:] != (len(AMP_KEY_BODY_NAMES), 3):
        raise ValueError(
            f"Expected key_body_pos_w[..., {len(AMP_KEY_BODY_NAMES)}, 3]."
        )

    quat = quat_normalize_wxyz(root_quat_wxyz)
    gravity_w = torch.zeros_like(root_pos_w)
    gravity_w[..., 2] = -1.0
    projected_gravity_b = quat_rotate_inverse_wxyz(quat, gravity_w)
    root_lin_vel_b = quat_rotate_inverse_wxyz(quat, root_lin_vel_w)
    root_ang_vel_b = quat_rotate_inverse_wxyz(quat, root_ang_vel_w)

    rel_key_pos_w = key_body_pos_w - root_pos_w.unsqueeze(-2)
    quat_expanded = quat.unsqueeze(-2).expand(*rel_key_pos_w.shape[:-1], 4)
    key_body_pos_b = quat_rotate_inverse_wxyz(quat_expanded, rel_key_pos_w)
    key_body_flat = key_body_pos_b.reshape(*root_pos_w.shape[:-1], -1)

    root_height = root_pos_w[..., 2:3]
    obs = torch.cat(
        [
            joint_pos,
            joint_vel,
            root_height,
            projected_gravity_b,
            root_lin_vel_b,
            root_ang_vel_b,
            key_body_flat,
        ],
        dim=-1,
    )
    if obs.shape[-1] != AMP_FRAME_DIM:
        raise RuntimeError(f"Unexpected AMP frame dim: {obs.shape[-1]}.")
    return obs
