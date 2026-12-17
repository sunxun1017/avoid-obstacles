"""29-DoF AMP + GPU potential field task rewards without upright-posture conflict.

Unlike 12-DoF CAT SOURCE_SCALES (which penalize knee flexion and waist bending
via straight_knee / tracking_orientation / fixed chest_height), this module
delegates natural whole-body posture to the AMP discriminator and focuses task
rewards on field progress, multi-body SDF clearance, and actuation smoothness.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
from torch import Tensor

AMP_FIELD_TASK_SCALES: dict[str, float] = {
    "alive_bonus": 1.0,
    "root_field_progress": 3.0,
    "head_sdf_clearance": 1.5,
    "feet_sdf_clearance": 1.5,
    "hands_sdf_clearance": 0.5,
    "knees_sdf_clearance": 1.0,
    "shoulders_sdf_clearance": 1.0,
    "action_rate": -1e-2,
    "action_accel": -2e-3,
    "joint_torque": -1e-4,
    "joint_limits": -1.5,
    "collision_penalty": -5.0,
}


@dataclass(frozen=True)
class AmpFieldRewardInputs:
    """Batched task-reward inputs for 29-DoF AMP + potential-field training."""

    root_vel_w: Tensor  # [B, 3]
    root_field_dir_w: Tensor  # [B, 3] unit guidance vector from GPU field
    target_speed_m_s: Tensor  # [B]
    head_sdf_m: Tensor  # [B]
    feet_sdf_m: Tensor  # [B, 2]
    hands_sdf_m: Tensor  # [B, 2]
    knees_sdf_m: Tensor  # [B, 2]
    shoulders_sdf_m: Tensor  # [B, 2]
    joint_pos: Tensor  # [B, 29]
    soft_lower: Tensor  # [29]
    soft_upper: Tensor  # [29]
    torques: Tensor  # [B, 29]
    actions: Tensor  # [B, 29]
    last_actions: Tensor  # [B, 29]
    last_last_actions: Tensor  # [B, 29]
    obstacle_collision: Tensor  # [B] bool or float in {0, 1}


def _clearance_reward(sdf_m: Tensor, safe_margin_m: float) -> Tensor:
    """Smooth clearance score in (0, 1] saturating above safe_margin_m."""
    deficit = torch.clamp(safe_margin_m - sdf_m, min=0.0)
    score = torch.exp(-4.0 * deficit.square() / max(safe_margin_m**2, 1e-4))
    return score.mean(dim=-1) if score.ndim > 1 else score


def compute_amp_field_task_terms(x: AmpFieldRewardInputs) -> dict[str, Tensor]:
    """Compute individual 29-DoF task reward terms compatible with AMP style."""
    desired_vel = x.root_field_dir_w * x.target_speed_m_s.unsqueeze(-1)
    vel_err_sq = (x.root_vel_w[:, :2] - desired_vel[:, :2]).square().sum(dim=-1)
    root_field_progress = torch.exp(-vel_err_sq / 0.25)

    head_sdf_clearance = _clearance_reward(x.head_sdf_m, safe_margin_m=0.14)
    feet_sdf_clearance = _clearance_reward(x.feet_sdf_m, safe_margin_m=0.10)
    hands_sdf_clearance = _clearance_reward(x.hands_sdf_m, safe_margin_m=0.10)
    knees_sdf_clearance = _clearance_reward(x.knees_sdf_m, safe_margin_m=0.12)
    shoulders_sdf_clearance = _clearance_reward(
        x.shoulders_sdf_m, safe_margin_m=0.12
    )

    action_rate = (x.actions - x.last_actions).square().sum(dim=-1)
    action_accel = (
        (x.actions - 2.0 * x.last_actions + x.last_last_actions).square().sum(dim=-1)
    )
    joint_torque = x.torques.square().sum(dim=-1)

    below = torch.clamp(x.soft_lower - x.joint_pos, min=0.0)
    above = torch.clamp(x.joint_pos - x.soft_upper, min=0.0)
    joint_limits = (below + above).sum(dim=-1)

    collision_penalty = x.obstacle_collision.to(dtype=torch.float32)

    return {
        "alive_bonus": torch.ones_like(root_field_progress),
        "root_field_progress": root_field_progress,
        "head_sdf_clearance": head_sdf_clearance,
        "feet_sdf_clearance": feet_sdf_clearance,
        "hands_sdf_clearance": hands_sdf_clearance,
        "knees_sdf_clearance": knees_sdf_clearance,
        "shoulders_sdf_clearance": shoulders_sdf_clearance,
        "action_rate": action_rate,
        "action_accel": action_accel,
        "joint_torque": joint_torque,
        "joint_limits": joint_limits,
        "collision_penalty": collision_penalty,
    }


def aggregate_amp_field_task_reward(
    terms: dict[str, Tensor],
    scales: dict[str, float] = AMP_FIELD_TASK_SCALES,
    *,
    dt: float = 0.02,
) -> Tensor:
    """Aggregate weighted task reward terms per control step."""
    if set(terms) != set(scales) or not math.isfinite(dt) or dt <= 0.0:
        raise ValueError("AMP task reward terms/scales mismatch or invalid dt.")
    total = sum(
        torch.where(torch.isfinite(v), v, 0.0) * scales[k] for k, v in terms.items()
    )
    return (total * dt).clamp(0.0, 100.0)
