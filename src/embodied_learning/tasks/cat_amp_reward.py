"""Minimalist AMP + GPU potential-field task rewards (Peng et al. 2021 style).

Zero free rewards for standing still: posture and gait style are driven by the
AMP discriminator, while task reward provides only directional field progress
and sparse collision/near-intrusion penalties on the same [0, 1] scale as AMP.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
from torch import Tensor

AMP_FIELD_TASK_SCALES: dict[str, float] = {
    "field_forward_vel": 0.50,
    "field_vel_track": 0.25,
    "heading_align": 0.15,
    "open_upright_waist": 0.12,
    "step_over_lift": 0.25,
    "near_intrusion": -0.45,
    "collision_penalty": -1.50,
    "action_rate": -0.025,
    "action_accel": -0.006,
    "joint_torque": -2e-5,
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
    root_heading_xy_w: Tensor | None = None  # [B, 2] unit forward XY vector
    feet_z_w: Tensor | None = None  # [B, 2] left/right foot heights above ground


def compute_amp_field_task_terms(x: AmpFieldRewardInputs) -> dict[str, Tensor]:
    """Compute minimalist [0, 1]-scaled field progress and intrusion terms."""
    dir_xy = x.root_field_dir_w[:, :2]
    dir_norm = dir_xy.norm(dim=-1, keepdim=True).clamp_min(1e-6)
    unit_dir_xy = dir_xy / dir_norm
    v_xy = x.root_vel_w[:, :2]
    speed_target = x.target_speed_m_s.clamp_min(0.1)

    # Zero when standing still; +1.0 when moving along field at target speed.
    proj_speed = (v_xy * unit_dir_xy).sum(dim=-1)
    field_forward_vel = (proj_speed / speed_target).clamp(0.0, 1.2)

    desired_vel_xy = unit_dir_xy * speed_target.unsqueeze(-1)
    vel_err_sq = (v_xy - desired_vel_xy).square().sum(dim=-1)
    # Subtract standing baseline so standing still gets ~0 instead of free credit.
    raw_track = torch.exp(-vel_err_sq / 0.15)
    stand_base = torch.exp(-speed_target.square() / 0.15)
    field_vel_track = (
        (raw_track - stand_base) / (1.0 - stand_base).clamp_min(1e-3)
    ).clamp(0.0, 1.0)

    # Heading alignment gated by forward motion (strictly 0 when standing still).
    moving_gate = (proj_speed / 0.25).clamp(0.0, 1.0)
    if x.root_heading_xy_w is not None:
        h_xy = x.root_heading_xy_w
        h_unit = h_xy / h_xy.norm(dim=-1, keepdim=True).clamp_min(1e-6)
        cos_err = (h_unit * unit_dir_xy).sum(dim=-1).clamp(-1.0, 1.0)
        yaw_err = torch.acos(cos_err)
        heading_align = torch.exp(-yaw_err.square() / 0.15) * moving_gate
    else:
        heading_align = torch.zeros_like(field_forward_vel)

    # Open-space upright waist recovery (0 under low roofs and when standing still).
    open_head_mask = (x.head_sdf_m > 0.35).to(dtype=torch.float32)
    waist_pitch = x.joint_pos[:, 14]
    open_upright_waist = (
        torch.exp(-waist_pitch.square() / 0.08) * open_head_mask * moving_gate
    )

    # Swing-foot lift reward strictly near ground obstacles/steps (0 in open space).
    if x.feet_z_w is not None:
        min_foot_sdf = x.feet_sdf_m.min(dim=-1).values
        near_low_obs = ((x.head_sdf_m > 0.40) & (min_foot_sdf < 0.22)).to(
            dtype=torch.float32
        )
        max_foot_z = x.feet_z_w.max(dim=-1).values
        step_over_lift = (
            ((max_foot_z - 0.06) / 0.18).clamp(0.0, 1.0) * near_low_obs * moving_gate
        )
    else:
        step_over_lift = torch.zeros_like(field_forward_vel)

    # Strictly 0 in open space; activates when head/knees < 6 cm or feet < 10 cm.
    head_knee_intrusion = (
        torch.clamp(
            0.06 - torch.minimum(x.head_sdf_m, x.knees_sdf_m.min(dim=-1).values),
            min=0.0,
        )
        / 0.06
    )
    foot_intrusion = (
        torch.clamp(0.10 - x.feet_sdf_m.min(dim=-1).values, min=0.0) / 0.10
    )
    near_intrusion = torch.maximum(head_knee_intrusion, foot_intrusion)
    collision_penalty = x.obstacle_collision.to(dtype=torch.float32)
    action_rate = (x.actions - x.last_actions).square().mean(dim=-1)
    action_accel = (
        (x.actions - 2.0 * x.last_actions + x.last_last_actions)
        .square()
        .mean(dim=-1)
    )
    joint_torque = x.torques.square().mean(dim=-1)

    return {
        "field_forward_vel": field_forward_vel,
        "field_vel_track": field_vel_track,
        "heading_align": heading_align,
        "open_upright_waist": open_upright_waist,
        "step_over_lift": step_over_lift,
        "near_intrusion": near_intrusion,
        "collision_penalty": collision_penalty,
        "action_rate": action_rate,
        "action_accel": action_accel,
        "joint_torque": joint_torque,
    }


def aggregate_amp_field_task_reward(
    terms: dict[str, Tensor],
    scales: dict[str, float] = AMP_FIELD_TASK_SCALES,
    *,
    dt: float = 0.02,
) -> Tensor:
    """Aggregate minimalist task reward on the same [0, 1] scale as AMP style."""
    if set(terms) != set(scales) or not math.isfinite(dt) or dt <= 0.0:
        raise ValueError("AMP task reward terms/scales mismatch or invalid dt.")
    total = sum(
        torch.where(torch.isfinite(v), v, 0.0) * scales[k] for k, v in terms.items()
    )
    return total.clamp(-1.0, 1.5)
