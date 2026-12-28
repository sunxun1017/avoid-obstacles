"""Minimalist AMP v3.1 task rewards with original CAT 5 cm SDF barrier.

Natural gait, arm swing, upright posture, and obstacle stepping are driven by
the regularized AMP discriminator (0.75 style / 0.25 task). Task reward supplies
only the 6 signals absent from motion data: field tracking, heading alignment,
original CAT 5 cm softplus SDF barrier, collision safety, goal standing, and
one action-rate smoothness term.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
from torch import Tensor
from torch.nn import functional as F

AMP_FIELD_TASK_SCALES: dict[str, float] = {
    "field_vel_track": 0.70,
    "heading_align": 0.30,
    "sdf_barrier": -0.25,
    "collision_penalty": -1.00,
    "standing_stability": 1.20,
    "action_rate": -0.10,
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
    root_ang_vel_b: Tensor | None = None  # [B, 3]
    default_joint_pos: Tensor | None = None  # [29] or [B, 29]
    pelvis_z_w: Tensor | None = None  # [B]
    goal_dist_m: Tensor | None = None  # [B]
    prev_goal_dist_m: Tensor | None = None  # [B]
    move_weight: Tensor | None = None  # [B] in [0, 1]
    feet_vel_w: Tensor | None = None  # [B, 2, 3]
    feet_gf_w: Tensor | None = None  # [B, 2, 3]
    feet_sdf_grad_w: Tensor | None = None  # [B, 2, 3]
    feet_contact: Tensor | None = None  # [B, 2] bool or float
    feet_ahead_obs_h: Tensor | None = None  # [B, 2]
    feet_under_obs_h: Tensor | None = None  # [B, 2]
    is_step_env: Tensor | None = None  # [B] bool
    joint_vel: Tensor | None = None  # [B, 29]
    prev_joint_vel: Tensor | None = None  # [B, 29]
    proj_grav_b: Tensor | None = None  # [B, 3]
    feet_quat_w: Tensor | None = None  # [B, 2, 4] wxyz
    dt: float = 0.02


def compute_standing_quality(x: AmpFieldRewardInputs) -> Tensor:
    """Compute upright quiet-standing quality score [B] in [0, 1]."""
    v_sq = x.root_vel_w[:, :2].square().sum(dim=-1)
    if x.root_ang_vel_b is not None:
        g_sq = x.root_ang_vel_b.square().sum(dim=-1)
    else:
        g_sq = torch.zeros_like(v_sq)
    vel_still = torch.exp(-(v_sq / 0.04 + g_sq / 0.15))

    if x.default_joint_pos is not None:
        q_ref = x.default_joint_pos.to(
            device=x.joint_pos.device, dtype=x.joint_pos.dtype
        )
    else:
        q_ref = torch.zeros_like(x.joint_pos)
    waist_pitch = x.joint_pos[:, 14]
    posture = torch.exp(
        -(x.joint_pos - q_ref).square().mean(dim=-1) / 0.08
    ) * torch.exp(-waist_pitch.square() / 0.04)
    if x.pelvis_z_w is not None:
        posture = posture * torch.exp(-((x.pelvis_z_w - 0.77) / 0.08).square())

    if x.feet_contact is not None:
        both_feet = (x.feet_contact > 0.5).all(dim=-1).to(dtype=torch.float32)
    else:
        both_feet = torch.ones_like(vel_still)
    return (0.45 * vel_still + 0.35 * posture + 0.20 * both_feet * vel_still).clamp(
        0.0, 1.0
    )


def compute_amp_field_task_terms(x: AmpFieldRewardInputs) -> dict[str, Tensor]:
    """Compute v3.1 minimalist 6-term AMP task rewards with CAT SDF barrier."""
    dir_xy = x.root_field_dir_w[:, :2]
    dir_norm = dir_xy.norm(dim=-1, keepdim=True).clamp_min(1e-6)
    unit_dir_xy = dir_xy / dir_norm
    v_xy = x.root_vel_w[:, :2]
    speed_target = x.target_speed_m_s.clamp_min(0.1)

    if x.move_weight is not None:
        mw = x.move_weight.clamp(0.0, 1.0)
    else:
        mw = torch.ones_like(x.target_speed_m_s)

    if x.goal_dist_m is not None:
        stand_gate = (1.0 - mw) * (x.goal_dist_m <= 0.30).to(dtype=torch.float32)
    else:
        stand_gate = torch.zeros_like(mw)

    proj_speed = (v_xy * unit_dir_xy).sum(dim=-1)
    desired_vel_xy = unit_dir_xy * speed_target.unsqueeze(-1)
    vel_err_sq = (v_xy - desired_vel_xy).square().sum(dim=-1)
    # Broad 0.25 variance accommodates natural human gait speed oscillation.
    raw_track = torch.exp(-vel_err_sq / 0.25)
    stand_base = torch.exp(-speed_target.square() / 0.25)
    field_vel_track = (
        (raw_track - stand_base) / (1.0 - stand_base).clamp_min(1e-3)
    ).clamp(0.0, 1.0) * mw

    moving_gate = (proj_speed / 0.20).clamp(0.0, 1.0)
    if x.root_heading_xy_w is not None:
        h_xy = x.root_heading_xy_w
        h_unit = h_xy / h_xy.norm(dim=-1, keepdim=True).clamp_min(1e-6)
        cos_err = (h_unit * unit_dir_xy).sum(dim=-1).clamp(-1.0, 1.0)
        yaw_err = torch.acos(cos_err)
        heading_align = torch.exp(-yaw_err.square() / 0.15) * moving_gate * mw
    else:
        heading_align = torch.zeros_like(field_vel_track)

    # Original CAT *df 5 cm smooth softplus barrier across all 5 body groups.
    feet_sdf = x.feet_sdf_m
    if x.is_step_env is not None:
        if x.feet_sdf_grad_w is not None:
            on_step_top = x.is_step_env.unsqueeze(-1) & (
                x.feet_sdf_grad_w[..., 2] > 0.55
            )
        else:
            on_step_top = x.is_step_env.unsqueeze(-1)
        feet_sdf = torch.where(on_step_top, torch.ones_like(feet_sdf), feet_sdf)
    all_sdf = torch.cat(
        [
            x.head_sdf_m.unsqueeze(-1),
            feet_sdf,
            x.hands_sdf_m,
            x.knees_sdf_m,
            x.shoulders_sdf_m,
        ],
        dim=-1,
    )
    sdf_barrier = F.softplus((0.05 - all_sdf) / 0.02).clamp(0.0, 5.0).amax(dim=-1)

    collision_penalty = x.obstacle_collision.to(dtype=torch.float32)
    standing_stability = stand_gate * compute_standing_quality(x)
    action_rate = (x.actions - x.last_actions).square().mean(dim=-1)

    return {
        "field_vel_track": field_vel_track,
        "heading_align": heading_align,
        "sdf_barrier": sdf_barrier,
        "collision_penalty": collision_penalty,
        "standing_stability": standing_stability,
        "action_rate": action_rate,
    }


def aggregate_amp_field_task_reward(
    terms: dict[str, Tensor],
    scales: dict[str, float] = AMP_FIELD_TASK_SCALES,
    *,
    dt: float = 0.02,
) -> Tensor:
    """Aggregate v3.1 task reward on a bounded [-2, 2] scale aligned with AMP."""
    if set(terms) != set(scales) or not math.isfinite(dt) or dt <= 0.0:
        raise ValueError("AMP task reward terms/scales mismatch or invalid dt.")
    total = sum(
        torch.where(torch.isfinite(v), v, 0.0) * scales[k] for k, v in terms.items()
    )
    return total.clamp(-2.0, 2.0)


def traversal_reward(
    events: dict[str, Tensor],
    head_sdf: Tensor,
    pelvis_z: Tensor,
    waist_pitch: Tensor,
    progress: Tensor,
    target_progress: Tensor,
) -> Tensor:
    """Reward safe passage and penalize crouching in open space."""
    context = events["amp_context"]
    blend = events.get("amp_hurdle_blend")
    if blend is not None:
        open_space = torch.where(
            (context == 0) | (context == 2),
            1.0 - blend,
            (context == 3).to(dtype=pelvis_z.dtype),
        )
    else:
        open_space = (context == 0) | (context == 3)
    crouch = ((0.70 - pelvis_z) / 0.10).clamp(0.0, 1.0)
    bend = ((waist_pitch - 0.25) / 0.20).clamp(0.0, 1.0)
    posture_cost = 0.20 * torch.maximum(crouch, bend) * open_space
    headroom = (head_sdf / 0.04).clamp(0.0, 1.0)
    advance = (progress / target_progress.clamp_min(1e-6)).clamp(-1.0, 1.0)
    roof = events["under_roof"] * events["safe_progress"]
    return (
        1.5 * events["cleared_count"]
        + 0.50 * events["entered_roof"]
        + 0.25 * roof * advance * headroom
        - posture_cost
    )
