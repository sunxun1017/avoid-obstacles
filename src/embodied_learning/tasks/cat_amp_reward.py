"""Minimalist AMP v2 task rewards with step-safe intrusion and goal standing.

Zero free rewards for standing still at the start: posture and gait style are
driven by AMP while moving, and smoothly hand off to upright standing stability
inside the goal zone. Foot guidance alignment and voxel-based swing clearance
drive hurdle/step traversal without penalizing standing on top of steps.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
from torch import Tensor

AMP_FIELD_TASK_SCALES: dict[str, float] = {
    "field_forward_vel": 0.45,
    "field_vel_track": 0.25,
    "progress_potential": 0.40,
    "goal_proximity": 0.60,
    "heading_align": 0.22,
    "open_upright_waist": 0.25,
    "feet_gf_align": 0.35,
    "swing_foot_clearance": 0.40,
    "standing_stability": 1.50,
    "orth_vel_penalty": -0.25,
    "near_intrusion": -0.45,
    "collision_penalty": -2.00,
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
    """Compute v2 task terms covering locomotion, stepping, and goal standing."""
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
        stand_gate = (1.0 - mw) * (x.goal_dist_m <= 0.22).to(dtype=torch.float32)
    else:
        stand_gate = torch.zeros_like(mw)

    # Zero when standing still; +1.0 when moving along field at target speed.
    proj_speed = (v_xy * unit_dir_xy).sum(dim=-1)
    field_forward_vel = (proj_speed / speed_target).clamp(0.0, 1.2) * mw

    desired_vel_xy = unit_dir_xy * speed_target.unsqueeze(-1)
    vel_err_sq = (v_xy - desired_vel_xy).square().sum(dim=-1)
    # Subtract standing baseline so standing still gets ~0 instead of free credit.
    raw_track = torch.exp(-vel_err_sq / 0.15)
    stand_base = torch.exp(-speed_target.square() / 0.15)
    field_vel_track = (
        (raw_track - stand_base) / (1.0 - stand_base).clamp_min(1e-3)
    ).clamp(0.0, 1.0) * mw

    if x.prev_goal_dist_m is not None and x.goal_dist_m is not None:
        delta = (x.prev_goal_dist_m - x.goal_dist_m) / (x.dt * speed_target)
        progress_potential = delta.clamp(-0.5, 1.2) * mw
    else:
        progress_potential = torch.zeros_like(field_forward_vel)

    if x.goal_dist_m is not None:
        prox = (1.0 - x.goal_dist_m / 0.60).clamp(0.0, 1.0).square()
        if x.pelvis_z_w is not None:
            upright_ok = (x.pelvis_z_w >= 0.58).to(dtype=torch.float32)
        else:
            upright_ok = torch.ones_like(prox)
        goal_proximity = prox * upright_ok
    else:
        goal_proximity = torch.zeros_like(field_forward_vel)

    v_orth_sq = (
        (v_xy - proj_speed.unsqueeze(-1) * unit_dir_xy).square().sum(dim=-1)
    )
    orth_vel_penalty = v_orth_sq.clamp(0.0, 2.0) * mw

    # Heading alignment gated by forward motion (strictly 0 when standing still).
    moving_gate = (proj_speed / 0.25).clamp(0.0, 1.0)
    if x.root_heading_xy_w is not None:
        h_xy = x.root_heading_xy_w
        h_unit = h_xy / h_xy.norm(dim=-1, keepdim=True).clamp_min(1e-6)
        cos_err = (h_unit * unit_dir_xy).sum(dim=-1).clamp(-1.0, 1.0)
        yaw_err = torch.acos(cos_err)
        heading_align = torch.exp(-yaw_err.square() / 0.15) * moving_gate * mw
    else:
        heading_align = torch.zeros_like(field_forward_vel)

    # Open-space upright waist & pelvis height (active when moving OR at goal).
    open_head_mask = (x.head_sdf_m > 0.35).to(dtype=torch.float32)
    waist_pitch = x.joint_pos[:, 14]
    active_gate = torch.maximum(moving_gate * mw, stand_gate)
    waist_ok = torch.exp(-waist_pitch.square() / 0.08)
    if x.pelvis_z_w is not None:
        floor_h = (
            x.feet_under_obs_h.amax(dim=-1)
            if x.feet_under_obs_h is not None
            else 0.0
        )
        pelvis_rel_z = x.pelvis_z_w - floor_h
        pelvis_ok = torch.exp(-((pelvis_rel_z - 0.76) / 0.12).square())
        open_upright_waist = waist_ok * pelvis_ok * open_head_mask * active_gate
    else:
        open_upright_waist = waist_ok * open_head_mask * active_gate

    # CAT-style swing-foot alignment along upward foot guidance near obstacles.
    if x.feet_vel_w is not None and x.feet_gf_w is not None:
        near = (x.feet_sdf_m < 0.32) & (x.feet_gf_w[..., 2] > 0.12)
        if (
            x.feet_z_w is not None
            and x.feet_under_obs_h is not None
            and x.feet_contact is not None
        ):
            swing = (~(x.feet_contact > 0.5)) | (
                x.feet_z_w > x.feet_under_obs_h + 0.035
            )
        else:
            swing = torch.ones_like(near)
        v_norm = x.feet_vel_w.norm(dim=-1)
        gf_norm = x.feet_gf_w.norm(dim=-1).clamp_min(1e-4)
        cos_align = (
            (x.feet_vel_w * x.feet_gf_w).sum(dim=-1)
            / (v_norm.clamp_min(1e-4) * gf_norm)
        ).clamp(0.0, 1.0)
        vel_gate = (v_norm / 0.25).clamp(0.0, 1.0)
        per_foot = cos_align * vel_gate * (near & swing).to(dtype=torch.float32)
        feet_gf_align = per_foot.max(dim=-1).values * moving_gate * mw
    else:
        feet_gf_align = torch.zeros_like(field_forward_vel)

    # Voxel-heightmap swing-foot clearance target for both lead & trailing feet.
    if x.feet_z_w is not None and x.feet_ahead_obs_h is not None:
        obs_h = x.feet_ahead_obs_h
        foot_need = (obs_h > 0.02) & (x.head_sdf_m.unsqueeze(-1) > 0.40)
        target_z = (obs_h + 0.08).clamp(0.12, 0.32)
        per_foot_lift = (
            (x.feet_z_w - 0.05) / (target_z - 0.05).clamp_min(0.06)
        ).clamp(0.0, 1.0)
        if x.feet_contact is not None and x.feet_under_obs_h is not None:
            swing = (~(x.feet_contact > 0.5)) | (
                x.feet_z_w > x.feet_under_obs_h + 0.03
            )
            active_mask = foot_need & swing
        else:
            active_mask = foot_need
        swing_foot_clearance = (
            (per_foot_lift * active_mask.to(dtype=torch.float32)).amax(dim=-1)
            * (proj_speed / 0.15).clamp(0.0, 1.0)
            * mw
        )
    else:
        swing_foot_clearance = torch.zeros_like(field_forward_vel)

    standing_stability = stand_gate * compute_standing_quality(x)

    # Head/knee intrusion activates < 6 cm; foot intrusion activates < 4 cm and
    # exempts horizontal top-surface contact on step/stair platforms.
    head_knee_intrusion = (
        torch.clamp(
            0.06 - torch.minimum(x.head_sdf_m, x.knees_sdf_m.min(dim=-1).values),
            min=0.0,
        )
        / 0.06
    )
    raw_foot_intr = torch.clamp(0.04 - x.feet_sdf_m, min=0.0) / 0.04
    if x.is_step_env is not None:
        if x.feet_sdf_grad_w is not None:
            on_step_top = x.is_step_env.unsqueeze(-1) & (
                x.feet_sdf_grad_w[..., 2] > 0.55
            )
        else:
            on_step_top = x.is_step_env.unsqueeze(-1)
        raw_foot_intr = torch.where(
            on_step_top, torch.zeros_like(raw_foot_intr), raw_foot_intr
        )
    foot_intrusion = raw_foot_intr.max(dim=-1).values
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
        "progress_potential": progress_potential,
        "goal_proximity": goal_proximity,
        "heading_align": heading_align,
        "open_upright_waist": open_upright_waist,
        "feet_gf_align": feet_gf_align,
        "swing_foot_clearance": swing_foot_clearance,
        "standing_stability": standing_stability,
        "orth_vel_penalty": orth_vel_penalty,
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
    """Aggregate v2.1 task reward on a bounded [-2.5, 2.2] scale with AMP."""
    if set(terms) != set(scales) or not math.isfinite(dt) or dt <= 0.0:
        raise ValueError("AMP task reward terms/scales mismatch or invalid dt.")
    total = sum(
        torch.where(torch.isfinite(v), v, 0.0) * scales[k] for k, v in terms.items()
    )
    return total.clamp(-2.5, 2.2)
