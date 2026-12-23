"""Minimalist AMP v3 task rewards with flat-foot, anti-twitch, anti-kick hygiene.

Natural gait, arm swing, and obstacle stepping are driven primarily by the AMP
discriminator (0.70 style / 0.30 task). Task reward provides bounded directional
tracking, upright posture, goal standing, and crisp physical gait hygiene.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
from torch import Tensor

from embodied_learning.data.amp_features import quat_rotate_inverse_wxyz

AMP_FIELD_TASK_SCALES: dict[str, float] = {
    "field_vel_track": 0.60,
    "heading_align": 0.20,
    "open_upright": 0.20,
    "bar_step_margin": 0.25,
    "goal_proximity": 0.40,
    "standing_stability": 1.20,
    "foot_flat": -0.80,
    "pelvis_tilt": -0.60,
    "excess_kick": -0.35,
    "orth_vel_penalty": -0.20,
    "stand_damping": -0.45,
    "near_intrusion": -0.30,
    "collision_penalty": -1.50,
    "action_rate": -0.15,
    "action_accel": -0.05,
    "joint_vel_excess": -0.08,
    "joint_accel": -5e-5,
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
    """Compute v3 minimalist task terms and physical gait hygiene penalties."""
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
        stand_gate = (1.0 - mw) * (x.goal_dist_m <= 0.26).to(dtype=torch.float32)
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

    if x.goal_dist_m is not None:
        prox = (1.0 - x.goal_dist_m / 0.60).clamp(0.0, 1.0).square()
        if x.pelvis_z_w is not None:
            upright_ok = (x.pelvis_z_w >= 0.58).to(dtype=torch.float32)
        else:
            upright_ok = torch.ones_like(prox)
        goal_proximity = prox * upright_ok
    else:
        goal_proximity = torch.zeros_like(field_vel_track)

    v_orth_sq = (
        (v_xy - proj_speed.unsqueeze(-1) * unit_dir_xy).square().sum(dim=-1)
    )
    orth_vel_penalty = v_orth_sq.clamp(0.0, 2.0) * mw

    moving_gate = (proj_speed / 0.20).clamp(0.0, 1.0)
    if x.root_heading_xy_w is not None:
        h_xy = x.root_heading_xy_w
        h_unit = h_xy / h_xy.norm(dim=-1, keepdim=True).clamp_min(1e-6)
        cos_err = (h_unit * unit_dir_xy).sum(dim=-1).clamp(-1.0, 1.0)
        yaw_err = torch.acos(cos_err)
        heading_align = torch.exp(-yaw_err.square() / 0.15) * moving_gate * mw
    else:
        heading_align = torch.zeros_like(field_vel_track)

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
        open_upright = waist_ok * pelvis_ok * open_head_mask * active_gate
    else:
        open_upright = waist_ok * open_head_mask * active_gate

    # Mild Gaussian margin strictly when a foot is directly over an obstacle.
    if x.feet_z_w is not None and x.feet_under_obs_h is not None:
        over_obs = (x.feet_under_obs_h > 0.02) & (x.head_sdf_m.unsqueeze(-1) > 0.40)
        target_z = (x.feet_under_obs_h + 0.09).clamp(0.12, 0.28)
        bell = torch.exp(-((x.feet_z_w - target_z) / 0.07).square())
        bar_step_margin = (
            (bell * over_obs.to(dtype=torch.float32)).amax(dim=-1)
            * moving_gate
            * mw
        )
    else:
        bar_step_margin = torch.zeros_like(field_vel_track)

    # Penalize flying kicks well above local obstacle height.
    if x.feet_z_w is not None:
        local_h = (
            x.feet_ahead_obs_h
            if x.feet_ahead_obs_h is not None
            else torch.zeros_like(x.feet_z_w)
        )
        max_ok_z = (local_h + 0.18).clamp(0.22, 0.34)
        excess_kick = (x.feet_z_w - max_ok_z).clamp_min(0.0).square().sum(dim=-1)
    else:
        excess_kick = torch.zeros_like(field_vel_track)

    # Flat stance foot & bounded swing toe-drop (eliminates tiptoe gait).
    if x.feet_quat_w is not None:
        grav_w = torch.zeros(
            (*x.feet_quat_w.shape[:-1], 3),
            device=x.feet_quat_w.device,
            dtype=x.feet_quat_w.dtype,
        )
        grav_w[..., 2] = -1.0
        foot_grav_b = quat_rotate_inverse_wxyz(x.feet_quat_w, grav_w)
        if x.feet_contact is not None:
            stance = x.feet_contact > 0.5
        else:
            stance = torch.ones_like(x.feet_sdf_m, dtype=torch.bool)
        if x.feet_z_w is not None:
            f_floor = (
                x.feet_under_obs_h
                if x.feet_under_obs_h is not None
                else torch.zeros_like(x.feet_z_w)
            )
            stance = stance | (x.feet_z_w < f_floor + 0.045)
        stance_tilt = foot_grav_b[..., 0].square() + foot_grav_b[..., 1].square()
        swing_tilt = (foot_grav_b[..., 0] - 0.26).clamp_min(
            0.0
        ).square() + 0.5 * foot_grav_b[..., 1].square()
        foot_flat = torch.where(stance, stance_tilt, swing_tilt).mean(dim=-1)
    else:
        foot_flat = torch.zeros_like(field_vel_track)

    # Penalize backward lean & roll everywhere; penalize forward lean in open space.
    if x.proj_grav_b is not None:
        back_lean = (-x.proj_grav_b[:, 0]).clamp_min(0.0).square()
        open_fwd = x.proj_grav_b[:, 0].clamp_min(0.0).square() * open_head_mask
        roll_lean = x.proj_grav_b[:, 1].square()
        pelvis_tilt = back_lean + 0.5 * open_fwd + roll_lean
    else:
        pelvis_tilt = torch.zeros_like(field_vel_track)

    standing_stability = stand_gate * compute_standing_quality(x)

    dq_sq = (
        x.joint_vel.square().mean(dim=-1)
        if x.joint_vel is not None
        else torch.zeros_like(field_vel_track)
    )
    g_sq = (
        x.root_ang_vel_b.square().sum(dim=-1)
        if x.root_ang_vel_b is not None
        else torch.zeros_like(field_vel_track)
    )
    v_sq = v_xy.square().sum(dim=-1)
    stand_damping = stand_gate * (dq_sq + g_sq + v_sq).clamp(0.0, 10.0)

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
    if x.joint_vel is not None:
        joint_vel_excess = (x.joint_vel.abs() - 4.0).clamp_min(0.0).square().mean(
            dim=-1
        )
    else:
        joint_vel_excess = torch.zeros_like(field_vel_track)
    if x.joint_vel is not None and x.prev_joint_vel is not None:
        joint_accel = (
            ((x.joint_vel - x.prev_joint_vel) / x.dt)
            .square()
            .mean(dim=-1)
            .clamp(0.0, 5000.0)
        )
    else:
        joint_accel = torch.zeros_like(field_vel_track)
    joint_torque = x.torques.square().mean(dim=-1)

    return {
        "field_vel_track": field_vel_track,
        "heading_align": heading_align,
        "open_upright": open_upright,
        "bar_step_margin": bar_step_margin,
        "goal_proximity": goal_proximity,
        "standing_stability": standing_stability,
        "foot_flat": foot_flat,
        "pelvis_tilt": pelvis_tilt,
        "excess_kick": excess_kick,
        "orth_vel_penalty": orth_vel_penalty,
        "stand_damping": stand_damping,
        "near_intrusion": near_intrusion,
        "collision_penalty": collision_penalty,
        "action_rate": action_rate,
        "action_accel": action_accel,
        "joint_vel_excess": joint_vel_excess,
        "joint_accel": joint_accel,
        "joint_torque": joint_torque,
    }


def aggregate_amp_field_task_reward(
    terms: dict[str, Tensor],
    scales: dict[str, float] = AMP_FIELD_TASK_SCALES,
    *,
    dt: float = 0.02,
) -> Tensor:
    """Aggregate v3 task reward on a bounded [-2, 2] scale aligned with AMP."""
    if set(terms) != set(scales) or not math.isfinite(dt) or dt <= 0.0:
        raise ValueError("AMP task reward terms/scales mismatch or invalid dt.")
    total = sum(
        torch.where(torch.isfinite(v), v, 0.0) * scales[k] for k, v in terms.items()
    )
    return total.clamp(-2.0, 2.0)
