"""Domain randomization profiles and curriculum state for G1 AMP traversal."""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
from torch import Tensor

DR_PROFILES = ("none", "teacher", "deploy")


@dataclass(frozen=True)
class AmpRandomizationConfig:
    """Declarative randomization bounds scaled by curriculum strength in [0, 1]."""

    profile: str = "none"
    speed_min_m_s: float = 0.45
    speed_max_m_s: float = 0.45
    speed_resample_s: float = 0.0
    stop_go_prob: float = 0.0
    start_y_range_m: float = 0.0
    start_yaw_range_rad: float = 0.0
    pd_scale_delta: float = 0.0
    rfi_multiplier: float = 0.0
    action_delay_prob: float = 0.0
    friction_range: tuple[float, float] | None = None
    torso_com_offset_m: float = 0.0
    push_interval_s: float = 0.0
    push_vel_xy_m_s: float = 0.0
    swing_push_scale: float = 0.5
    obs_noise_level: float = 0.0
    sdf_noise_m: float = 0.0
    field_dir_noise_rad: float = 0.0
    field_lag_prob: float = 0.0

    def __post_init__(self) -> None:
        if self.profile not in DR_PROFILES:
            raise ValueError(f"Unknown DR profile: {self.profile}")
        if self.speed_min_m_s <= 0 or self.speed_max_m_s < self.speed_min_m_s:
            raise ValueError("Expected 0 < speed_min_m_s <= speed_max_m_s.")
        if not (0.0 <= self.stop_go_prob <= 1.0):
            raise ValueError("stop_go_prob must be in [0, 1].")
        if not (0.0 <= self.pd_scale_delta < 0.8):
            raise ValueError("pd_scale_delta must be in [0, 0.8).")
        if not (0.0 <= self.rfi_multiplier <= 1.0):
            raise ValueError("rfi_multiplier must be in [0, 1].")
        if not (0.0 <= self.action_delay_prob <= 1.0):
            raise ValueError("action_delay_prob must be in [0, 1].")
        if not (0.0 <= self.field_lag_prob <= 1.0):
            raise ValueError("field_lag_prob must be in [0, 1].")
        if self.friction_range is not None:
            lo, hi = self.friction_range
            if lo <= 0.0 or hi < lo:
                raise ValueError("Expected positive ordered friction_range.")

    @property
    def enabled(self) -> bool:
        """Return True when any randomization term is active."""
        return self.profile != "none" or any(
            (
                self.speed_max_m_s > self.speed_min_m_s,
                self.start_y_range_m > 0.0,
                self.start_yaw_range_rad > 0.0,
                self.pd_scale_delta > 0.0,
                self.rfi_multiplier > 0.0,
                self.action_delay_prob > 0.0,
                self.friction_range is not None,
                self.torso_com_offset_m > 0.0,
                self.push_vel_xy_m_s > 0.0,
                self.obs_noise_level > 0.0,
                self.sdf_noise_m > 0.0,
                self.field_dir_noise_rad > 0.0,
                self.field_lag_prob > 0.0,
            )
        )


def randomization_profile(
    name: str, *, nominal_speed: float = 0.45
) -> AmpRandomizationConfig:
    """Return a validated Stage 1/2 domain randomization preset."""
    if name == "none":
        return AmpRandomizationConfig(
            profile="none",
            speed_min_m_s=nominal_speed,
            speed_max_m_s=nominal_speed,
        )
    if name == "teacher":
        return AmpRandomizationConfig(
            profile="teacher",
            speed_min_m_s=min(0.30, nominal_speed),
            speed_max_m_s=max(0.68, nominal_speed),
            speed_resample_s=4.5,
            stop_go_prob=0.05,
            start_y_range_m=0.35,
            start_yaw_range_rad=0.45,
            pd_scale_delta=0.10,
            rfi_multiplier=0.20,
            action_delay_prob=0.20,
            friction_range=(0.50, 1.05),
            torso_com_offset_m=0.015,
            push_interval_s=6.0,
            push_vel_xy_m_s=0.22,
            swing_push_scale=0.40,
            obs_noise_level=0.35,
            sdf_noise_m=0.01,
            field_dir_noise_rad=0.04,
            field_lag_prob=0.08,
        )
    if name == "deploy":
        return AmpRandomizationConfig(
            profile="deploy",
            speed_min_m_s=min(0.28, nominal_speed),
            speed_max_m_s=max(0.70, nominal_speed),
            speed_resample_s=4.0,
            stop_go_prob=0.08,
            start_y_range_m=0.45,
            start_yaw_range_rad=0.55,
            pd_scale_delta=0.15,
            rfi_multiplier=0.35,
            action_delay_prob=0.35,
            friction_range=(0.45, 1.10),
            torso_com_offset_m=0.025,
            push_interval_s=5.0,
            push_vel_xy_m_s=0.32,
            swing_push_scale=0.45,
            obs_noise_level=0.70,
            sdf_noise_m=0.02,
            field_dir_noise_rad=0.08,
            field_lag_prob=0.15,
        )
    raise ValueError(f"Unknown DR profile: {name}")


class AmpDomainRandomizer:
    """Vectorized runtime state for speed, pose, push and perception DR."""

    def __init__(
        self,
        config: AmpRandomizationConfig,
        num_envs: int,
        device: torch.device,
        *,
        nominal_speed: float = 0.45,
    ) -> None:
        self.config = config
        self.num_envs = num_envs
        self.device = device
        self.nominal_speed = float(nominal_speed)
        self.strength = 1.0 if config.enabled else 0.0
        self.target_speed = torch.full(
            (num_envs,), self.nominal_speed, device=device, dtype=torch.float32
        )
        self.speed_timer = torch.zeros(num_envs, device=device, dtype=torch.float32)
        self.push_timer = torch.zeros(num_envs, device=device, dtype=torch.float32)
        self._last_gf: Tensor | None = None
        self._last_grad: Tensor | None = None
        self._last_sdf: Tensor | None = None
        self._has_field = torch.zeros(num_envs, device=device, dtype=torch.bool)

    def set_strength(self, strength: float) -> None:
        """Set curriculum DR strength in [0, 1]."""
        if not math.isfinite(strength) or not (0.0 <= strength <= 1.0):
            raise ValueError("DR strength must be in [0, 1].")
        self.strength = float(strength)

    def _draw_speeds(self, count: int) -> Tensor:
        s = self.strength
        cfg = self.config
        if s <= 0.0 or (
            cfg.speed_min_m_s == cfg.speed_max_m_s and cfg.stop_go_prob == 0.0
        ):
            return torch.full(
                (count,), self.nominal_speed, device=self.device, dtype=torch.float32
            )
        lo = self.nominal_speed - s * (self.nominal_speed - cfg.speed_min_m_s)
        hi = self.nominal_speed + s * (cfg.speed_max_m_s - self.nominal_speed)
        speeds = lo + (hi - lo) * torch.rand(count, device=self.device)
        if cfg.stop_go_prob > 0.0:
            stop = torch.rand(count, device=self.device) < (s * cfg.stop_go_prob)
            speeds = torch.where(stop, torch.full_like(speeds, 0.12), speeds)
        return speeds

    def reset(self, env_ids: Tensor) -> None:
        """Reset per-slot speed, push timers and field-lag cache."""
        n = len(env_ids)
        if n == 0:
            return
        self.target_speed[env_ids] = self._draw_speeds(n)
        if self.config.speed_resample_s > 0.0:
            self.speed_timer[env_ids] = self.config.speed_resample_s * (
                0.5 + torch.rand(n, device=self.device)
            )
        if self.config.push_interval_s > 0.0:
            self.push_timer[env_ids] = self.config.push_interval_s * (
                0.5 + torch.rand(n, device=self.device)
            )
        self._has_field[env_ids] = False

    def sample_start_offsets(self, count: int) -> tuple[Tensor, Tensor]:
        """Sample lateral y (m) and heading yaw (rad) offsets for entrance starts."""
        s = self.strength
        dy = (
            (2.0 * torch.rand(count, device=self.device) - 1.0)
            * (s * self.config.start_y_range_m)
            if s > 0.0 and self.config.start_y_range_m > 0.0
            else torch.zeros(count, device=self.device)
        )
        dyaw = (
            (2.0 * torch.rand(count, device=self.device) - 1.0)
            * (s * self.config.start_yaw_range_rad)
            if s > 0.0 and self.config.start_yaw_range_rad > 0.0
            else torch.zeros(count, device=self.device)
        )
        return dy, dyaw

    def step_speed(self, dt: float) -> None:
        """Resample per-env target speeds mid-episode when configured."""
        if self.strength <= 0.0 or self.config.speed_resample_s <= 0.0:
            return
        self.speed_timer -= dt
        due = torch.nonzero(self.speed_timer <= 0.0, as_tuple=True)[0]
        if due.numel():
            self.target_speed[due] = self._draw_speeds(len(due))
            self.speed_timer[due] = self.config.speed_resample_s * (
                0.6 + 0.8 * torch.rand(len(due), device=self.device)
            )

    def apply_push(self, robot, *, in_swing: Tensor, dt: float) -> Tensor:
        """Apply bounded horizontal velocity impulses, softened during bar swing."""
        pushed = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        cfg = self.config
        if (
            self.strength <= 0.0
            or cfg.push_interval_s <= 0.0
            or cfg.push_vel_xy_m_s <= 0.0
        ):
            return pushed
        self.push_timer -= dt
        due = torch.nonzero(self.push_timer <= 0.0, as_tuple=True)[0]
        if due.numel() == 0:
            return pushed
        self.push_timer[due] = cfg.push_interval_s * (
            0.6 + 0.8 * torch.rand(len(due), device=self.device)
        )
        amp = self.strength * cfg.push_vel_xy_m_s
        scale = torch.where(
            in_swing[due, None],
            torch.full((len(due), 1), cfg.swing_push_scale, device=self.device),
            torch.ones((len(due), 1), device=self.device),
        )
        vel = robot.data.root_link_vel_w[due].clone()
        vel[:, :2] += (2.0 * torch.rand((len(due), 2), device=self.device) - 1.0) * (
            amp * scale
        )
        robot.write_root_link_velocity_to_sim(vel, env_ids=due)
        pushed[due] = True
        return pushed

    def corrupt_field(
        self, gf_b: Tensor, sdf_grad_b: Tensor, sdf_clamped: Tensor
    ) -> tuple[Tensor, Tensor, Tensor]:
        """Inject online-LiDAR-like field lag, SDF error and directional jitter."""
        s = self.strength
        cfg = self.config
        if s <= 0.0 or (
            cfg.sdf_noise_m == 0.0
            and cfg.field_dir_noise_rad == 0.0
            and cfg.field_lag_prob == 0.0
        ):
            return gf_b, sdf_grad_b, sdf_clamped
        if cfg.field_lag_prob > 0.0:
            if self._last_gf is None:
                self._last_gf = gf_b.clone()
                self._last_grad = sdf_grad_b.clone()
                self._last_sdf = sdf_clamped.clone()
            hold = self._has_field & (
                torch.rand(len(gf_b), device=gf_b.device) < (s * cfg.field_lag_prob)
            )
            assert self._last_grad is not None and self._last_sdf is not None
            gf_out = torch.where(hold[:, None, None], self._last_gf, gf_b)
            grad_out = torch.where(hold[:, None, None], self._last_grad, sdf_grad_b)
            sdf_out = torch.where(hold[:, None], self._last_sdf, sdf_clamped)
            self._last_gf.copy_(gf_out)
            self._last_grad.copy_(grad_out)
            self._last_sdf.copy_(sdf_out)
            self._has_field.fill_(True)
        else:
            gf_out, grad_out, sdf_out = gf_b, sdf_grad_b, sdf_clamped
        if cfg.sdf_noise_m > 0.0:
            sdf_out = (
                sdf_out + torch.randn_like(sdf_out) * (s * cfg.sdf_noise_m)
            ).clamp(-0.5, 2.0)
        if cfg.field_dir_noise_rad > 0.0:
            sigma = s * cfg.field_dir_noise_rad
            gf_norm = gf_out.norm(dim=-1, keepdim=True)
            gf_j = gf_out + torch.randn_like(gf_out) * (
                sigma * gf_norm.clamp_min(0.1)
            )
            gf_out = torch.where(
                gf_norm > 1e-4,
                gf_j / gf_j.norm(dim=-1, keepdim=True).clamp_min(1e-6) * gf_norm,
                gf_out,
            )
            grad_norm = grad_out.norm(dim=-1, keepdim=True)
            grad_j = grad_out + torch.randn_like(grad_out) * sigma
            grad_out = torch.where(
                grad_norm > 1e-4,
                grad_j
                / grad_j.norm(dim=-1, keepdim=True).clamp_min(1e-6)
                * grad_norm,
                grad_out,
            )
        return gf_out, grad_out, sdf_out

    def corrupt_proprio(
        self,
        ang_vel_b: Tensor,
        proj_grav_b: Tensor,
        q_rel: Tensor,
        dq: Tensor,
    ) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        """Add calibrated IMU and joint encoder Gaussian noise."""
        scale = self.strength * self.config.obs_noise_level
        if scale <= 0.0:
            return ang_vel_b, proj_grav_b, q_rel, dq
        grav = proj_grav_b + torch.randn_like(proj_grav_b) * (0.02 * scale)
        grav = grav / grav.norm(dim=-1, keepdim=True).clamp_min(1e-6)
        return (
            ang_vel_b + torch.randn_like(ang_vel_b) * (0.05 * scale),
            grav,
            q_rel + torch.randn_like(q_rel) * (0.015 * scale),
            dq + torch.randn_like(dq) * (0.20 * scale),
        )
