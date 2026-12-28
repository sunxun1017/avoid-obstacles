"""29-DoF whole-body position-PD controller for AMP traversal and dodging."""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
from mjlab.managers.action_manager import ActionTerm, ActionTermCfg
from torch import Tensor

from embodied_learning.robots.g1 import (
    CAT_JOINT_NAMES,
    CAT_TORQUE_LIMIT,
)

AMP_DEFAULT_JOINTS: tuple[float, ...] = (
    (-0.10, 0.0, 0.0, 0.30, -0.20, 0.0) * 2
    + (0.0, 0.0, 0.0)
    + (0.0, 0.25, 0.0, 0.40, 0.0, 0.0, 0.0)
    + (0.0, -0.25, 0.0, 0.40, 0.0, 0.0, 0.0)
)
AMP_KP: tuple[float, ...] = (
    (100.0, 100.0, 100.0, 150.0, 40.0, 40.0) * 2
    + (150.0, 150.0, 150.0)
    + (40.0, 40.0, 40.0, 40.0, 20.0, 20.0, 20.0) * 2
)
AMP_KD: tuple[float, ...] = (
    (2.5, 2.5, 2.5, 4.0, 2.5, 2.5) * 2
    + (5.0, 5.0, 5.0)
    + (2.5, 2.5, 2.5, 2.5, 1.0, 1.0, 1.0) * 2
)

AMP_DEFAULT_ACTION_SCALE: tuple[float, ...] = (
    (0.25, 0.25, 0.25, 0.25, 0.20, 0.20) * 2
    + (0.25, 0.20, 0.25)
    + (0.18, 0.16, 0.16, 0.18, 0.12, 0.12, 0.12) * 2
)
AMP_V6_ACTION_SCALE = (
    0.47,
    0.25,
    0.25,
    0.49,
    0.24,
    0.20,
) * 2 + AMP_DEFAULT_ACTION_SCALE[12:]


class WholeBodyJointController:
    """29-DoF absolute-offset position target + explicit PD torque controller."""

    def __init__(
        self,
        joint_names: list[str] | tuple[str, ...],
        soft_lower: Tensor,
        soft_upper: Tensor,
        num_envs: int,
        device: str | torch.device,
        *,
        action_scale: tuple[float, ...] = AMP_DEFAULT_ACTION_SCALE,
        default_joints: tuple[float, ...] = AMP_DEFAULT_JOINTS,
        kp: tuple[float, ...] = AMP_KP,
        kd: tuple[float, ...] = AMP_KD,
    ) -> None:
        if len(joint_names) != 29 or set(joint_names) != set(CAT_JOINT_NAMES):
            raise ValueError("WholeBodyJointController requires all 29 G1 joints.")
        dev = torch.device(device)
        self.indices = torch.tensor(
            [joint_names.index(n) for n in CAT_JOINT_NAMES],
            dtype=torch.long,
            device=dev,
        )
        self.lower = soft_lower[self.indices].to(dev)
        self.upper = soft_upper[self.indices].to(dev)
        self.default = torch.tensor(default_joints, device=dev, dtype=torch.float32)
        self.action_scale = torch.tensor(
            action_scale, device=dev, dtype=torch.float32
        )
        self.targets = self.default.repeat(num_envs, 1)
        self.kp = torch.tensor(kp, device=dev, dtype=torch.float32)
        self.kd = torch.tensor(kd, device=dev, dtype=torch.float32)
        self.limits = torch.tensor(CAT_TORQUE_LIMIT, device=dev, dtype=torch.float32)
        self.kp_scale = torch.ones(num_envs, 1, device=dev)
        self.kd_scale = torch.ones_like(self.kp_scale)
        self.rfi_scale = torch.zeros(num_envs, 29, device=dev)
        self.delayed = torch.zeros(num_envs, dtype=torch.bool, device=dev)
        self.dr_strength = 1.0
        self.actions = torch.zeros(num_envs, 29, device=dev)
        self.last_actions = torch.zeros_like(self.actions)
        self.last_last_actions = torch.zeros_like(self.actions)

    def process_action(self, actions: Tensor) -> None:
        if actions.shape != self.actions.shape or not torch.isfinite(actions).all():
            raise ValueError("Whole-body AMP actions must be finite [B, 29].")
        self.last_last_actions.copy_(self.last_actions)
        self.last_actions.copy_(self.actions)
        self.actions.copy_(actions)
        executed = torch.where(
            self.delayed[:, None], self.last_actions, self.actions
        )
        self.targets = (self.default + self.action_scale * executed).clamp(
            self.lower, self.upper
        )

    def compute_torques(
        self, joint_pos: Tensor, joint_vel: Tensor, *, rfi: Tensor
    ) -> Tensor:
        torque = (
            self.kp_scale * self.kp * (self.targets - joint_pos)
            - self.kd_scale * self.kd * joint_vel
            + rfi
        )
        return torque.clamp(-self.limits, self.limits)

    def reset(self, env_ids: Tensor) -> None:
        self.targets[env_ids] = self.default
        self.actions[env_ids] = 0.0
        self.last_actions[env_ids] = 0.0
        self.last_last_actions[env_ids] = 0.0


@dataclass(kw_only=True)
class WholeBodyAmpActionCfg(ActionTermCfg):
    """ActionTermCfg for 29-DoF AMP whole-body G1 control in mjlab."""

    random_pd: bool = True
    random_rfi: bool = True
    rfi_amplitude_multiplier: float = 1.0
    pd_scale_delta: float = 0.25
    action_delay_prob: float = 0.0
    v6: bool = False

    def __post_init__(self) -> None:
        val = self.rfi_amplitude_multiplier
        if (
            type(val) not in (int, float)
            or not math.isfinite(val)
            or not 0 <= val <= 1
        ):
            raise ValueError("rfi_amplitude_multiplier must be in [0, 1].")
        if not math.isfinite(self.pd_scale_delta) or not (
            0.0 <= self.pd_scale_delta < 0.8
        ):
            raise ValueError("pd_scale_delta must be in [0, 0.8).")
        if not math.isfinite(self.action_delay_prob) or not (
            0.0 <= self.action_delay_prob <= 1.0
        ):
            raise ValueError("action_delay_prob must be in [0, 1].")

    def build(self, env) -> WholeBodyAmpAction:
        return WholeBodyAmpAction(self, env)


class WholeBodyAmpAction(ActionTerm):
    """mjlab ActionTerm wrapping WholeBodyJointController for 29-DoF AMP."""

    def __init__(self, cfg: WholeBodyAmpActionCfg, env) -> None:
        super().__init__(cfg, env)
        limits = self._entity.data.soft_joint_pos_limits[0]
        self.controller = WholeBodyJointController(
            self._entity.joint_names,
            limits[:, 0],
            limits[:, 1],
            env.num_envs,
            env.device,
            action_scale=AMP_V6_ACTION_SCALE if cfg.v6 else AMP_DEFAULT_ACTION_SCALE,
        )
        env.amp_controller = self.controller
        env.cat_controller = self.controller

    @property
    def action_dim(self) -> int:
        return 29

    @property
    def raw_action(self) -> Tensor:
        return self.controller.actions

    def process_actions(self, actions: Tensor) -> None:
        self.controller.process_action(actions)

    def apply_actions(self) -> None:
        c = self.controller
        r = self._entity
        q = r.data.joint_pos[:, c.indices]
        v = r.data.joint_vel[:, c.indices]
        noise = (2.0 * torch.rand_like(q) - 1.0) * c.rfi_scale
        torques = c.compute_torques(q, v, rfi=noise)
        native = torch.empty_like(q)
        native[:, c.indices] = torques
        r.set_joint_effort_target(native)

    def reset(self, env_ids=None) -> None:
        if env_ids is None:
            env_ids = torch.arange(self.num_envs, device=self.device)
        c = self.controller
        c.reset(env_ids)
        n = len(env_ids)
        s = c.dr_strength
        delta = self.cfg.pd_scale_delta * s
        c.kp_scale[env_ids] = (
            1.0 + (2.0 * torch.rand(n, 1, device=self.device) - 1.0) * delta
            if self.cfg.random_pd and delta > 0.0
            else 1.0
        )
        c.kd_scale[env_ids] = (
            1.0 + (2.0 * torch.rand(n, 1, device=self.device) - 1.0) * delta
            if self.cfg.random_pd and delta > 0.0
            else 1.0
        )
        rfi_mult = self.cfg.rfi_amplitude_multiplier * s
        c.rfi_scale[env_ids] = (
            0.1 * (0.5 + torch.rand(n, 29, device=self.device)) * c.limits * rfi_mult
            if self.cfg.random_rfi and rfi_mult > 0.0
            else 0.0
        )
        delay_p = self.cfg.action_delay_prob * s
        c.delayed[env_ids] = (
            torch.rand(n, device=self.device) < delay_p if delay_p > 0.0 else False
        )
