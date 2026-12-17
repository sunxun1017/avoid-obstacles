"""Bidirectional handoff between CAT traversal and Unitree walk/stand experts."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from enum import Enum

import torch
from torch import Tensor

from embodied_learning.policies.cat_unitree_isaac import native_joint_values


class ExpertMode(str, Enum):
    """Low-level expert driving the robot in a given episode slot."""

    CAT_TRAVERSAL = "cat_traversal"
    UNITREE_WALK = "unitree_walk"
    UNITREE_STAND = "unitree_stand"


_MODE_CODES = {
    ExpertMode.CAT_TRAVERSAL: 0,
    ExpertMode.UNITREE_WALK: 1,
    ExpertMode.UNITREE_STAND: 2,
}


@dataclass(frozen=True)
class HandoffConfig:
    """Blending, rate-limit, braking, and indoor standing acceptance parameters."""

    blend_steps: int = 10
    target_delta_rad: float = 0.06
    ramp_steps: int = 40
    stand_min_head_clearance_m: float = 1.38
    stand_enter_linear_m_s: float = 0.20
    stand_enter_angular_rad_s: float = 0.60
    stand_dwell_steps: int = 5

    def __post_init__(self) -> None:
        if self.blend_steps < 1:
            raise ValueError("blend_steps must be >= 1.")
        if self.target_delta_rad <= 0:
            raise ValueError("target_delta_rad must be positive.")
        if self.ramp_steps < 1:
            raise ValueError("ramp_steps must be >= 1.")


class BidirectionalHandoffMixer:
    """Track per-slot expert modes, target/PD blend weights, and braking ramps."""

    def __init__(
        self,
        num_envs: int,
        device: str | torch.device,
        config: HandoffConfig | None = None,
    ) -> None:
        self.config = config or HandoffConfig()
        self.num_envs = num_envs
        self.device = torch.device(device)
        self.mode = torch.full(
            (num_envs,),
            _MODE_CODES[ExpertMode.UNITREE_WALK],
            dtype=torch.int64,
            device=self.device,
        )
        self.unitree_weight = torch.ones(
            num_envs, dtype=torch.float32, device=self.device
        )
        self.transitioning = torch.zeros(
            num_envs, dtype=torch.bool, device=self.device
        )
        self.ramp_step = torch.zeros(num_envs, dtype=torch.int32, device=self.device)
        self.ramp_start_cmd = torch.zeros(
            (num_envs, 3), dtype=torch.float32, device=self.device
        )
        self.ramping = torch.zeros(num_envs, dtype=torch.bool, device=self.device)

    @staticmethod
    def _target_weight_for_mode(mode_codes: Tensor) -> Tensor:
        return (mode_codes != _MODE_CODES[ExpertMode.CAT_TRAVERSAL]).to(
            torch.float32
        )

    def reset(
        self,
        slot_ids: Tensor | None = None,
        initial_mode: ExpertMode = ExpertMode.UNITREE_WALK,
    ) -> None:
        """Reset mode, weight, and ramp state for the requested slots."""
        if slot_ids is None:
            slot_ids = torch.arange(self.num_envs, device=self.device)
        code = _MODE_CODES[initial_mode]
        weight = 0.0 if initial_mode is ExpertMode.CAT_TRAVERSAL else 1.0
        self.mode[slot_ids] = code
        self.unitree_weight[slot_ids] = weight
        self.transitioning[slot_ids] = False
        self.ramp_step[slot_ids] = 0
        self.ramp_start_cmd[slot_ids] = 0.0
        self.ramping[slot_ids] = False

    def set_modes(
        self, target_modes: Tensor, mask: Tensor | None = None
    ) -> None:
        """Update requested per-slot expert modes (int64 codes or masked subset)."""
        if mask is None:
            self.mode.copy_(target_modes)
        else:
            self.mode = torch.where(mask, target_modes, self.mode)
        cat_active = self.mode == _MODE_CODES[ExpertMode.CAT_TRAVERSAL]
        self.ramping[cat_active] = False
        self.ramp_step[cat_active] = 0
        self.ramp_start_cmd[cat_active] = 0.0

    def step_blend(self) -> Tensor:
        """Advance unitree_weight toward current target modes and return weight."""
        target = self._target_weight_for_mode(self.mode)
        step_size = 1.0 / self.config.blend_steps
        previous = self.unitree_weight.clone()
        delta = (target - previous).clamp(-step_size, step_size)
        updated = (previous + delta).clamp(0.0, 1.0)
        self.unitree_weight.copy_(updated)
        self.transitioning.copy_(updated != previous)
        return self.unitree_weight

    def start_ramp_brake(
        self, mask: Tensor, current_commands: Tensor
    ) -> None:
        """Begin linear command ramp-down to zero for newly masked slots."""
        self.ramp_start_cmd = torch.where(
            mask[:, None], current_commands, self.ramp_start_cmd
        )
        self.ramp_step = torch.where(mask, 0, self.ramp_step)
        self.ramping = self.ramping | mask

    def apply_ramp(self, commands: Tensor) -> Tensor:
        """Return commands after braking ramp and zero-velocity stand override."""
        remaining = (
            1.0
            - self.ramp_step.to(torch.float32) / float(self.config.ramp_steps)
        ).clamp(0.0, 1.0)
        ramped = self.ramp_start_cmd * remaining[:, None]
        effective = torch.where(self.ramping[:, None], ramped, commands)
        stand_mask = self.mode == _MODE_CODES[ExpertMode.UNITREE_STAND]
        effective = torch.where(stand_mask[:, None], 0.0, effective)
        advance = self.ramping & (self.ramp_step < self.config.ramp_steps)
        self.ramp_step.add_(advance.to(torch.int32))
        return effective

    def mix_targets(
        self, previous: Tensor, cat_targets: Tensor, unitree_targets: Tensor
    ) -> Tensor:
        """Interpolate targets and apply delta clamp during multi-step blends."""
        target = torch.lerp(
            cat_targets, unitree_targets, self.unitree_weight[:, None]
        )
        if self.config.blend_steps == 1:
            return target
        limit = self.config.target_delta_rad
        limited = previous + (target - previous).clamp(-limit, limit)
        return torch.where(self.transitioning[:, None], limited, target)

    def mix_gains(
        self,
        cat_kp: Tensor,
        cat_kd: Tensor,
        unitree_kp: Tensor,
        unitree_kd: Tensor,
    ) -> tuple[Tensor, Tensor]:
        """Interpolate per-slot Kp/Kd gains in common joint order."""
        weight = self.unitree_weight[:, None]
        return (
            torch.lerp(cat_kp, unitree_kp, weight),
            torch.lerp(cat_kd, unitree_kd, weight),
        )

    @staticmethod
    def sync_cat_effective_action(
        previous_targets: Tensor, executed_targets: Tensor
    ) -> Tensor:
        """Recover CAT's bounded 12-DoF leg increment from executed targets."""
        return ((executed_targets[:, :12] - previous_targets[:, :12]) / 0.5).clamp(
            -1.0, 1.0
        )

    @staticmethod
    def sync_unitree_last_action(
        executed_targets: Tensor, offset: Tensor, scale: Tensor
    ) -> Tensor:
        """Recover Unitree's 29-DoF action representation from executed targets."""
        return (executed_targets - offset) / scale


class MultiExpertHandoffActor:
    """Coordinate CAT traversal and Unitree walk/stand inside obstacle scenes."""

    def __init__(
        self,
        env,
        cat_actor,
        make_unitree_adapter: Callable[[], object],
        config: HandoffConfig | None = None,
    ) -> None:
        self.config = config or HandoffConfig()
        self.native = env.unwrapped
        self.controller = self.native.cat_controller
        self.robot = self.native.scene["robot"]
        self.cat_actor = cat_actor
        self.cat_kp = self.controller.kp.clone()
        self.cat_kd = self.controller.kd.clone()
        self.unitree = make_unitree_adapter()
        self.unitree_kp = self.controller.kp.clone()
        self.unitree_kd = self.controller.kd.clone()
        self.controller.kp = self.cat_kp.repeat(env.num_envs, 1)
        self.controller.kd = self.cat_kd.repeat(env.num_envs, 1)

        self.mixer = BidirectionalHandoffMixer(
            env.num_envs, env.device, self.config
        )
        self.commands = torch.zeros(
            (env.num_envs, 3), dtype=torch.float32, device=env.device
        )
        self.last_target_jump_rad = torch.zeros(
            env.num_envs, dtype=torch.float32, device=env.device
        )

        process_cat = self.controller.process_action
        self._base_process_action = process_cat

        def process_mixed(actions: Tensor) -> None:
            previous = self.controller.targets.clone()
            process_cat(actions)
            cat_targets = self.controller.targets.clone()
            targets = self.mixer.mix_targets(
                previous, cat_targets, self.unitree.pending_target
            )
            self.last_target_jump_rad.copy_(
                (targets - previous).abs().amax(dim=-1)
            )
            effective = self.mixer.sync_cat_effective_action(previous, targets)
            blended = (self.mixer.unitree_weight > 0.0) | self.mixer.transitioning
            self.controller.actions.copy_(
                torch.where(blended[:, None], effective, actions)
            )
            self.controller.targets.copy_(targets)
            kp, kd = self.mixer.mix_gains(
                self.cat_kp, self.cat_kd, self.unitree_kp, self.unitree_kd
            )
            self.controller.kp.copy_(kp)
            self.controller.kd.copy_(kd)

        self.controller.process_action = process_mixed

    def restore(self) -> None:
        """Restore original CAT controller hook and 1D PD gain tensors."""
        self.controller.process_action = self._base_process_action
        self.controller.kp = self.cat_kp.clone()
        self.controller.kd = self.cat_kd.clone()

    def set_modes(
        self, target_modes: Tensor, mask: Tensor | None = None
    ) -> None:
        self.mixer.set_modes(target_modes, mask)

    def start_ramp_brake(
        self, mask: Tensor, current_commands: Tensor | None = None
    ) -> None:
        cmds = self.commands if current_commands is None else current_commands
        self.mixer.start_ramp_brake(mask, cmds)

    def set_commands(self, commands: Tensor) -> None:
        self.commands.copy_(commands)

    def initialize_episodes(
        self,
        slot_ids: Tensor | None = None,
        initial_mode: ExpertMode = ExpertMode.UNITREE_WALK,
    ) -> None:
        """Align joint state, PD gains, and action histories to initial_mode."""
        if slot_ids is None:
            slot_ids = torch.arange(self.native.num_envs, device=self.native.device)
        self.mixer.reset(slot_ids, initial_mode=initial_mode)
        if initial_mode is ExpertMode.CAT_TRAVERSAL:
            default_q = self.controller.default
            kp, kd = self.cat_kp, self.cat_kd
        else:
            default_q = self.unitree.default
            kp, kd = self.unitree_kp, self.unitree_kd
        nominal = native_joint_values(
            default_q[None].repeat(len(slot_ids), 1), self.controller.indices
        )
        self.robot.write_joint_state_to_sim(
            nominal, torch.zeros_like(nominal), env_ids=slot_ids
        )
        self.controller.targets[slot_ids] = default_q
        self.controller.kp[slot_ids] = kp
        self.controller.kd[slot_ids] = kd
        self.controller.actions[slot_ids] = 0.0
        self.controller.last_actions[slot_ids] = 0.0
        self.controller.last_last_actions[slot_ids] = 0.0
        self.unitree.pending_target[slot_ids] = default_q
        self.unitree.last_action[slot_ids] = 0.0
        self.unitree.history.frames[slot_ids] = 0.0
        self.commands[slot_ids] = 0.0
        self.last_target_jump_rad[slot_ids] = 0.0
        self.native.sim.forward()
        self.native.sim.sense()
        self.native.cat_state._key = None

    def predict(self, observations) -> Tensor:
        """Advance blend weight, keep both experts warm, and return CAT action."""
        self.mixer.step_blend()
        synced_last = self.mixer.sync_unitree_last_action(
            self.controller.targets, self.unitree.offset, self.unitree.scale
        )
        self.unitree.last_action.copy_(synced_last)
        effective_cmds = self.mixer.apply_ramp(self.commands)
        self.unitree.predict_velocity(effective_cmds)
        return self.cat_actor.predict(observations)


__all__ = [
    "BidirectionalHandoffMixer",
    "ExpertMode",
    "HandoffConfig",
    "MultiExpertHandoffActor",
]
