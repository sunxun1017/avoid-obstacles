"""Runtime 50 Hz inference adapter for ``RecurrentFieldWorldModel``.

This module manages per-environment recurrent hidden states, 10 Hz sensor age
counters, ego-frame step deltas, pre-handoff warmup stepping, and assembly of
standard 162-dim CAT actor observations without importing any simulator package.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import Tensor

from embodied_learning.perception.local_sensor_encoding import (
    compute_local_goal_features,
    compute_local_step_delta,
)
from embodied_learning.policies.field_world_model import (
    DEFAULT_MAX_SENSOR_AGE_STEPS,
    RecurrentFieldWorldModel,
    RFWMState,
    RFWMStepOutput,
    postprocess_predicted_field,
)

NON_FIELD_ACTOR_DIM = 85


@dataclass(frozen=True)
class RFWMAdapterConfig:
    """Configuration for 50 Hz stateful RFWM inference."""

    max_sensor_age_steps: int = DEFAULT_MAX_SENSOR_AGE_STEPS
    max_goal_dist: float = 5.0
    deterministic: bool = True
    postprocess_field: bool = True

    def __post_init__(self) -> None:
        if self.max_sensor_age_steps < 1:
            raise ValueError("max_sensor_age_steps must be >= 1.")
        if self.max_goal_dist <= 0.0:
            raise ValueError("max_goal_dist must be positive.")


class CatRFWMAdapter:
    """Stateful batched adapter turning sensor ticks into 162-dim CAT inputs."""

    def __init__(
        self,
        model: RecurrentFieldWorldModel,
        *,
        num_envs: int,
        device: str | torch.device,
        config: RFWMAdapterConfig | None = None,
    ) -> None:
        if num_envs < 1:
            raise ValueError("num_envs must be >= 1.")
        self.model = model
        self.num_envs = num_envs
        self.device = torch.device(device)
        self.config = config or RFWMAdapterConfig()

        self.state: RFWMState = self.model.init_state(num_envs, self.device)
        self.prev_pos_xy = torch.zeros(
            num_envs, 2, dtype=torch.float32, device=self.device
        )
        self.prev_yaw = torch.zeros(
            num_envs, dtype=torch.float32, device=self.device
        )
        self.has_prev = torch.zeros(num_envs, dtype=torch.bool, device=self.device)
        self.steps_since_scan = torch.full(
            (num_envs,),
            self.config.max_sensor_age_steps,
            dtype=torch.long,
            device=self.device,
        )

    def reset(self, env_ids: Tensor | None = None) -> None:
        """Reset hidden states and pose memory for selected environment slots."""
        if env_ids is None:
            self.state.hidden.zero_()
            self.prev_pos_xy.zero_()
            self.prev_yaw.zero_()
            self.has_prev.zero_()
            self.steps_since_scan.fill_(self.config.max_sensor_age_steps)
            return

        if env_ids.numel() == 0:
            return
        self.state.hidden[env_ids] = 0.0
        self.prev_pos_xy[env_ids] = 0.0
        self.prev_yaw[env_ids] = 0.0
        self.has_prev[env_ids] = False
        self.steps_since_scan[env_ids] = self.config.max_sensor_age_steps

    @torch.no_grad()
    def step(
        self,
        raw_actor_obs: Tensor,
        *,
        root_pos_xy: Tensor,
        root_yaw: Tensor,
        goal_xy: Tensor,
        sensor_image: Tensor | None,
        sensor_valid: Tensor,
        step_delta_override: Tensor | None = None,
        actions: Tensor | None = None,
    ) -> tuple[Tensor, RFWMStepOutput]:
        """Advance RFWM one 50 Hz step and return ``(actor_162, step_out)``.

        Args:
            raw_actor_obs: CAT actor tensor with at least the leading 85
                non-field dimensions ``[B, >=85]``.
            root_pos_xy: Base XY world coordinates ``[B, 2]``.
            root_yaw: Base world yaw in radians ``[B]``.
            goal_xy: Local subgoal world XY coordinates ``[B, 2]``.
            sensor_image: Optional 2-channel sensor batch ``[B, 2, H, W]``.
            sensor_valid: Boolean mask ``[B]`` marking fresh sensor ticks.
            step_delta_override: Optional pre-corrupted ``[B, 4]`` ego delta.
            actions: Optional executed action ``[B, 12]`` for WM heads.

        Returns:
            Tuple ``(assembled_actor_162, step_out)`` preserving
            ``raw_actor_obs[:, :85]`` verbatim.
        """
        if (
            raw_actor_obs.ndim != 2
            or raw_actor_obs.shape[0] != self.num_envs
            or raw_actor_obs.shape[1] < NON_FIELD_ACTOR_DIM
        ):
            raise ValueError(
                f"raw_actor_obs must have shape [{self.num_envs}, >=85]."
            )

        if step_delta_override is not None:
            if step_delta_override.shape != (self.num_envs, 4):
                raise ValueError("step_delta_override must have shape [B, 4].")
            step_delta = step_delta_override.to(torch.float32)
        else:
            step_delta = compute_local_step_delta(
                self.prev_pos_xy,
                self.prev_yaw,
                root_pos_xy,
                root_yaw,
            )
            if not self.has_prev.all():
                identity = torch.tensor(
                    [0.0, 0.0, 0.0, 1.0],
                    dtype=torch.float32,
                    device=self.device,
                )
                step_delta = torch.where(
                    self.has_prev[:, None], step_delta, identity
                )

        goal_feats = compute_local_goal_features(
            root_pos_xy,
            root_yaw,
            goal_xy,
            max_dist=self.config.max_goal_dist,
        )
        non_field = raw_actor_obs[:, :NON_FIELD_ACTOR_DIM].to(torch.float32)
        proprio = torch.cat((non_field, goal_feats), dim=-1)

        self.steps_since_scan = torch.where(
            sensor_valid,
            torch.zeros_like(self.steps_since_scan),
            self.steps_since_scan + 1,
        )
        sensor_age = (
            self.steps_since_scan.to(torch.float32)
            / float(self.config.max_sensor_age_steps)
        ).clamp(0.0, 1.0)

        step_out, next_state = self.model.step(
            proprio,
            step_delta,
            sensor_image,
            sensor_valid,
            sensor_age,
            self.state,
            actions=actions,
            deterministic=self.config.deterministic,
        )
        self.state = RFWMState(hidden=next_state.hidden.detach())
        self.prev_pos_xy.copy_(root_pos_xy.to(torch.float32))
        self.prev_yaw.copy_(root_yaw.to(torch.float32))
        self.has_prev.fill_(True)

        field_77 = (
            postprocess_predicted_field(step_out.field_pred)
            if self.config.postprocess_field
            else step_out.field_pred
        )
        assembled = torch.cat((non_field, field_77), dim=-1)
        return assembled, step_out

    @torch.no_grad()
    def warmup_step(
        self,
        raw_actor_obs: Tensor,
        *,
        root_pos_xy: Tensor,
        root_yaw: Tensor,
        goal_xy: Tensor,
        sensor_image: Tensor | None,
        sensor_valid: Tensor,
        step_delta_override: Tensor | None = None,
    ) -> RFWMStepOutput:
        """Advance recurrent memory during pre-handoff walking ticks."""
        _, step_out = self.step(
            raw_actor_obs,
            root_pos_xy=root_pos_xy,
            root_yaw=root_yaw,
            goal_xy=goal_xy,
            sensor_image=sensor_image,
            sensor_valid=sensor_valid,
            step_delta_override=step_delta_override,
        )
        return step_out

    @staticmethod
    def stage_b_extra(step_out: RFWMStepOutput) -> Tensor:
        """Extract 37-dim ``[z_t(32), root_vel(3), contact_prob(2)]`` features."""
        contact_prob = torch.sigmoid(step_out.feet_contact_logits)
        return torch.cat(
            (step_out.latent, step_out.root_vel_pred, contact_prob), dim=-1
        ).detach()
