"""Adversarial Motion Prior (AMP) discriminator, normalizer, and replay buffer.

Implements Peng et al. (2021) least-squares AMP with expert gradient penalty
and running empirical feature normalization, independent of any simulator.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
from torch import Tensor, nn

from embodied_learning.data.amp_features import AMP_FRAME_DIM
from embodied_learning.data.amp_motion_bank import AMP_CONTEXT_NAMES


@dataclass(frozen=True)
class AmpConfig:
    """Hyperparameters for AMP style discriminator and reward blending."""

    frame_dim: int = AMP_FRAME_DIM
    style_reward_weight: float = 0.5
    task_reward_weight: float = 0.5
    discriminator_lr: float = 1e-4
    grad_penalty_weight: float = 10.0
    logit_reg_weight: float = 0.05
    weight_decay: float = 1e-4
    replay_buffer_size: int = 200_000
    disc_batch_size: int = 512
    disc_updates_per_iter: int = 2
    disc_hidden_dims: tuple[int, ...] = (1024, 512)
    input_noise_std: float = 0.0
    category_weights: dict[str, float] | None = None
    contextual: bool = False
    style_softplus_tau: float = 0.0  # Zero preserves the hard floor in old runs.
    disc_target_loss: float = 0.0  # Zero disables adversarial loss gating.

    def __post_init__(self) -> None:
        if not math.isfinite(self.disc_target_loss) or self.disc_target_loss < 0.0:
            raise ValueError("disc_target_loss must be finite and nonnegative.")
        if not math.isfinite(self.style_softplus_tau) or self.style_softplus_tau < 0:
            raise ValueError(
                "AMP Softplus temperature must be finite and nonnegative."
            )
        if self.frame_dim < 1:
            raise ValueError("frame_dim must be positive.")
        if not (
            math.isfinite(self.style_reward_weight)
            and self.style_reward_weight >= 0.0
            and math.isfinite(self.task_reward_weight)
            and self.task_reward_weight >= 0.0
        ):
            raise ValueError("AMP reward weights must be finite and nonnegative.")
        if not math.isfinite(self.discriminator_lr) or self.discriminator_lr <= 0.0:
            raise ValueError("discriminator_lr must be positive.")
        if (
            not math.isfinite(self.grad_penalty_weight)
            or self.grad_penalty_weight < 0.0
        ):
            raise ValueError("grad_penalty_weight must be nonnegative.")
        if self.replay_buffer_size < 1 or self.disc_batch_size < 1:
            raise ValueError("Buffer and batch sizes must be >= 1.")
        if not self.disc_hidden_dims or any(d < 1 for d in self.disc_hidden_dims):
            raise ValueError("disc_hidden_dims must contain positive integers.")
        if not math.isfinite(self.input_noise_std) or self.input_noise_std < 0.0:
            raise ValueError("input_noise_std must be finite and nonnegative.")


class RunningFeatureNormalizer(nn.Module):
    """Streaming mean/variance normalizer stored inside AMP checkpoints."""

    def __init__(self, dim: int, clip_val: float = 10.0, eps: float = 1e-4) -> None:
        super().__init__()
        self.dim = dim
        self.clip_val = clip_val
        self.eps = eps
        self.register_buffer("mean", torch.zeros(dim, dtype=torch.float32))
        self.register_buffer("var", torch.ones(dim, dtype=torch.float32))
        self.register_buffer("count", torch.tensor(eps, dtype=torch.float32))

    @torch.no_grad()
    def update(self, x: Tensor) -> None:
        if x.numel() == 0:
            return
        flat = x.reshape(-1, self.dim).to(dtype=torch.float32)
        batch_count = float(flat.shape[0])
        batch_mean = flat.mean(dim=0)
        batch_var = flat.var(dim=0, unbiased=False)

        delta = batch_mean - self.mean
        total_count = self.count + batch_count
        new_mean = self.mean + delta * (batch_count / total_count)
        m_a = self.var * self.count
        m_b = batch_var * batch_count
        m2 = m_a + m_b + delta.square() * (self.count * batch_count / total_count)
        self.mean.copy_(new_mean)
        self.var.copy_((m2 / total_count).clamp_min(self.eps))
        self.count.copy_(total_count)

    def normalize(self, x: Tensor) -> Tensor:
        std = torch.sqrt(self.var + self.eps)
        return ((x - self.mean) / std).clamp(-self.clip_val, self.clip_val)


class AmpReplayBuffer:
    """Ring buffer of recent policy (s_t, s_{t+1}) transitions for AMP training."""

    def __init__(
        self, capacity: int, frame_dim: int, device: str | torch.device
    ) -> None:
        self.capacity = capacity
        self.frame_dim = frame_dim
        self.device = torch.device(device)
        self.s_t = torch.zeros(
            (capacity, frame_dim), dtype=torch.float32, device=self.device
        )
        self.s_next = torch.zeros(
            (capacity, frame_dim), dtype=torch.float32, device=self.device
        )
        self.context = torch.zeros(capacity, dtype=torch.long, device=self.device)
        self._sample_weights: Tensor | None = None
        self.size = 0
        self.cursor = 0

    @torch.no_grad()
    def insert(
        self, s_t: Tensor, s_next: Tensor, context: Tensor | None = None
    ) -> None:
        flat_t = s_t.reshape(-1, self.frame_dim).to(
            device=self.device, dtype=torch.float32
        )
        flat_n = s_next.reshape(-1, self.frame_dim).to(
            device=self.device, dtype=torch.float32
        )
        n = flat_t.shape[0]
        if len(flat_n) != n or (context is not None and context.shape != (n,)):
            raise ValueError("Expected aligned AMP transition and context batches.")
        if n == 0:
            return
        self._sample_weights = None
        labels = (
            torch.zeros(n, dtype=torch.long, device=self.device)
            if context is None
            else context
        )
        if n >= self.capacity:
            self.s_t.copy_(flat_t[-self.capacity :])
            self.s_next.copy_(flat_n[-self.capacity :])
            self.context.copy_(labels[-self.capacity :])
            self.size = self.capacity
            self.cursor = 0
            return
        end = self.cursor + n
        if end <= self.capacity:
            self.s_t[self.cursor : end].copy_(flat_t)
            self.s_next[self.cursor : end].copy_(flat_n)
            self.context[self.cursor : end].copy_(labels)
        else:
            first = self.capacity - self.cursor
            self.s_t[self.cursor :].copy_(flat_t[:first])
            self.s_next[self.cursor :].copy_(flat_n[:first])
            self.context[self.cursor :].copy_(labels[:first])
            rem = n - first
            self.s_t[:rem].copy_(flat_t[first:])
            self.s_next[:rem].copy_(flat_n[first:])
            self.context[:rem].copy_(labels[first:])
        self.cursor = end % self.capacity
        self.size = min(self.capacity, self.size + n)

    def sample(self, batch_size: int) -> tuple[Tensor, Tensor]:
        if self.size == 0:
            raise RuntimeError("Cannot sample from an empty AmpReplayBuffer.")
        idx = torch.randint(0, self.size, (batch_size,), device=self.device)
        return self.s_t[idx], self.s_next[idx]

    def sample_with_context(self, batch_size: int) -> tuple[Tensor, Tensor, Tensor]:
        """Give each observed context equal probability, including rare obstacles."""
        if self.size == 0:
            raise RuntimeError("Cannot sample from an empty AmpReplayBuffer.")
        labels = self.context[: self.size]
        if self._sample_weights is None:
            counts = torch.bincount(labels)
            self._sample_weights = counts[labels].float().reciprocal()
        idx = torch.multinomial(self._sample_weights, batch_size, replacement=True)
        return self.s_t[idx], self.s_next[idx], labels[idx]


class AmpDiscriminator(nn.Module):
    """Least-squares AMP discriminator over normalized (s_t, s_{t+1}) pairs."""

    def __init__(self, config: AmpConfig) -> None:
        super().__init__()
        self.config = config
        self.normalizer = RunningFeatureNormalizer(config.frame_dim)

        layers: list[nn.Module] = []
        in_dim = 2 * config.frame_dim
        for hidden in config.disc_hidden_dims:
            layers.append(nn.Linear(in_dim, hidden))
            layers.append(nn.ELU())
            in_dim = hidden
        self.trunk = nn.Sequential(*layers)
        self.head = nn.Linear(
            in_dim, len(AMP_CONTEXT_NAMES) if config.contextual else 1
        )
        nn.init.uniform_(self.head.weight, -0.05, 0.05)
        nn.init.zeros_(self.head.bias)

    def _encode(self, s_t: Tensor, s_next: Tensor) -> Tensor:
        z_t = self.normalizer.normalize(s_t)
        z_next = self.normalizer.normalize(s_next)
        return torch.cat([z_t, z_next], dim=-1)

    def _score(self, encoded: Tensor, context: Tensor | None) -> Tensor:
        logits = self.head(self.trunk(encoded))
        if not self.config.contextual:
            return logits
        if context is None or context.shape != logits.shape[:-1]:
            raise ValueError(
                "A matching AMP context is required for each transition."
            )
        return logits.gather(-1, context.unsqueeze(-1))

    def forward(
        self, s_t: Tensor, s_next: Tensor, context: Tensor | None = None
    ) -> Tensor:
        """Return raw discriminator logits [B, 1]."""
        return self._score(self._encode(s_t, s_next), context)

    def _logits_to_style_reward(self, logits: Tensor) -> Tensor:
        score = 1.0 - 0.25 * (logits - 1.0).square()
        tau = self.config.style_softplus_tau
        if tau == 0.0:
            return score.clamp_min(0.0)
        return nn.functional.softplus(score, beta=1.0 / tau).clamp_max(1.0)

    @torch.no_grad()
    def predict_style_reward(
        self,
        s_t: Tensor,
        s_next: Tensor,
        context: Tensor | None = None,
        *,
        hurdle_blend: Tensor | None = None,
    ) -> Tensor:
        """Apply a hard or smoothed zero floor to the least-squares style score."""
        if hurdle_blend is None or not self.config.contextual:
            logits = self.forward(s_t, s_next, context).squeeze(-1)
            return self._logits_to_style_reward(logits)
        if context is None or context.shape != hurdle_blend.shape:
            raise ValueError(
                "Blended style reward requires matching context and weights."
            )
        all_logits = self.head(self.trunk(self._encode(s_t, s_next)))
        all_rewards = self._logits_to_style_reward(all_logits)
        base = all_rewards.gather(-1, context.unsqueeze(-1)).squeeze(-1)
        blended = (1.0 - hurdle_blend) * all_rewards[
            :, 0
        ] + hurdle_blend * all_rewards[:, 2]
        active = (hurdle_blend > 0.0) & (hurdle_blend < 1.0)
        return torch.where(active, blended, base)

    def combine_rewards(self, task_reward: Tensor, style_reward: Tensor) -> Tensor:
        """Linearly blend task reward and AMP style reward."""
        return (
            self.config.task_reward_weight * task_reward
            + self.config.style_reward_weight * style_reward
        )

    def compute_loss(
        self,
        *,
        policy_s_t: Tensor,
        policy_s_next: Tensor,
        expert_s_t: Tensor,
        expert_s_next: Tensor,
        context: Tensor | None = None,
    ) -> tuple[Tensor, dict[str, float]]:
        """Compute LS-GAN AMP loss + expert gradient penalty + logit reg."""
        policy_in = self._encode(policy_s_t, policy_s_next)
        expert_in = self._encode(expert_s_t, expert_s_next).detach()
        if self.config.input_noise_std > 0.0:
            policy_in = (
                policy_in + torch.randn_like(policy_in) * self.config.input_noise_std
            )
            expert_in = (
                expert_in + torch.randn_like(expert_in) * self.config.input_noise_std
            )
        expert_in = expert_in.requires_grad_(True)

        policy_logits = self._score(policy_in, context)
        expert_logits = self._score(expert_in, context)

        expert_loss = (expert_logits - 1.0).square().mean()
        policy_loss = (policy_logits + 1.0).square().mean()
        amp_loss = 0.5 * (expert_loss + policy_loss)

        grad = torch.autograd.grad(
            outputs=expert_logits.sum(),
            inputs=expert_in,
            create_graph=True,
            retain_graph=True,
            only_inputs=True,
        )[0]
        grad_pen = 0.5 * grad.square().sum(dim=-1).mean()
        logit_reg = self.head.weight.square().sum(dim=-1).mean()

        if self.config.disc_target_loss > 0.0:
            floor = 0.65 * self.config.disc_target_loss
            span = max(self.config.disc_target_loss - floor, 1e-6)
            adv_gate = float(
                ((amp_loss.detach() - floor) / span).clamp(0.0, 1.0).item()
            )
        else:
            adv_gate = 1.0

        total_loss = (
            adv_gate * amp_loss
            + self.config.grad_penalty_weight * grad_pen
            + self.config.logit_reg_weight * logit_reg
        )
        metrics = {
            "amp/total_loss": float(total_loss.detach().item()),
            "amp/disc_loss": float(amp_loss.detach().item()),
            "amp/adv_gate": adv_gate,
            "amp/grad_pen": float(grad_pen.detach().item()),
            "amp/expert_logit": float(expert_logits.detach().mean().item()),
            "amp/policy_logit": float(policy_logits.detach().mean().item()),
        }
        return total_loss, metrics
