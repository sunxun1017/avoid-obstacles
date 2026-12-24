"""Pretrain the mean action on causal, specialist-specific control labels."""

from __future__ import annotations

import math

import torch
from torch import Tensor, nn


class ActionCloning:
    """Retain a supervised anchor during PPO to limit immediate forgetting."""

    def __init__(self, obs: Tensor, targets: Tensor, phases: Tensor) -> None:
        if (
            obs.shape[0] != len(phases)
            or targets.shape != (len(obs), 29)
            or not len(obs)
        ):
            raise ValueError("Misaligned BC rows.")
        self.obs = obs
        self.targets = targets
        self.phases = phases
        # Rebalance short obstacle phases and flat counterexamples while
        # retaining the approach, braking and terminal support examples.
        weights = obs.new_tensor([0.35, 0.15, 0.15, 0.15, 0.20])
        counts = torch.bincount(phases, minlength=5)
        if (counts == 0).any():
            raise ValueError("Missing BC phase.")
        self.prob = (weights / counts)[phases]

    def indices(self, size: int) -> Tensor:
        """Draw training rows with replacement."""
        return torch.multinomial(self.prob, size, replacement=True)

    def loss(
        self, actor: nn.Module, idx: Tensor, *, augment: bool = False
    ) -> Tensor:
        """Measure normalized action error without training the noise head."""
        x = self.inputs[idx]
        if augment:
            # Limit reliance on copying the previous action exactly.
            x = x.clone()
            x[:, :64] += torch.randn_like(x[:, :64]) * 0.025
            x[:, 64:93] += torch.randn_like(x[:, 64:93]) * 0.12
        return (actor(x) - self.targets[idx]).square().mean()

    def prepare(self, ac: nn.Module, steps: int) -> dict[str, float]:
        """Cache normalized observations. Zero steps rebuilds the resume cache."""
        if steps:
            ac.obs_normalizer.update(self.obs)
            # Static demonstrations underestimate the spread of perturbed
            # states, especially lateral, upper-body and previous actions.
            var = ac.obs_normalizer.var
            var[:35].clamp_min_(0.10**2)
            var[35:64].clamp_min_(0.55**2)
            var[64:93].clamp_min_(0.18**2)
            var[93:].clamp_min_(0.04**2)
        self.inputs = ac.obs_normalizer.normalize(self.obs)
        if not steps:
            return {}
        opt = torch.optim.AdamW(ac.actor.parameters(), lr=0.001, weight_decay=0.0001)
        probe = self.indices(4096)
        with torch.no_grad():
            before = float(self.loss(ac.actor, probe))
        for i in range(steps):
            opt.param_groups[0]["lr"] = (
                0.00005 + 0.00095 * (1 + math.cos(math.pi * i / steps)) / 2
            )
            error = self.loss(ac.actor, self.indices(1024), augment=True)
            opt.zero_grad(set_to_none=True)
            error.backward()
            nn.utils.clip_grad_norm_(ac.actor.parameters(), 1.0)
            opt.step()
        with torch.no_grad():
            after = float(self.loss(ac.actor, probe))
            scores = {
                f"phase_{j}_mse": float(
                    self.loss(ac.actor, torch.where(self.phases == j)[0])
                )
                for j in range(5)
            }
        if not math.isfinite(after) or after >= before:
            raise ValueError(f"BC did not reduce action MSE: {before} -> {after}")
        return dict(steps=steps, before=before, after=after, **scores)
