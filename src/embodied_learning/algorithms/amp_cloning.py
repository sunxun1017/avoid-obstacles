"""Pretrain the mean action on causal, specialist-specific control labels."""

from __future__ import annotations

import math

import torch
from torch import Tensor, nn

from embodied_learning.data.amp_symmetry import mirror_joints, mirror_obs


class ActionCloning:
    """Retain a supervised anchor during PPO to limit immediate forgetting."""

    def __init__(
        self,
        obs: Tensor,
        targets: Tensor,
        phases: Tensor,
        *,
        stage: Tensor | None = None,
        skill_kind: Tensor | None = None,
    ) -> None:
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
        if skill_kind is not None and stage is None:
            raise ValueError("Skill labels require explicit BC stages.")
        if stage is not None:
            # Stage labels change sampling only. Retain the original five phases
            # for comparisons with unmirrored BC diagnostics.
            if (
                stage.shape != (len(obs),)
                or stage.device != obs.device
                or stage.dtype != torch.long
                or ((stage < 0) | (stage > 2)).any()
            ):
                raise ValueError(
                    "Expected a long BC stage vector on the data device."
                )
            weights = obs.new_tensor([0.40, 0.40, 0.20])
            if skill_kind is not None:
                # Split skill mass evenly across bars and roofs regardless of
                # clip duration. Other stages ignore the scene type.
                if (
                    skill_kind.shape != stage.shape
                    or skill_kind.device != stage.device
                    or ((stage == 1) & (skill_kind != 1) & (skill_kind != 2)).any()
                ):
                    raise ValueError(
                        "Expected bar or roof labels for each BC skill."
                    )
                stage = torch.where((stage == 1) & (skill_kind == 2), 3, stage)
                weights = obs.new_tensor([0.40, 0.20, 0.20, 0.20])
            counts = torch.bincount(stage, minlength=len(weights))
            if (counts == 0).any():
                raise ValueError("BC requires all configured stages and skills.")
            self.prob = (weights / counts)[stage]
        self.mirrored = False

    def indices(self, size: int) -> Tensor:
        """Draw training rows with replacement."""
        return torch.multinomial(self.prob, size, replacement=True)

    def loss(
        self, actor: nn.Module, idx: Tensor, *, augment: bool = False
    ) -> Tensor:
        """Measure normalized action error without training the noise head."""
        if self.mirrored:
            # Reflect every sampled row. The mean over pairs keeps the original
            # loss scale and the same number of independent expert examples.
            idx = torch.cat((idx, idx + len(self.obs)))
        x = self.inputs[idx]
        if augment:
            # Limit reliance on copying the previous action exactly.
            noise = torch.zeros_like(x[: len(idx) // 2] if self.mirrored else x)
            noise[:, :64] = torch.randn_like(noise[:, :64]) * 0.025
            noise[:, 64:93] = torch.randn_like(noise[:, 64:93]) * 0.12
            if self.mirrored:
                noise = torch.cat((noise, mirror_obs(noise)))
            x = x + noise
        return (actor(x) - self._labels[idx]).square().mean()

    def prepare(
        self, ac: nn.Module, steps: int, *, mirror: bool = False
    ) -> dict[str, float]:
        """Cache normalized observations. Zero steps rebuilds the resume cache."""
        self.mirrored = mirror
        obs = self.obs
        self._labels = self.targets
        if mirror:
            obs = torch.cat((obs, mirror_obs(obs)))
            self._labels = torch.cat((self.targets, mirror_joints(self.targets)))
        if steps:
            ac.obs_normalizer.update(obs)
            # Static demonstrations underestimate the spread of perturbed
            # states, especially lateral, upper-body and previous actions.
            var = ac.obs_normalizer.var
            var[:35].clamp_min_(0.10**2)
            var[35:64].clamp_min_(0.55**2)
            var[64:93].clamp_min_(0.18**2)
            var[93:].clamp_min_(0.04**2)
        self.inputs = ac.obs_normalizer.normalize(obs)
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
            scores = {}
            for j in range(5):
                idx = torch.where(self.phases == j)[0]
                error = ac.actor(self.inputs[idx]) - self.targets[idx]
                scores[f"phase_{j}_mse"] = float(error.square().mean())
                if mirror:
                    other = idx + len(self.obs)
                    error = ac.actor(self.inputs[other]) - self._labels[other]
                    scores[f"phase_{j}_mirror_mse"] = float(error.square().mean())
        if not math.isfinite(after) or after >= before:
            raise ValueError(f"BC did not reduce action MSE: {before} -> {after}")
        return dict(steps=steps, before=before, after=after, **scores)
