"""Progress and one-shot passage rewards for the opt-in G1 v6 comparison."""

from __future__ import annotations

import torch
from torch import Tensor


class ProgressReward:
    """Track only new distance records, not repeated sway across the same point."""

    def __init__(self, n: int, boxes: int, device: torch.device) -> None:
        self.best = torch.zeros(n, device=device)
        self.pace = torch.zeros_like(self.best)
        self.progress_ratio = torch.zeros_like(self.best)
        self.slow = torch.zeros(n, dtype=torch.long, device=device)
        self.swing = torch.zeros((n, boxes, 2), dtype=torch.bool, device=device)
        self.lead = torch.zeros((n, boxes), dtype=torch.bool, device=device)
        self.recovered = torch.zeros_like(self.lead)

    def reset(self, ids: Tensor, distance: Tensor) -> None:
        """Clear just the slots that started another episode."""
        self.best[ids] = distance
        self.pace[ids] = 0
        self.slow[ids] = 0
        self.progress_ratio[ids] = 0
        self.swing[ids] = False
        self.lead[ids] = False
        self.recovered[ids] = False

    def motion(
        self,
        distance: Tensor,
        safe: Tensor,
        *,
        braking: float,
        target_step: float | Tensor,
    ) -> tuple[Tensor, Tensor, Tensor]:
        """Return task shaping, style multiplier and sustained stall indication."""
        gain = (self.best - distance).clamp_min(0)
        torch.minimum(self.best, distance, out=self.best)
        # Around 0.4 s at 50 Hz. Permit normal within-stride velocity peaks.
        ratio = gain / target_step
        self.pace.lerp_(ratio.clamp_max(3.0), 0.05)
        moving = (distance > braking) & safe
        slow = moving & (self.pace < 0.20)
        self.slow = torch.where(slow, self.slow + 1, 0)
        stalled = self.slow >= 35
        # Credit progress as it happens, without paying for the same metres twice.
        self.progress_ratio = ratio * moving
        reward = 0.55 * ratio.clamp_max(1.5) * moving
        reward -= 0.12 * stalled
        gate = ((self.pace - 0.1) / 0.9).clamp(0.0, 1.0) * safe
        return reward, gate, stalled

    def passage(
        self,
        boxes: Tensor,
        aux: dict[str, Tensor],
        events: dict[str, Tensor],
        cleared: Tensor,
        waist: Tensor,
    ) -> tuple[Tensor, dict[str, Tensor]]:
        """Reward both swings, full lead-foot passage and upright roof recovery."""
        low = boxes[..., :3] - boxes[..., 3:]
        high = boxes[..., :3] + boxes[..., 3:]
        valid = (boxes[..., 3] > 0) & events["safe_progress"][:, None]
        bar = valid & (low[..., 2] <= 0.60)
        # Each bound covers all seven capsules of that foot.
        rear, front, sole = aux["foot_bounds"].unbind(-1)
        above = (
            bar[..., None]
            & (front[:, None] >= low[..., 0:1])
            & (rear[:, None] <= high[..., 0:1])
            & (sole[:, None] > high[..., 2:3] + 0.01)
        )
        first = bar & (rear.amax(dim=1, keepdim=True) > high[..., 0])
        upright = (aux["pelvis_z"] >= 0.72) & (waist.abs() <= 0.25)
        exit_stand = (
            valid
            & (low[..., 2] > 0.60)
            & cleared
            & (aux["root_xy"][:, :1] > high[..., 0])
            & upright[:, None]
        )
        swing = (above & ~self.swing).sum(dim=(1, 2))
        lead = (first & ~self.lead).sum(dim=1)
        recovered = (exit_stand & ~self.recovered).sum(dim=1)
        self.swing |= above
        self.lead |= first
        self.recovered |= exit_stand
        # Entry, continuous headroom and complete clearance remain in v6.
        roof = events["safe_progress"] & events["under_roof"]
        clearance = (aux["head_sdf"] / 0.04).clamp(0.0, 1.0)
        reward = (
            0.5 * swing
            + 1.0 * lead
            + 2.0 * events["cleared_count"]
            + 1.5 * recovered
            + 0.20 * roof * clearance * self.pace.clamp_max(1.0)
        )
        return reward, dict(
            swing_clearance=swing,
            lead_foot_clear=lead,
            roof_recovery=recovered,
        )
