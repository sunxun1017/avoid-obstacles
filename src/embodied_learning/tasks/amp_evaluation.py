"""Checkpoint contracts and first-episode metrics for AMP traversal."""

from __future__ import annotations

from typing import Any

import torch
from torch import Tensor


def traversal_timing(v6: bool) -> dict[str, float]:
    """Allow slower expert pacing, three hurdles and a full terminal hold."""
    return {
        "episode_length_s": 22.0 if v6 else 16.0,
        "target_speed_m_s": 0.45 if v6 else 0.65,
    }


def checkpoint_v6(
    checkpoint: dict[str, Any], *, expected: bool | None = None
) -> bool:
    """Read the environment contract, defaulting unversioned checkpoints to v5."""
    opts = checkpoint.get("extra_metadata", {}).get("env_options", {})
    amp = checkpoint.get("config", {}).get("amp", {})
    contextual = amp.get("contextual", False)
    if "v6" in opts and "contextual" in amp and opts["v6"] != contextual:
        raise ValueError("Checkpoint environment and AMP context flags disagree.")
    v6 = bool(opts.get("v6", contextual))
    if expected is not None and expected != v6:
        raise ValueError("Cannot mix v5 and v6 controller checkpoints.")
    return v6


class TraversalEvents:
    """Record first events up to and including the first terminal frame per slot."""

    def __init__(self, x0: Tensor, *, flat: bool) -> None:
        self.flat = flat
        self.done = torch.zeros_like(x0, dtype=torch.bool)
        self._strict = torch.zeros_like(x0, dtype=torch.long)
        self._crouch = torch.zeros_like(self._strict)
        self._peak_head = torch.full_like(x0, -torch.inf)
        self._step = 0
        self.first = {
            key: torch.zeros_like(self._strict)
            for key in (
                "entered_roof",
                "cleared_first_obstacle",
                "cleared_obstacle",
                "reached_goal_once",
                "settled_stand",
                "collision",
                "fall",
                "flat_false_crouch",
            )
        }

    def update(self, infos: dict[str, Tensor], dones: Tensor) -> None:
        """Consume pre-reset signals, including transient contact and falls."""
        active = ~self.done
        self._step += 1
        strict = infos["strict_settled_now"]
        self._strict = torch.where(active & strict, self._strict + 1, 0)
        self._peak_head = torch.where(
            active & infos["under_roof"],
            torch.maximum(infos["head_top_z"], self._peak_head),
            self._peak_head,
        )
        # Match the v5 audit thresholds at the same 50 Hz control frequency.
        crouch = (infos["pelvis_z"] < 0.70) & (infos["waist_pitch"] > 0.30)
        self._crouch = torch.where(active & crouch, self._crouch + 1, 0)
        signals = {
            "entered_roof": infos["entered_roof"],
            "cleared_first_obstacle": infos["cleared_first_obstacle"],
            "cleared_obstacle": infos["cleared_obstacle"],
            "reached_goal_once": infos["reached_goal"],
            "settled_stand": self._strict >= 100,
            "collision": infos["obstacle_collision"],
            "fall": infos["fall"],
            "flat_false_crouch": (self._crouch >= 15) & self.flat,
        }
        for name, signal in signals.items():
            first = self.first[name]
            first.masked_fill_(active & signal & (first == 0), self._step)
        self.done |= dones

    def summary(self, *, require_clear: bool = True) -> dict[str, Any]:
        """Report counts over all starts and 1-based control steps (0 if absent)."""
        seen = {name: steps > 0 for name, steps in self.first.items()}
        clean = ~(seen["fall"] | seen["collision"])
        cleared = seen["cleared_obstacle"] | self.flat
        reached = seen["reached_goal_once"]
        success = clean & reached & seen["settled_stand"]
        after_reach = (
            seen["fall"]
            & reached
            & (self.first["fall"] > self.first["reached_goal_once"])
        )
        roof = self._peak_head[torch.isfinite(self._peak_head)]
        return {
            **{name: int(mask.sum().item()) for name, mask in seen.items()},
            "safe_arrival": int((clean & cleared & reached).sum().item()),
            "safe_success": int(
                (success & cleared if require_clear else success).sum().item()
            ),
            "fall_after_reach": int(after_reach.sum().item()),
            "fall_without_contact": int(
                (seen["fall"] & ~seen["collision"]).sum().item()
            ),
            "peak_head_top_under_roof_median": float(roof.median())
            if roof.numel()
            else None,
            "overlapped_roof": roof.numel(),
            "first_event_step": {name: t.tolist() for name, t in self.first.items()},
        }
