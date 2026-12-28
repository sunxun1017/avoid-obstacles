"""Training-only environment routing for a single G1 traversal policy."""

from __future__ import annotations

import torch
from torch import Tensor

from embodied_learning.data.field_scenes import SceneManifest

GROUP_NAMES = ("hurdle", "roof", "mixed", "recovery")
# Each tuple is the longitudinal centre, barrier height or ceiling clearance,
# and length in metres. All obstacles extend across the full lane.
_TRAIN = (
    ((-0.98, 0.07, 0.16), (0.77, 1.25, 1.00)),
    ((-0.77, 1.25, 1.00), (0.98, 0.07, 0.16)),
    ((-1.06, 0.10, 0.20), (0.70, 1.20, 1.20)),
    ((-0.70, 1.20, 1.20), (1.06, 0.10, 0.20)),
    ((-0.68, 0.13, 0.12), (0.60, 1.20, 1.00)),
    ((-0.60, 1.20, 1.00), (0.68, 0.13, 0.12)),
    ((-1.24, 0.07, 0.16), (0.0, 1.25, 0.90), (1.24, 0.10, 0.16)),
    ((-1.26, 0.10, 0.14), (-0.43, 0.07, 0.18), (0.88, 1.25, 1.00)),
)
_DEV = (
    ((-0.88, 0.09, 0.16), (0.72, 1.23, 1.10)),
    ((-0.72, 1.23, 1.10), (0.88, 0.09, 0.16)),
)
_EXTRA = (
    ((-0.82, 0.07, 0.12), (0.14, 0.10, 0.20), (0.98, 0.13, 0.16)),
    ((-0.86, 0.10, 0.20), (0.17, 0.07, 0.14)),
    ((-0.88, 1.25, 0.90), (0.87, 1.20, 0.95)),
)


def _record(split: str, name: str, specs: tuple) -> dict:
    starts, goals = (
        ((-2.55, -2.35, -2.30, -2.10), (2.10, 2.45))
        if split == "train"
        else ((-2.45, -2.25, -2.15, -2.00), (2.05, 2.20, 2.35, 2.55))
    )
    boxes = []
    for x, h, length in specs:
        height, bottom = (0.20, h) if h > 0.6 else (h, 0.0)
        boxes.append(
            {
                "center": [x, 0.0, bottom + height / 2],
                "half_size": [length / 2, 1.6, height / 2],
            }
        )
    return dict(
        id=f"{split}_{name}",
        origin=[-3.0, -1.6, 0.0],
        shape=[121, 65, 45],
        voxel_size=0.05,
        starts=[[x, 0.0, 0.8] for x in starts],
        goals=[[x, 0.0, 0.8] for x in goals],
        boxes=boxes,
    )


def mixed_records(split: str) -> list[dict]:
    """Return ordered layouts for training or fixed paired development replay."""
    if split not in {"train", "dev"}:
        raise ValueError("Expected train or dev.")
    return [
        _record(split, f"mix_{i:02}", layout)
        for i, layout in enumerate(_TRAIN if split == "train" else _DEV)
    ]


def extra_records() -> list[dict]:
    """Append fully simulated combinations without changing any expert scene ID."""
    return mixed_records("train") + [
        _record("train", f"repeat_{i:02}", layout) for i, layout in enumerate(_EXTRA)
    ]


class TrainingGroups:
    """Route fixed slots to scenes. No labels enter policy observations."""

    def __init__(
        self,
        manifest: SceneManifest,
        expert_count: int,
        n: int,
        device: torch.device,
    ):
        if n < 32 or n % 32:
            raise ValueError("Grouped batches must be a multiple of 32.")
        if not 0 < expert_count < len(manifest.scenes):
            raise ValueError("Expected an expert prefix and extra layouts.")
        self.expert_count = expert_count
        self.stage = 0
        bars, roofs, mixed = [], [], []
        for i, s in enumerate(manifest.scenes):
            if not s.id.startswith("train_"):
                raise ValueError("Non-training scene in grouped rollout.")
            # Ignore full-height corridor side walls when classifying obstacle type.
            active_boxes = [
                box
                for box in s.boxes
                if not (
                    box.center[2] - box.half_size[2] <= 0.10
                    and box.center[2] + box.half_size[2] >= 1.50
                )
            ]
            kinds = {box.center[2] - box.half_size[2] > 0.60 for box in active_boxes}
            if len(kinds) == 2:
                mixed.append(i)
            elif True in kinds:
                roofs.append(i)
            elif False in kinds:
                bars.append(i)
        if (
            not bars
            or not roofs
            or len(mixed) < len(_TRAIN)
            or min(mixed) < expert_count
        ):
            raise ValueError("Incomplete grouped layouts.")
        block = n // 32
        ids = torch.arange(n, device=device)
        self.group = (
            (ids >= 10 * block).long()
            + (ids >= 20 * block).long()
            + (ids >= 28 * block).long()
        )
        self.standing = ids >= 30 * block
        self.dynamic = (self.group == 3) & ~self.standing
        self.single = self.group < 2
        self.landing_steps = torch.zeros_like(ids)
        self.pools = []
        for count in (4, len(mixed)):
            recovery = [0] * ((expert_count + 1) // 3) + list(range(1, expert_count))
            choices = [bars, roofs, mixed[:count], recovery]
            self.pools.append(
                (
                    torch.tensor(
                        [j for pool in choices for j in pool], device=device
                    ),
                    torch.tensor([len(p) for p in choices], device=device),
                )
            )

    def describe(self) -> dict:
        """Persist slot counts and curriculum in checkpoint metadata."""
        counts = torch.bincount(self.group, minlength=4).tolist()
        return dict(
            slots=dict(zip(GROUP_NAMES, counts, strict=True)),
            expert_scenes=self.expert_count,
            dynamic_recovery=counts[3] // 2,
            arrival=counts[3] // 2,
            harder_layouts_after=1000,
            post_clear_steps=100,
            recovery_steps=150,
            arrival_steps=300,
        )

    def samples(
        self, bank, scene_ids: Tensor, ids: Tensor, prob: float, phase: Tensor
    ) -> tuple[Tensor, Tensor, Tensor]:
        """Use only matching reference poses. Mixed routes start at the entrance."""
        ordinary = ids[
            self.single[ids]
            & (scene_ids[ids] < self.expert_count)
            & (torch.rand(ids.shape, device=ids.device) < prob)
        ]
        stand = ids[self.standing[ids]]
        dynamic = ids[self.dynamic[ids]]
        regular = bank.sample(scene_ids[ordinary])
        arrival, stage, error = bank.sample_stand(scene_ids[stand])
        recovery, source, kick = bank.sample_recovery(scene_ids[dynamic])
        phase[ordinary] = bank.phase[regular]
        phase[stand] = stage + 5
        phase[dynamic] = source + 8
        offsets = torch.cat(
            (
                kick.new_zeros(len(ordinary), 7),
                torch.nn.functional.pad(error, (0, 3)),
                kick,
            )
        )
        return (
            torch.cat((ordinary, stand, dynamic)),
            torch.cat((regular, arrival, recovery)),
            offsets,
        )

    def draw(self, ids: Tensor) -> Tensor:
        """Keep each slot's role across asynchronous resets."""
        pool, lengths = self.pools[self.stage]
        idx = self.group[ids]
        offset = lengths.cumsum(0) - lengths
        j = (torch.rand(ids.shape, device=ids.device) * lengths[idx]).long()
        self.landing_steps[ids] = 0
        return pool[offset[idx] + j]

    def deadline(
        self,
        cleared: Tensor,
        steps: Tensor,
        *,
        arrived: Tensor | None = None,
    ) -> Tensor:
        """Keep two full seconds after clearance, even on late reference starts."""
        del arrived
        self.landing_steps.add_((cleared & self.single).long())
        return (
            (self.landing_steps > 100)
            | (self.dynamic & (steps >= 150))
            | (self.standing & (steps >= 300))
        )
