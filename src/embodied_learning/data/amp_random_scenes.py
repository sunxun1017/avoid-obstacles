"""Procedural generalized obstacle layouts for Stage 2 G1 AMP expert training."""

from __future__ import annotations

import math
import random

_ORIGIN = [-3.0, -1.6, 0.0]
_SHAPE = [121, 65, 45]
_VOXEL = 0.05
_LANE_HALF_Y = 1.60
_WALL_HEIGHT = 1.80


def _box(
    x: float,
    y: float,
    bottom: float,
    length: float,
    width: float,
    height: float,
    *,
    yaw: float = 0.0,
    roll: float = 0.0,
) -> dict[str, object]:
    item: dict[str, object] = {
        "center": [round(x, 4), round(y, 4), round(bottom + 0.5 * height, 4)],
        "half_size": [
            round(0.5 * length, 4),
            round(0.5 * width, 4),
            round(0.5 * height, 4),
        ],
    }
    if abs(yaw) > 1e-6:
        item["yaw"] = round(yaw, 5)
    if abs(roll) > 1e-6:
        item["roll"] = round(roll, 5)
    return item


def _corridor_walls(
    corridor_width: float, *, x_min: float = -1.60, x_max: float = 1.60
) -> list[dict[str, object]]:
    """Add symmetric left/right walls narrowing the lane to `corridor_width`."""
    half_gap = 0.5 * corridor_width
    wall_w = _LANE_HALF_Y - half_gap
    if wall_w < 0.08:
        return []
    cx = 0.5 * (x_min + x_max)
    length = x_max - x_min
    cy = half_gap + 0.5 * wall_w
    return [
        _box(cx, -cy, 0.0, length, wall_w, _WALL_HEIGHT),
        _box(cx, cy, 0.0, length, wall_w, _WALL_HEIGHT),
    ]


def _make_record(
    scene_id: str,
    boxes: list[dict[str, object]],
    *,
    starts: list[list[float]],
    goals: list[list[float]],
    allow_bypass: bool = False,
) -> dict[str, object]:
    record: dict[str, object] = {
        "id": scene_id,
        "origin": list(_ORIGIN),
        "shape": list(_SHAPE),
        "voxel_size": _VOXEL,
        "starts": starts,
        "goals": goals,
        "boxes": boxes,
    }
    if allow_bypass:
        record["allow_bypass"] = True
    return record


def _default_endpoints(
    rng: random.Random, *, allow_lateral: bool, max_y: float = 0.45
) -> tuple[list[list[float]], list[list[float]]]:
    s_xs = (-2.50, -2.35, -2.20, -2.05)
    g_xs = (2.10, 2.40)
    if not allow_lateral:
        return ([[x, 0.0, 0.8] for x in s_xs], [[x, 0.0, 0.8] for x in g_xs])
    starts = [[x, round(rng.uniform(-max_y, max_y), 3), 0.8] for x in s_xs]
    goals = [[x, round(rng.uniform(-max_y, max_y), 3), 0.8] for x in g_xs]
    return starts, goals


def _sample_scene(
    rng: random.Random, split: str, index: int, family: str
) -> dict[str, object]:
    sid = f"{split}_rand_{index:03d}_{family}"
    if family == "var_bar":
        x = rng.uniform(-0.55, 0.55)
        h = rng.uniform(0.035, 0.175)
        length = rng.uniform(0.08, 0.28)
        boxes = [_box(x, 0.0, 0.0, length, 3.20, h)]
        corridor = rng.uniform(1.60, 2.60) if rng.random() < 0.45 else 3.20
        boxes.extend(_corridor_walls(corridor))
        starts, goals = _default_endpoints(
            rng, allow_lateral=corridor >= 2.2, max_y=0.35
        )
        return _make_record(sid, boxes, starts=starts, goals=goals)

    if family == "var_roof":
        x = rng.uniform(-0.40, 0.40)
        bottom = rng.uniform(1.15, 1.37)
        length = rng.uniform(0.65, 1.85)
        boxes = [_box(x, 0.0, bottom, length, 3.20, 0.20)]
        corridor = rng.uniform(1.70, 2.60) if rng.random() < 0.40 else 3.20
        boxes.extend(_corridor_walls(corridor))
        starts, goals = _default_endpoints(
            rng, allow_lateral=corridor >= 2.2, max_y=0.35
        )
        return _make_record(sid, boxes, starts=starts, goals=goals)

    if family == "tilted_bar":
        x = rng.uniform(-0.45, 0.45)
        length = rng.uniform(0.10, 0.22)
        if rng.random() < 0.65:
            h = rng.uniform(0.05, 0.16)
            yaw = rng.choice((-1.0, 1.0)) * math.radians(rng.uniform(10.0, 30.0))
            boxes = [_box(x, 0.0, 0.0, length, 2.80, h, yaw=yaw)]
        else:
            # Sloped bar rising linearly from low side to high side.
            roll = rng.choice((-1.0, 1.0)) * math.radians(rng.uniform(2.5, 5.5))
            boxes = [_box(x, 0.0, 0.03, length, 2.40, 0.08, roll=roll)]
        starts, goals = _default_endpoints(rng, allow_lateral=True, max_y=0.45)
        return _make_record(
            sid, boxes, starts=starts, goals=goals, allow_bypass=True
        )

    if family == "broken_bar":
        x = rng.uniform(-0.45, 0.45)
        h = rng.uniform(0.06, 0.16)
        length = rng.uniform(0.10, 0.24)
        gap_w = rng.uniform(0.55, 0.90)
        gap_y = rng.uniform(-0.55, 0.55)
        stagger = rng.uniform(-0.18, 0.18)
        boxes = []
        left_end = gap_y - 0.5 * gap_w
        if left_end > -_LANE_HALF_Y + 0.12:
            w = left_end - (-_LANE_HALF_Y)
            boxes.append(_box(x, -_LANE_HALF_Y + 0.5 * w, 0.0, length, w, h))
        right_start = gap_y + 0.5 * gap_w
        if right_start < _LANE_HALF_Y - 0.12:
            w = _LANE_HALF_Y - right_start
            boxes.append(_box(x + stagger, right_start + 0.5 * w, 0.0, length, w, h))
        starts, goals = _default_endpoints(rng, allow_lateral=True, max_y=0.50)
        return _make_record(
            sid, boxes, starts=starts, goals=goals, allow_bypass=True
        )

    if family == "narrow_bar":
        x = rng.uniform(-0.50, 0.50)
        h = rng.uniform(0.05, 0.16)
        length = rng.uniform(0.10, 0.24)
        width = rng.uniform(0.75, 1.45)
        y = rng.uniform(-0.65, 0.65)
        yaw = math.radians(rng.uniform(-18.0, 18.0))
        boxes = [_box(x, y, 0.0, length, width, h, yaw=yaw)]
        starts, goals = _default_endpoints(rng, allow_lateral=True, max_y=0.50)
        return _make_record(
            sid, boxes, starts=starts, goals=goals, allow_bypass=True
        )

    # var_mixed: multi-obstacle combinations (bar+roof, roof+tilted bar, multi-bar).
    mode = rng.randrange(3)
    if mode == 0:
        # Bar followed by roof or roof followed by bar with randomized spacing.
        bar_first = rng.random() < 0.5
        bar_x = rng.uniform(-1.15, -0.65) if bar_first else rng.uniform(0.65, 1.15)
        roof_x = rng.uniform(0.55, 0.90) if bar_first else rng.uniform(-0.90, -0.55)
        bar_h = rng.uniform(0.05, 0.15)
        bar_l = rng.uniform(0.10, 0.22)
        bar_yaw = (
            math.radians(rng.uniform(-20.0, 20.0)) if rng.random() < 0.5 else 0.0
        )
        roof_h = rng.uniform(1.16, 1.32)
        roof_l = rng.uniform(0.80, 1.30)
        boxes = [
            _box(bar_x, 0.0, 0.0, bar_l, 2.80, bar_h, yaw=bar_yaw),
            _box(roof_x, 0.0, roof_h, roof_l, 3.20, 0.20),
        ]
        bypass = abs(bar_yaw) > 1e-6
        starts, goals = _default_endpoints(rng, allow_lateral=bypass, max_y=0.35)
        return _make_record(
            sid, boxes, starts=starts, goals=goals, allow_bypass=bypass
        )
    if mode == 1:
        # Two or three bars with randomized spacing, heights and lengths.
        n_bars = rng.choice((2, 3))
        spacing = rng.uniform(0.62, 1.10)
        origin_x = rng.uniform(-0.20, 0.20) - 0.5 * spacing * (n_bars - 1)
        boxes = [
            _box(
                origin_x + i * spacing,
                0.0,
                0.0,
                rng.uniform(0.10, 0.22),
                3.20,
                rng.uniform(0.05, 0.15),
            )
            for i in range(n_bars)
        ]
        starts, goals = _default_endpoints(rng, allow_lateral=False)
        return _make_record(sid, boxes, starts=starts, goals=goals)
    # Tilted low roof + optional offset narrow bar.
    roof_yaw = rng.choice((-1.0, 1.0)) * math.radians(rng.uniform(8.0, 22.0))
    boxes = [
        _box(
            rng.uniform(-0.75, -0.45),
            0.0,
            rng.uniform(1.18, 1.32),
            rng.uniform(0.85, 1.25),
            2.60,
            0.20,
            yaw=roof_yaw,
        ),
        _box(
            rng.uniform(0.75, 1.05),
            rng.uniform(-0.45, 0.45),
            0.0,
            rng.uniform(0.10, 0.20),
            rng.uniform(0.90, 1.50),
            rng.uniform(0.06, 0.15),
        ),
    ]
    starts, goals = _default_endpoints(rng, allow_lateral=True, max_y=0.40)
    return _make_record(sid, boxes, starts=starts, goals=goals, allow_bypass=True)


_FAMILIES = (
    "var_bar",
    "var_roof",
    "tilted_bar",
    "broken_bar",
    "narrow_bar",
    "var_mixed",
)


def randomized_records(
    split: str, count: int, *, seed: int = 20261228
) -> list[dict[str, object]]:
    """Generate deterministic, split-disjoint generalized obstacle layouts."""
    if split not in ("train", "dev", "blind"):
        raise ValueError("split must be train, dev, or blind.")
    if count < 0:
        raise ValueError("count must be nonnegative.")
    if count == 0:
        return []
    offset = {"train": 0, "dev": 10_000, "blind": 20_000}[split]
    rng = random.Random(seed + offset)
    return [
        _sample_scene(rng, split, i, _FAMILIES[i % len(_FAMILIES)])
        for i in range(count)
    ]
