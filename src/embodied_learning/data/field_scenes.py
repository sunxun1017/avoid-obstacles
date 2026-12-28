"""Portable known box scenes, shared by physics and offline field generation."""

from __future__ import annotations

import hashlib
import json
import math
import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from numpy.typing import NDArray

from embodied_learning.data.config import load_experiment_config

Point = tuple[float, float, float]


def _point(values: object, name: str) -> Point:
    if not isinstance(values, (tuple, list)) or len(values) != 3:
        raise ValueError(f"{name} must contain three coordinates.")
    if any(isinstance(x, bool) or not isinstance(x, (int, float)) for x in values):
        raise ValueError(f"{name} must contain numbers.")
    if not all(math.isfinite(x) for x in values):
        raise ValueError(f"{name} must contain finite numbers.")
    return tuple(float(x) for x in values)


def _angle(value: object, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a number.")
    out = float(value)
    if not math.isfinite(out):
        raise ValueError(f"{name} must be finite.")
    return out


@dataclass(frozen=True)
class SceneBox:
    """Box center, positive half sizes (m), and optional yaw/roll (rad)."""

    center: Point
    half_size: Point
    yaw: float = 0.0
    roll: float = 0.0


def box_quat_wxyz(box: SceneBox) -> tuple[float, float, float, float]:
    """Return unit wxyz quaternion for R_z(yaw) @ R_x(roll)."""
    cy, sy = math.cos(0.5 * box.yaw), math.sin(0.5 * box.yaw)
    cr, sr = math.cos(0.5 * box.roll), math.sin(0.5 * box.roll)
    return (cy * cr, cy * sr, sy * sr, sy * cr)


def box_rot_matrix(yaw: float, roll: float) -> NDArray[np.float64]:
    """Return 3x3 world-from-box rotation matrix R_z(yaw) @ R_x(roll)."""
    cy, sy = math.cos(yaw), math.sin(yaw)
    cr, sr = math.cos(roll), math.sin(roll)
    return np.array(
        [
            [cy, -sy * cr, sy * sr],
            [sy, cy * cr, -cy * sr],
            [0.0, sr, cr],
        ],
        dtype=np.float64,
    )


def box_world_half_extents(box: SceneBox) -> Point:
    """Return world axis-aligned bounding half-extents of a possibly tilted box."""
    if box.yaw == 0.0 and box.roll == 0.0:
        return box.half_size
    ext = np.abs(box_rot_matrix(box.yaw, box.roll)) @ np.asarray(box.half_size)
    return (float(ext[0]), float(ext[1]), float(ext[2]))


def _point_in_box(point: Point, box: SceneBox) -> bool:
    delta = np.asarray(point, dtype=np.float64) - np.asarray(box.center)
    if box.yaw != 0.0 or box.roll != 0.0:
        delta = delta @ box_rot_matrix(box.yaw, box.roll)
    return bool(np.all(np.abs(delta) <= np.asarray(box.half_size)))


@dataclass(frozen=True)
class FieldScene:
    """Known obstacle geometry and candidate G1 root starts and target points."""

    id: str
    origin: Point
    shape: tuple[int, int, int]
    voxel_size: float
    boxes: tuple[SceneBox, ...]
    starts: tuple[Point, ...]
    goals: tuple[Point, ...]
    allow_bypass: bool = False


def _canonical_box_dict(box: SceneBox) -> dict[str, object]:
    payload: dict[str, object] = {
        "center": list(box.center),
        "half_size": list(box.half_size),
    }
    if box.yaw != 0.0:
        payload["yaw"] = box.yaw
    if box.roll != 0.0:
        payload["roll"] = box.roll
    return payload


def _canonical_scene_dict(scene: FieldScene) -> dict[str, object]:
    payload: dict[str, object] = {
        "id": scene.id,
        "origin": list(scene.origin),
        "shape": list(scene.shape),
        "voxel_size": scene.voxel_size,
        "boxes": [_canonical_box_dict(b) for b in scene.boxes],
        "starts": [list(p) for p in scene.starts],
        "goals": [list(p) for p in scene.goals],
    }
    if scene.allow_bypass:
        payload["allow_bypass"] = True
    return payload


@dataclass(frozen=True)
class SceneManifest:
    """Ordered scenes with canonical geometry identity for checkpoint checks."""

    scenes: tuple[FieldScene, ...]

    @property
    def identity(self) -> str:
        """Hash scene order, geometry, grid and candidate start/goal points."""
        payload = {"scenes": [_canonical_scene_dict(s) for s in self.scenes]}
        raw = json.dumps(payload, sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(raw.encode()).hexdigest()


def load_scene_manifest(path: Path) -> SceneManifest:
    """Load and validate known scenes from a YAML or JSON experiment.

    Training configuration may share the file; scene identity includes only
    the scenes. Targets and starts must have room for field interpolation.
    Physics-specific full-body initial clearance is checked by the G1 task.
    """
    payload = load_experiment_config(path)
    records = payload.get("scenes") if isinstance(payload, dict) else None
    if not isinstance(records, list) or not records:
        raise ValueError("Configuration must contain a nonempty scenes list.")
    scenes = []
    for record in records:
        if not isinstance(record, dict):
            raise ValueError("Each scene must be an object.")
        name = record.get("id")
        if not isinstance(name, str) or not re.fullmatch(r"[a-zA-Z0-9_-]+", name):
            raise ValueError("Scene ID must contain only letters, numbers, _ or -.")
        origin = _point(record.get("origin"), "origin")
        shape = record.get("shape")
        if (
            not isinstance(shape, list)
            or len(shape) != 3
            or any(type(n) is not int or n < 3 for n in shape)
        ):
            raise ValueError("Grid shape must contain three integers >=3.")
        spacing = record.get("voxel_size")
        if (
            isinstance(spacing, bool)
            or not isinstance(spacing, (int, float))
            or not math.isfinite(spacing)
            or spacing <= 0
        ):
            raise ValueError("voxel_size must be finite and positive.")
        boxes = []
        box_records = record.get("boxes", [])
        if not isinstance(box_records, list):
            raise ValueError("boxes must be a list.")
        for box in box_records:
            if not isinstance(box, dict):
                raise ValueError("Each box must be an object.")
            keys = set(box)
            if not {"center", "half_size"}.issubset(keys) or not keys.issubset(
                {"center", "half_size", "yaw", "roll"}
            ):
                raise ValueError(
                    "Boxes require center, half_size, and optional yaw/roll."
                )
            center = _point(box["center"], "box center")
            half_size = _point(box["half_size"], "box half_size")
            if any(x <= 0 for x in half_size):
                raise ValueError("Box half sizes must be positive.")
            yaw = _angle(box.get("yaw", 0.0), "box yaw")
            roll = _angle(box.get("roll", 0.0), "box roll")
            boxes.append(SceneBox(center, half_size, yaw=yaw, roll=roll))
        allow_bypass = record.get("allow_bypass", False)
        if not isinstance(allow_bypass, bool):
            raise ValueError("allow_bypass must be a boolean.")
        points = {}
        for key in ("starts", "goals"):
            values = record.get(key)
            if not isinstance(values, list) or not values:
                raise ValueError(f"{key} must be a nonempty list.")
            points[key] = tuple(_point(p, key) for p in values)
            for p in points[key]:
                index = (np.asarray(p) - origin) / spacing
                if np.any(index <= 0) or np.any(index >= np.asarray(shape) - 1):
                    raise ValueError(f"{key} must lie strictly inside grid bounds.")
                if any(_point_in_box(p, b) for b in boxes):
                    raise ValueError(f"{key} must lie outside obstacle geometry.")
        scenes.append(
            FieldScene(
                name,
                origin,
                tuple(shape),
                float(spacing),
                tuple(boxes),
                points["starts"],
                points["goals"],
                allow_bypass=allow_bypass,
            )
        )
    if len({s.id for s in scenes}) != len(scenes):
        raise ValueError("Scene IDs must be unique.")
    return SceneManifest(tuple(scenes))


def voxelize_scene(
    scene: FieldScene,
) -> NDArray[np.bool_]:  # 将障碍物转换成三维布尔网格occupied
    """Sample declared forbidden box volumes at field grid vertices.

    The support ground is not an obstacle. Discretization error remains
    bounded by grid resolution; this is not exact mesh-distance computation.
    """
    axes = np.meshgrid(  # 为X,Y,Z三个方向生成坐标轴
        *(  # scene.voxel_size 是相邻点的距离，origin
            np.arange(n) * scene.voxel_size + scene.origin[i]
            for i, n in enumerate(scene.shape)
        ),
        indexing="ij",
        sparse=True,
    )
    occupied = np.zeros(scene.shape, dtype=bool)
    for box in scene.boxes:
        if box.yaw == 0.0 and box.roll == 0.0:
            inside = np.ones(scene.shape, dtype=bool)
            for axis, center, half in zip(
                axes, box.center, box.half_size, strict=True
            ):
                inside &= np.abs(axis - center) <= half + 1e-9
            occupied |= inside
            continue
        ext = box_world_half_extents(box)
        slices = []
        empty = False
        for dim in range(3):
            lo = math.floor(
                (box.center[dim] - ext[dim] - scene.origin[dim]) / scene.voxel_size
            )
            hi = math.ceil(
                (box.center[dim] + ext[dim] - scene.origin[dim]) / scene.voxel_size
            )
            lo = max(0, lo)
            hi = min(scene.shape[dim] - 1, hi)
            if lo > hi:
                empty = True
                break
            slices.append(slice(lo, hi + 1))
        if empty:
            continue
        gx, gy, gz = np.meshgrid(
            *(
                np.arange(sl.start, sl.stop) * scene.voxel_size + scene.origin[i]
                for i, sl in enumerate(slices)
            ),
            indexing="ij",
        )
        delta = np.stack(
            (gx - box.center[0], gy - box.center[1], gz - box.center[2]), axis=-1
        )
        local = delta @ box_rot_matrix(box.yaw, box.roll)
        mask = np.all(
            np.abs(local) <= np.asarray(box.half_size, dtype=np.float64) + 1e-9,
            axis=-1,
        )
        occupied[slices[0], slices[1], slices[2]] |= mask
    return occupied
