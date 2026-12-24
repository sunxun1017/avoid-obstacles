"""Render a 50 Hz G1 expert clip and its validated obstacles to a silent MP4."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
from collections.abc import Iterator
from functools import lru_cache
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "egl")

import imageio_ffmpeg
import mujoco as mj
import numpy as np
from mjlab.asset_zoo.robots.unitree_g1.g1_constants import get_spec
from PIL import Image, ImageDraw, ImageFont

from embodied_learning.robots.g1 import CAT_JOINT_NAMES

WIDTH, HEIGHT = 1280, 720
FPS = 25
INK = "#102E42"
TEAL = "#007873"


def _model(scene: dict, x: np.ndarray) -> mj.MjModel:
    spec = get_spec()
    world = spec.worldbody
    spec.visual.global_.offwidth = WIDTH
    spec.visual.global_.offheight = HEIGHT
    spec.visual.global_.fovy = 32
    spec.visual.quality.shadowsize = 2048
    spec.visual.headlight.ambient = [0.56, 0.57, 0.59]
    spec.visual.headlight.diffuse = [0.28, 0.29, 0.31]
    spec.visual.headlight.specular = [0.13, 0.13, 0.13]
    spec.lights[0].active = False
    world.add_light(
        type=mj.mjtLightType.mjLIGHT_DIRECTIONAL,
        pos=[0, -2, 4],
        dir=[-0.28, 0.12, -1],
        castshadow=True,
        diffuse=[0.45, 0.43, 0.41],
        specular=[0.30, 0.29, 0.27],
    )
    spec.material("black").rgba = [0.115, 0.15, 0.18, 1]
    spec.material("silver").rgba = [0.78, 0.81, 0.84, 1]
    spec.visual.rgba.fog = [0.91, 0.94, 0.96, 1]
    world.add_geom(
        name="floor",
        type=mj.mjtGeom.mjGEOM_PLANE,
        size=[0, 0, 0.1],
        rgba=[0.68, 0.74, 0.78, 1],
    )

    def mark(pos: tuple, half: tuple, color: tuple) -> None:
        world.add_geom(
            type=mj.mjtGeom.mjGEOM_BOX,
            pos=pos,
            size=half,
            rgba=color,
            contype=0,
            conaffinity=0,
        )

    # A floor grid at 50 cm and a fine scale at 10 cm give a metric reference.
    mid = float(0.5 * (x.min() + x.max()))
    span = math.ceil(np.ptp(x) / 2) + 6
    grid = (0.54, 0.62, 0.67, 1)
    for i in range(-4, 16):
        mark((mid, i / 2, 0.0003), (span, 0.0018, 0.0003), grid)
    for i in range(-span * 10, span * 10 + 1):
        u = round(mid) + i / 10
        if i % 5 == 0:
            mark((u, 2.5, 0.0003), (0.0018, 5, 0.0003), grid)
        length = 0.05 if i % 5 == 0 else 0.019
        mark(
            (u, -0.52 + length, 0.001),
            (0.003, length, 0.0005),
            (0.25, 0.37, 0.43, 1),
        )
    mark((mid, 8, 3), (span + 6, 0.05, 3), (0.87, 0.91, 0.94, 1))

    roof = scene["kind"] == "roof"
    for i, box in enumerate(scene["boxes"]):
        cx, cy, cz = box["center"]
        hx, hy, hz = box["half_size"]
        world.add_geom(
            name=f"obstacle_{i}",
            type=mj.mjtGeom.mjGEOM_BOX,
            size=box["half_size"],
            pos=box["center"],
            rgba=[0.04, 0.67, 0.70, 0.18] if roof else [0.98, 0.37, 0.09, 1],
        )
        if roof:
            edge = (0.01, 0.49, 0.50, 0.9)
            for side in (-1, 1):
                mark((cx, cy + side * hy, cz - hz), (hx, 0.004, 0.004), edge)
                mark((cx + side * hx, cy, cz - hz), (0.004, hy, 0.004), edge)
                mark((cx + side * hx, cy, 0.001), (0.008, hy, 0.0005), edge)
        else:
            for side in (-1, 1):
                mark(
                    (cx + side * (hx - 0.012), cy, cz + hz + 0.0005),
                    (0.005, hy, 0.0005),
                    (1, 0.81, 0.48, 1),
                )

    model = spec.compile()
    # Keep lighting and depth precision independent of the decorative backdrop.
    model.stat.extent = 1.0
    model.stat.center[:] = (mid, 0, 0.6)
    model.vis.map.znear = 0.015
    model.vis.map.shadowclip = span
    model.vis.map.fogstart = 4.6
    model.vis.map.fogend = 10.5
    return model


@lru_cache
def _font(size: int, bold: bool = False) -> ImageFont.FreeTypeFont:
    weight = "Bold" if bold else "Regular"
    name = f"/usr/share/fonts/opentype/noto/NotoSansCJK-{weight}.ttc"
    return ImageFont.truetype(name, size, index=2)


def _title(scene: dict) -> str:
    boxes = scene["boxes"]
    if scene["kind"] == "roof":
        height = boxes[0]["center"][2] - boxes[0]["half_size"][2]
        return f"低身通行    净高 {height * 100:.0f} cm"
    if scene["kind"] == "bar":
        label = "连续跨栏" if len(boxes) > 1 else "单栏跨越"
        heights = " / ".join(
            f"{100 * (b['center'][2] + b['half_size'][2]):.0f}" for b in boxes
        )
        return f"{label}    栏高 {heights} cm"
    return "平地行走"


def _overlay(
    rgb: np.ndarray, scene: dict, frame: int, n: int, heights: list[float]
) -> np.ndarray:
    # A translucent header keeps the roof edges legible under moving titles.
    alpha = np.clip((148 - np.arange(148, dtype=np.float32)) / 50, 0, 1)
    fade = alpha[:, None, None] * 0.87
    rgb[:148] = rgb[:148] * (1 - fade) + np.array([226, 236, 241]) * fade
    image = Image.fromarray(rgb)
    draw = ImageDraw.Draw(image)
    draw.rounded_rectangle((36, 26, 108, 64), radius=8, fill=INK)
    draw.text((72, 44), "G1", fill="white", font=_font(24, True), anchor="mm")
    draw.text(
        (124, 44),
        "专家仿真   /   非策略",
        font=_font(22, True),
        fill=TEAL,
        anchor="lm",
    )
    draw.text((36, 96), _title(scene), font=_font(31, True), fill=INK, anchor="lm")
    draw.text(
        (WIDTH - 38, 43),
        f"{frame / 50:.2f}  /  {n / 50:.2f} s",
        font=_font(23, True),
        fill=INK,
        anchor="rm",
    )
    draw.text(
        (WIDTH - 38, 80),
        "地面刻度  10 cm",
        font=_font(18),
        fill="#39556A",
        anchor="rm",
    )

    draw.rectangle((0, 632, WIDTH, HEIGHT), fill=INK)
    draw.rectangle((0, 628, WIDTH, 632), fill="#355264")
    draw.rectangle(
        (0, 628, int(WIDTH * min((frame + 2) / n, 1)), 632), fill="#50D8CD"
    )
    labels = ["头顶高度", "左脚底高度", "右脚底高度"]
    if scene.get("min_gap_m") is not None:
        labels.append("全程最小间隙")
        heights = [*heights, scene["min_gap_m"]]
    col = WIDTH // len(labels)
    for i, (label, val) in enumerate(zip(labels, heights, strict=True)):
        x = i * col
        if i:
            draw.line((x, 654, x, 698), fill="#3B586A", width=2)
        draw.text((x + 30, 675), label, font=_font(19), fill="#C2D9E5", anchor="lm")
        color = "#62E4D4" if i == 3 else "white"
        cm = round(float(val) * 100, 1) or 0.0
        draw.text(
            (x + col - 74, 674),
            f"{cm:.1f}",
            font=_font(31, True),
            fill=color,
            anchor="rm",
        )
        draw.text(
            (x + col - 64, 678), "cm", font=_font(19), fill="#A1BECB", anchor="lm"
        )
    return np.asarray(image)


def _frames(
    scene: dict, root: np.ndarray, quat: np.ndarray, joints: np.ndarray
) -> Iterator[np.ndarray]:
    model = _model(scene, root[:, 0])
    data = mj.MjData(model)
    head = model.geom("head_collision").id
    feet = np.array(
        [
            [model.geom(f"{side}_foot{i}_collision").id for i in range(1, 8)]
            for side in ("left", "right")
        ]
    )
    addresses = [model.joint(name).qposadr[0] for name in CAT_JOINT_NAMES]
    cam = mj.MjvCamera()
    cam.azimuth = 103
    cam.elevation = -8 if scene["kind"] == "roof" else -16
    cam.distance = 4.05
    opt = mj.MjvOption()
    opt.geomgroup[3:] = 0
    opt.sitegroup[:] = 0
    # Smooth only the camera track. Joint poses and clearance stay frame-exact.
    track = np.convolve(
        np.pad(root[:, 0], 12, mode="edge"), np.ones(25) / 25, "valid"
    )
    with mj.Renderer(model, height=HEIGHT, width=WIDTH) as renderer:
        for i in range(0, len(root), 2):
            data.qpos[:3], data.qpos[3:7] = root[i], quat[i]
            data.qpos[addresses] = joints[i]
            mj.mj_forward(model, data)
            cam.lookat[:] = (track[i] + 0.15, 0, 0.61)
            renderer.update_scene(data, camera=cam, scene_option=opt)
            head_z = data.geom_xpos[head, 2] + model.geom_size[head, 0]
            # World z extent of each capsule is |axis_z| * half-length + radius.
            sole_z = (
                data.geom_xpos[feet, 2]
                - model.geom_size[feet, 0]
                - np.abs(data.geom_xmat[feet, 8]) * model.geom_size[feet, 1]
            )
            heights = [head_z, *sole_z.min(axis=1)]
            yield _overlay(renderer.render(), scene, i, len(root), heights)


def render(bank: Path, clip: str, output: Path) -> None:
    """Write an H.264 replay of a validated dynamic expert clip."""
    scene = json.loads((bank / "validation.json").read_text())["clips"][clip]
    path = bank / f"{clip}.npz"
    if (
        not scene["accepted"]
        or scene["sha256"] != hashlib.sha256(path.read_bytes()).hexdigest()
    ):
        raise ValueError("Only replay the unmodified clip that passed the audit.")
    with np.load(path) as data:
        frames = _frames(
            scene, data["root_pos_w"], data["root_quat_wxyz"], data["joint_pos"]
        )
    output.parent.mkdir(parents=True, exist_ok=True)
    writer = imageio_ffmpeg.write_frames(
        str(output),
        (WIDTH, HEIGHT),
        fps=FPS,
        codec="libx264",
        quality=None,
        output_params=["-crf", "16", "-preset", "fast", "-movflags", "+faststart"],
    )
    writer.send(None)
    try:
        for rgb in frames:
            writer.send(rgb)
    finally:
        writer.close()


def main() -> None:
    """Parse the bank location, validated clip ID and output file."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bank", type=Path, required=True)
    parser.add_argument("--clip", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    render(args.bank, args.clip, args.output)


if __name__ == "__main__":
    main()
