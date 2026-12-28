"""Native contacts and scene-local clearance for forward AMP traversal."""

import torch
import warp as wp
from torch import Tensor

from embodied_learning.data.amp_features import (
    quat_rotate_inverse_wxyz,
    quat_rotate_wxyz,
)
from embodied_learning.data.amp_phase import hurdle_window_weight, motion_window
from embodied_learning.data.field_scenes import (
    SceneManifest,
    box_quat_wxyz,
    box_world_half_extents,
)


@wp.kernel(enable_backward=False)
def _accumulate_contacts(
    count: wp.array(dtype=int),
    geom: wp.array(dtype=wp.vec2i),
    frame: wp.array(dtype=wp.mat33),
    distance: wp.array(dtype=float),
    margin: wp.array(dtype=float),
    world: wp.array(dtype=int),
    kind: wp.array(dtype=int),
    flags: wp.array(dtype=int),
):
    i = wp.tid()
    if i >= count[0] or distance[i] >= margin[i]:
        return
    a = geom[i][0]
    b = geom[i][1]
    if a < 0 or b < 0:
        return
    # Kinds: 0 other, 1 robot, 2 foot, 3 obstacle, 4 step.
    # Orient the normal from the obstacle towards the robot.
    robot = kind[a]
    box = kind[b]
    nz = -frame[i][0, 2]
    if robot >= 3:
        robot = kind[b]
        box = kind[a]
        nz = -nz
    if (robot == 1 or robot == 2) and box >= 3:
        if robot == 2 and box == 4 and nz > 0.95:
            wp.atomic_or(flags, world[i], 2)
        else:
            wp.atomic_or(flags, world[i], 1)


class AmpContacts:
    """Accumulate physical contacts across all substeps without host readbacks."""

    def __init__(self, native, steps: set[str]) -> None:
        model = native.sim.mj_model
        kinds = []
        for i in range(model.ngeom):
            entity, _, name = model.geom(i).name.partition("/")
            kind = 0
            if entity == "robot":
                kind = 2 if "_foot" in name and name.endswith("_collision") else 1
            elif entity.startswith("obstacle_"):
                kind = 4 if entity in steps else 3
            kinds.append(kind)
        self.data = native.sim.wp_data
        self.device = self.data.nacon.device
        self.kinds = wp.array(kinds, dtype=wp.int32, device=self.device)
        self.buffer = wp.zeros(native.num_envs, dtype=wp.int32, device=self.device)
        self.flags = wp.to_torch(self.buffer)

    def sample(self) -> Tensor:
        """Include contacts from the current physics state in this control step."""
        c = self.data.contact
        wp.launch(
            _accumulate_contacts,
            dim=c.geom.shape[0],
            device=self.device,
            inputs=[
                self.data.nacon,
                c.geom,
                c.frame,
                c.dist,
                c.includemargin,
                c.worldid,
                self.kinds,
                self.buffer,
            ],
        )
        return self.flags & 1


def record_substep_contacts(env) -> Tensor:
    """Record each physics solve before the next step replaces its contact list."""
    return env.amp_contacts.sample()


def _box_clearance(
    points: Tensor,
    radii: Tensor,
    boxes: Tensor,
    quats: Tensor | None = None,
) -> tuple[Tensor, Tensor]:
    """Compute sphere-to-OBB signed distances and nearest box outward normals."""
    delta = points[:, :, None, :] - boxes[:, None, :, :3]
    if quats is not None:
        q_exp = quats[:, None, :, :].expand(-1, points.shape[1], -1, -1)
        local = quat_rotate_inverse_wxyz(q_exp, delta)
    else:
        local = delta
    q = local.abs() - boxes[:, None, :, 3:]
    outside = q.clamp_min(0.0)
    length = outside.norm(dim=-1)
    inside, axis = q.max(dim=-1)
    distance = length + inside.clamp_max(0.0) - radii[None, :, None]
    distance = distance.masked_fill(boxes[:, None, :, 3] == 0, torch.inf)
    sdf, nearest = distance.min(dim=-1)
    sign = torch.where(local >= 0, 1.0, -1.0)
    unit = (
        torch.where(
            (length > 0)[..., None],
            outside / length[..., None].clamp_min(1e-8),
            torch.zeros_like(local).scatter_(-1, axis[..., None], 1.0),
        )
        * sign
    )
    normal = unit.gather(2, nearest[..., None, None].expand(-1, -1, 1, 3)).squeeze(2)
    if quats is not None:
        nearest_q = quats.gather(1, nearest[..., None].expand(-1, -1, 4))
        normal = quat_rotate_wxyz(nearest_q, normal)
    return sdf, torch.where(sdf.isfinite()[..., None], normal, 0.0)


def sole_tangent_speed(
    centers: Tensor, offsets: Tensor, radius: Tensor, pos: Tensor, vel: Tensor
) -> Tensor:
    """Evaluate horizontal speed at the lowest point of each seven-capsule sole.

    All positions share one origin. Velocities are linear then angular in world axes.
    """
    lower = centers - offsets * offsets[..., 2:3].sign()
    low_z = lower[..., 2] - radius
    idx = low_z.view(-1, 2, 7).argmin(-1, keepdim=True)
    point = (
        lower.view(-1, 2, 7, 3)
        .gather(2, idx[..., None].expand(-1, -1, -1, 3))
        .squeeze(2)
    )
    point[..., 2] = low_z.view(-1, 2, 7).gather(-1, idx).squeeze(-1)
    tangent = vel[..., :3] + torch.linalg.cross(vel[..., 3:], point - pos)
    return tangent[..., :2].norm(dim=-1)


class AmpGeometry:
    """Track passage of the head sphere or both complete feet along +x."""

    def __init__(
        self,
        native,
        manifest: SceneManifest,
        step_lut: Tensor,
        *,
        narrow_hurdle: bool = False,
    ) -> None:
        self.narrow_hurdle = narrow_hurdle
        device = step_lut.device
        model = native.sim.mj_model
        feet = [
            model.geom(f"robot/{s}_foot{i}_collision").id
            for s in ("left", "right")
            for i in range(1, 8)
        ]
        self.head = model.geom("robot/head_collision").id
        self.head_radius = float(model.geom_size[self.head, 0])
        self.feet = torch.tensor(feet, device=device)
        sizes = torch.as_tensor(
            model.geom_size[feet], dtype=torch.float32, device=device
        )
        self.foot_r = sizes[:, 0]
        self.half = sizes[:, 1]
        self.radii = torch.cat(
            (
                self.foot_r.new_tensor([self.head_radius]),
                self.foot_r.repeat_interleave(3),
            )
        )
        count = max(1, max(len(s.boxes) for s in manifest.scenes))
        boxes = torch.zeros((len(manifest.scenes), count, 6), device=device)
        quats = torch.zeros((len(manifest.scenes), count, 4), device=device)
        quats[..., 0] = 1.0
        aabb_half = torch.zeros((len(manifest.scenes), count, 3), device=device)
        box_yaw = torch.zeros((len(manifest.scenes), count), device=device)
        for i, scene in enumerate(manifest.scenes):
            for j, box in enumerate(sorted(scene.boxes, key=lambda b: b.center[0])):
                boxes[i, j] = boxes.new_tensor((*box.center, *box.half_size))
                quats[i, j] = quats.new_tensor(box_quat_wxyz(box))
                aabb_half[i, j] = aabb_half.new_tensor(box_world_half_extents(box))
                box_yaw[i, j] = float(box.yaw)
        self.boxes = boxes
        self.box_quats = quats
        self.box_aabb_half = aabb_half
        self.box_yaw = box_yaw
        self.has_rotated = any(
            b.yaw != 0.0 or b.roll != 0.0 for s in manifest.scenes for b in s.boxes
        )
        self.allow_bypass = torch.tensor(
            [bool(s.allow_bypass) for s in manifest.scenes],
            dtype=torch.bool,
            device=device,
        )
        self.step_lut = step_lut
        self.hit = torch.zeros(native.num_envs, dtype=torch.bool, device=device)
        self.stepped = torch.zeros_like(self.hit)
        self.cleared = torch.zeros(
            (native.num_envs, count), dtype=torch.bool, device=device
        )
        self.entered = torch.zeros_like(self.cleared)
        self.bypassed = torch.zeros_like(self.cleared)

    def reset(self, ids: Tensor) -> None:
        """Reset only the selected episode latches."""
        for buf in (
            self.hit,
            self.stepped,
            self.entered,
            self.cleared,
            self.bypassed,
        ):
            buf[ids] = False

    def _foot_ends(self, native) -> tuple[Tensor, Tensor]:
        data = native.sim.data
        centers = data.geom_xpos[:, self.feet] - native.scene.env_origins[:, None]
        offset = data.geom_xmat[:, self.feet, :, 2] * self.half[None, :, None]
        return centers, offset

    def tangent_speed(self, native, foot_pos: Tensor, foot_vel: Tensor) -> Tensor:
        """Use the lowest sole material point, not the ankle's forward speed."""
        centers, offsets = self._foot_ends(native)
        origins = native.scene.env_origins[:, None]
        return sole_tangent_speed(
            centers, offsets, self.foot_r, foot_pos - origins, foot_vel
        )

    def lowest_sole(self, native) -> Tensor:
        """Return the exact lowest point of the fourteen foot capsules."""
        p, d = self._foot_ends(native)
        return (p[..., 2] - d[..., 2].abs() - self.foot_r).amin(dim=1)

    def measure(
        self, native, scene_ids: Tensor, *, per_foot: bool = False
    ) -> dict[str, Tensor]:
        """Measure the physical head sphere and foot capsule ends and midpoints."""
        head = native.sim.data.geom_xpos[:, self.head] - native.scene.env_origins
        p, d = self._foot_ends(native)
        points = torch.stack((p - d, p, p + d), dim=2).flatten(1, 2)
        boxes = self.boxes[scene_ids]
        quats = self.box_quats[scene_ids] if self.has_rotated else None
        sdf, normals = _box_clearance(
            torch.cat((head[:, None], points), dim=1), self.radii, boxes, quats
        )
        foot_sdf, idx = sdf[:, 1:].reshape(-1, 2, 21).min(dim=-1)
        foot_grad = (
            normals[:, 1:]
            .reshape(-1, 2, 21, 3)
            .gather(2, idx[..., None, None].expand(-1, -1, 1, 3))
            .squeeze(2)
        )
        bounds = {}
        if per_foot:
            span = d.abs() + self.foot_r[None, :, None]
            lower = (p - span).reshape(-1, 2, 7, 3).amin(dim=2)
            front = (p[..., 0] + span[..., 0]).reshape(-1, 2, 7).amax(dim=2)
            bounds["foot_bounds"] = torch.stack(
                (lower[..., 0], front, lower[..., 2]), dim=-1
            )
        return dict(
            **bounds,
            head_top_z=head[:, 2] + self.head_radius,
            head_sdf=sdf[:, 0],
            head_grad=normals[:, 0],
            feet_sdf=foot_sdf,
            feet_grad=foot_grad,
            heads=head[:, :2],
            foot_min=(
                p[:, :, :2] - d[:, :, :2].abs() - self.foot_r[None, :, None]
            ).amin(dim=1),
            foot_max=(
                p[:, :, :2] + d[:, :, :2].abs() + self.foot_r[None, :, None]
            ).amax(dim=1),
        )

    def advance(
        self,
        aux: dict[str, Tensor],
        scene_ids: Tensor,
        collision: Tensor,
        step_top: Tensor,
        fall: Tensor,
    ) -> dict[str, Tensor]:
        """Emit each safe milestone once and select the local motion context."""
        boxes = self.boxes[scene_ids]
        aabb_half = self.box_aabb_half[scene_ids]
        yaw = self.box_yaw[scene_ids]
        bypassable = self.allow_bypass[scene_ids]
        valid = boxes[..., 3] > 0
        lo = boxes[..., :3] - aabb_half
        hi = boxes[..., :3] + aabb_half
        roof = (lo[..., 2] > 0.60) & valid
        step = self.step_lut[scene_ids]
        rear = torch.where(
            roof, aux["heads"][:, 0:1] - self.head_radius, aux["foot_min"][:, 0:1]
        )
        front = torch.where(
            roof, aux["heads"][:, 0:1] + self.head_radius, aux["foot_max"][:, 0:1]
        )
        left = torch.where(
            roof, aux["heads"][:, 1:2] - self.head_radius, aux["foot_min"][:, 1:2]
        )
        right = torch.where(
            roof, aux["heads"][:, 1:2] + self.head_radius, aux["foot_max"][:, 1:2]
        )
        aligned = (left >= lo[..., 1]) & (right <= hi[..., 1])
        overlap = (front >= lo[..., 0]) & (rear <= hi[..., 0]) & valid
        # During partial overlap a sphere may safely round the front corner.
        # Its top must be below the ceiling once its center is under the box.
        head_x = aux["heads"][:, 0:1]
        overhead = roof & (head_x >= lo[..., 0]) & (head_x <= hi[..., 0])
        self.bypassed |= (overlap & ~aligned & (~bypassable[:, None])) | (
            overhead & (aux["head_top_z"][:, None] > lo[..., 2])
        )
        self.hit |= collision
        self.stepped |= step_top
        safe = ~(self.hit | fall | self.bypassed.any(dim=1))
        # Each roof requires its own safe full-head entry before clearance.
        inside = (
            roof & overlap & aligned & (rear >= lo[..., 0]) & (front <= hi[..., 0])
        )
        entered = inside & safe[:, None] & ~self.entered
        self.entered |= entered
        passed = (rear > hi[..., 0]) & valid & safe[:, None]
        passed &= (~roof | self.entered) & (~step | self.stepped)[:, None]
        fresh = passed & ~self.cleared
        self.cleared |= passed
        if self.has_rotated:
            # Project foot extents onto each box's local x axis so yaw-tilted bars
            # activate the hurdle style window at the true perpendicular distance.
            cos_y = torch.cos(yaw)
            sin_y = torch.sin(yaw)
            foot_cx = 0.5 * (aux["foot_min"][:, 0:1] + aux["foot_max"][:, 0:1])
            foot_cy = 0.5 * (aux["foot_min"][:, 1:2] + aux["foot_max"][:, 1:2])
            foot_rx = 0.5 * (aux["foot_max"][:, 0:1] - aux["foot_min"][:, 0:1])
            foot_ry = 0.5 * (aux["foot_max"][:, 1:2] - aux["foot_min"][:, 1:2])
            proj_c = cos_y * (foot_cx - boxes[..., 0]) + sin_y * (
                foot_cy - boxes[..., 1]
            )
            proj_r = cos_y.abs() * foot_rx + sin_y.abs() * foot_ry
            lat_c = -sin_y * (foot_cx - boxes[..., 0]) + cos_y * (
                foot_cy - boxes[..., 1]
            )
            lat_r = sin_y.abs() * foot_rx + cos_y.abs() * foot_ry
            bar_rear = boxes[..., 0] + proj_c - proj_r
            bar_front = boxes[..., 0] + proj_c + proj_r
            bar_lo_x = boxes[..., 0] - boxes[..., 3]
            bar_hi_x = boxes[..., 0] + boxes[..., 3]
            bar_aligned = (lat_c - lat_r <= boxes[..., 4]) & (
                lat_c + lat_r >= -boxes[..., 4]
            )
            win_rear = torch.where(roof, rear, bar_rear)
            win_front = torch.where(roof, front, bar_front)
            win_lo_x = torch.where(roof, lo[..., 0], bar_lo_x)
            win_hi_x = torch.where(roof, hi[..., 0], bar_hi_x)
            nearby = torch.where(roof, aligned, bar_aligned) & valid
        else:
            win_rear = rear
            win_front = front
            win_lo_x = lo[..., 0]
            win_hi_x = hi[..., 0]
            nearby = aligned & valid
        roof_style, low_style = motion_window(
            aux["root_xy"][:, 0:1],
            win_rear,
            win_front,
            win_lo_x,
            win_hi_x,
            lo[..., 2],
        )
        roof_active = (nearby & roof_style).any(dim=1)
        stand_active = aux["move_weight"] < 0.5
        extra: dict[str, Tensor] = {}
        if self.narrow_hurdle:
            hurdle_w = hurdle_window_weight(
                win_rear, win_front, win_lo_x, win_hi_x, lo[..., 2]
            )
            bar_blend = (hurdle_w * (nearby & ~roof).to(dtype=hurdle_w.dtype)).amax(
                dim=1
            )
            hurdle_blend = torch.where(
                roof_active | stand_active | step, 0.0, bar_blend
            )
            low_active = torch.where(
                step, (nearby & (hurdle_w >= 0.5)).any(dim=1), hurdle_blend >= 0.5
            )
            extra["amp_hurdle_blend"] = hurdle_blend
        else:
            low_active = (nearby & low_style).any(dim=1)
        context = torch.where(
            roof_active,
            1,
            torch.where(low_active, torch.where(step, 4, 2), 0),
        )
        context = torch.where(stand_active, 3, context)
        return dict(
            amp_context=context.long(),
            **extra,
            entered_roof=entered.any(dim=1),
            under_roof=(overlap & aligned & roof).any(dim=1),
            cleared_first_obstacle=fresh[:, 0].clone(),
            cleared_obstacle=fresh.any(dim=1) & (self.cleared | ~valid).all(dim=1),
            cleared_count=fresh.sum(dim=1),
            cleared_roof_count=(fresh & roof).sum(dim=1),
            safe_progress=safe,
        )
