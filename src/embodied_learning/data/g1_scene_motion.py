"""Plan G1 footsteps, then execute bounded 50 Hz PD targets in free dynamics.

The planner knows the obstacle dimensions, desired contacts and future steps.
Only joint torques are applied. The root and the feet are never constrained to
their references in the rollout.
"""

from __future__ import annotations

from dataclasses import dataclass

import mujoco as mj
import numpy as np
from mjlab.asset_zoo.robots.unitree_g1.g1_constants import (
    ARMATURE_4010,
    ARMATURE_5020,
    ARMATURE_7520_14,
    ARMATURE_7520_22,
    get_spec,
)
from scipy.interpolate import CubicSpline
from scipy.linalg import solve_banded
from scipy.ndimage import gaussian_filter1d

from embodied_learning.robots.g1 import CAT_JOINT_NAMES, CAT_TORQUE_LIMIT
from embodied_learning.simulators.mjlab.amp_control import (
    AMP_DEFAULT_JOINTS,
    AMP_KD,
    AMP_KP,
    AMP_V6_ACTION_SCALE,
)

DT = 0.02
SUBSTEPS = 10
SIDES = ("left", "right")


@dataclass(frozen=True)
class Demo:
    """A forward traversal in metres, with side 0 swinging the left leg first."""

    name: str
    kind: str
    heights: tuple[float, ...] = ()
    length: float = 1.3
    center: float = 0.0
    start: float = -2.2
    goal: float = 2.2
    side: int = 0
    swing: float = 0.4
    stride: float = 0.235

    @property
    def boxes(self) -> list[dict[str, list[float]]]:
        """Use the same full-width collision boxes as AMP traversal."""
        if self.kind == "roof":
            return [
                dict(
                    center=[self.center, 0.0, self.heights[0] + 0.1],
                    half_size=[self.length / 2, 1.6, 0.1],
                )
            ]
        return [
            dict(
                center=[
                    self.center + 0.8 * (i - (len(self.heights) - 1) / 2),
                    0.0,
                    h / 2,
                ],
                half_size=[0.08, 1.6, h / 2],
            )
            for i, h in enumerate(self.heights)
        ]


def make_model(demo: Demo) -> mj.MjModel:
    """Use the native G1 collision meshes, foot friction and rotor inertias."""
    spec = get_spec()
    spec.worldbody.add_geom(
        name="floor", type=mj.mjtGeom.mjGEOM_PLANE, size=[0, 0, 0.1]
    )
    for i, box in enumerate(demo.boxes):
        spec.worldbody.add_geom(
            name=f"box{i}",
            type=mj.mjtGeom.mjGEOM_BOX,
            pos=box["center"],
            size=box["half_size"],
        )
    model = spec.compile()
    if tuple(model.joint(i).name for i in range(1, model.njnt)) != tuple(
        CAT_JOINT_NAMES
    ):
        raise ValueError("Unexpected G1 joint order.")
    model.opt.timestep = DT / SUBSTEPS
    hip, knee, arm = ARMATURE_7520_14, ARMATURE_7520_22, ARMATURE_5020
    model.dof_armature[6:] = (
        [hip, knee, hip, knee, 2 * arm, 2 * arm] * 2
        + [hip, 2 * arm, 2 * arm]
        + ([arm] * 5 + [ARMATURE_4010] * 2) * 2
    )
    for i in range(model.ngeom):
        geom = model.geom(i)
        if geom.name.endswith("_collision"):
            foot = "_foot" in geom.name
            model.geom_condim[i] = 3 if foot else 1
            if foot:
                model.geom_friction[i, 0] = 0.6
                model.geom_priority[i] = 1
    return model


def _ease(u: np.ndarray) -> np.ndarray:
    x = np.clip(u, 0, 1)
    return x * x * x * (10 + x * (-15 + 6 * x))


def _smooth_com(zmp: np.ndarray) -> np.ndarray:
    # Invert the linear pendulum equation with zero velocity at both ends.
    w = 0.7 / (9.81 * DT**2)
    band = np.full((3, len(zmp)), -w)
    band[1] = 1 + 2 * w
    band[1, [0, -1]] -= w
    return solve_banded((1, 1), band, zmp)


def _footsteps(demo: Demo) -> list[tuple[float, float, float, float]]:
    # Each footfall specifies x, duration, lift and double-support duration.
    steps = []

    def walk(start: float, end: float) -> None:
        n = max(1, round((end - start) / demo.stride))
        steps.extend(
            (x, demo.swing, 0.065, 0.16) for x in np.linspace(start, end, n + 1)[1:]
        )

    if demo.kind == "bar":
        prev = demo.start
        for box, h in zip(demo.boxes, demo.heights, strict=True):
            x = box["center"][0]
            walk(prev, x - 0.282)
            steps.extend(
                [
                    (x - 0.25, 0.42, 0.06, 0.16),
                    (x + 0.22, 0.90, h + 0.128, 0.12),
                    (x + 0.25, 0.90, h + 0.128, 0.16),
                ]
            )
            prev = x + 0.25
        walk(prev, demo.goal)
    elif demo.kind != "stand":
        walk(demo.start, demo.goal)
    if steps:
        steps.append((demo.goal, demo.swing, 0.065, 0.16))
    return steps


def _gait(demo: Demo) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    steps = _footsteps(demo)
    duration = sum(swing + transfer for _, swing, _, transfer in steps)
    t = np.arange(0, 1.6 + duration + 3.6, DT)
    foot = np.tile(
        [[demo.start, 0.073, 0.035], [demo.start, -0.073, 0.035]], (len(t), 1, 1)
    )
    share = np.full(len(t), 0.5)
    start, shift = 1.6, 0.42
    transfers = []
    for j, (x, swing, lift, transfer) in enumerate(steps):
        leg = (j + demo.side) % 2
        u = (t - start) / swing
        if lift > 0.08:
            # A flat apex keeps the entire sole raised across the near and far edges.
            move = _ease((u - 0.14) / 0.72)
            rise = _ease(u / 0.34) - _ease((u - 0.66) / 0.34)
        else:
            move = _ease(u)
            rise = np.sin(np.pi * np.clip(u, 0, 1)) ** 2
        foot[:, leg, 0] += (x - foot[-1, leg, 0]) * move
        foot[:, leg, 2] += lift * rise
        share += (leg - share[-1]) * _ease((t - start + shift) / shift)
        if transfer < 0.16:
            transfers.append(start + swing + transfer / 2)
        start += swing + transfer
        shift = transfer
    share += (0.5 - share[-1]) * _ease((t - start + shift) / 0.42)
    zmp = share[:, None] * foot[:, 0, :2] + (1 - share[:, None]) * foot[:, 1, :2]
    for mid in transfers:
        # Roll load towards the back toe, then the front heel during a long step.
        phase = t - mid
        zmp[:, 0] -= 0.036 * np.tanh(phase / 0.07) * np.exp(-((phase / 0.64) ** 4))
    com = _smooth_com(zmp)
    x = com[:, 0]
    duck = np.zeros_like(x)
    if demo.kind == "roof":
        reach = demo.length / 2 + 0.72
        depth = np.clip((1.355 - demo.heights[0]) / 0.205, 0.0, 1.0)
        duck = _ease((reach - abs(x - demo.center + 0.09)) / 0.47) * depth
    z = 0.744 - 0.094 * duck
    if demo.kind == "bar":
        distance = np.min([abs(x - b["center"][0]) for b in demo.boxes], axis=0)
        z -= 0.047 * _ease((0.65 - distance) / 0.38)
    pitch = 0.06 + 0.23 * duck
    q = np.zeros((len(t), 36))
    q[:, :2] = com
    q[:, 2] = z
    q[:, 3] = np.cos(pitch * 0.5)
    q[:, 5] = np.sin(pitch * 0.5)
    q[:, 7:19] = [-0.46, 0, 0, 0.8, -0.4, 0] * 2
    q[:, 21] = 0.06 + 0.34 * duck
    arm = 0.6 * gaussian_filter1d(foot[:, 0, 0] - foot[:, 1, 0], 5)
    q[:, 22] = 0.11 + arm - 0.22 * duck
    q[:, 29] = 0.11 - arm - 0.22 * duck
    q[:, 23] = 0.24 + 0.14 * duck
    q[:, 30] = -q[:, 23]
    q[:, 25] = q[:, 32] = 0.72
    # The ankle frame is 4 cm behind the center of the sole.
    foot[:, :, 0] -= 0.04
    return q, foot, share, zmp


def _solve_legs(
    model: mj.MjModel, q: np.ndarray, foot: np.ndarray, com: np.ndarray, seed: bool
) -> None:
    data = mj.MjData(model)
    ankles = [model.body(s + "_ankle_roll_link").id for s in SIDES]
    columns = np.r_[0:2, 6:18]
    jac = np.zeros((15, 35))
    error = np.empty(14)
    for j, pose in enumerate(q):
        if seed and j:
            pose[7:19] = q[j - 1, 7:19]
        for _ in range(12):
            data.qpos[:] = pose
            mj.mj_kinematics(model, data)
            mj.mj_comPos(model, data)
            for i, body in enumerate(ankles):
                k = i * 6
                error[k : k + 3] = foot[j, i] - data.xpos[body]
                mj.mju_quat2Vel(error[k + 3 : k + 6], data.xquat[body], -1.0)
                mj.mj_jacBody(model, data, jac[k : k + 3], jac[k + 3 : k + 6], body)
            error[-2:] = com[j] - data.subtree_com[1, :2]
            if abs(error).max() < 1e-7:
                break
            mj.mj_jacSubtreeCom(model, data, jac[12:15], 1)
            delta = np.linalg.solve(jac[:14, columns], error).clip(-0.2, 0.2)
            pose[:2] += delta[:2]
            pose[7:19] += delta[2:]


def plan(model: mj.MjModel, demo: Demo) -> tuple[np.ndarray, np.ndarray]:
    """Iteratively correct the center of pressure using rigid body dynamics."""
    data = mj.MjData(model)
    q, foot, share, zmp = _gait(demo)
    com = q[:, :2].copy()
    wrench = np.empty(35)
    actual = np.empty_like(zmp)
    for iteration in range(5):
        _solve_legs(model, q, foot, com, iteration == 0)
        theta = 2 * np.arctan2(q[:, 5], q[:, 3])
        ref = np.column_stack([q[:, :3], theta * 0, theta, theta * 0, q[:, 7:]])
        vel = np.gradient(ref, DT, axis=0)
        acc = np.gradient(vel, DT, axis=0)
        for j, pose in enumerate(q):
            data.qpos[:] = pose
            data.qvel[:] = vel[j]
            data.qacc[:] = acc[j]
            mj.mj_kinematics(model, data)
            mj.mj_comPos(model, data)
            mj.mj_comVel(model, data)
            mj.mj_rne(model, data, 1, wrench)
            moment = data.xmat[1].reshape(3, 3) @ wrench[3:6] + np.cross(
                pose[:3], wrench[:3]
            )
            actual[j] = [-moment[1] / wrench[2], moment[0] / wrench[2]]
        com -= 0.72 * _smooth_com(np.clip(actual - zmp, -0.2, 0.2))
    # Relax flat feet in the air before hard ankle dorsiflexion limits bind.
    ref[:, [10, 16]] = -0.754 + np.logaddexp(0, 40 * (ref[:, [10, 16]] + 0.754)) / 40
    return ref, share


class Tracker:
    """Compute one bounded position command per ten MuJoCo substeps."""

    def __init__(self, model: mj.MjModel, demo: Demo) -> None:
        self.model = model
        self.ankles = [model.body(s + "_ankle_roll_link").id for s in SIDES]
        self.ref, self.share = plan(model, demo)
        t = np.arange(len(self.ref)) * DT
        spline = CubicSpline(t, self.ref, bc_type="clamped")
        self.vel = spline(t, 1)
        self.acc = spline(t, 2)
        self.kp = np.asarray(AMP_KP)
        self.kd = np.asarray(AMP_KD)
        self.limits = np.asarray(CAT_TORQUE_LIMIT)
        ranges = model.jnt_range[1:]
        neutral = np.asarray(AMP_DEFAULT_JOINTS)
        offset = 5 * np.asarray(AMP_V6_ACTION_SCALE)
        soft = 0.95 * ranges + 0.05 * ranges.mean(axis=1, keepdims=True)
        self.low = np.maximum(soft[:, 0], neutral - offset)
        self.high = np.minimum(soft[:, 1], neutral + offset)

    def initial_state(self) -> mj.MjData:
        """Initialize once from the stationary start of the planned motion."""
        data = mj.MjData(self.model)
        pose = self.ref[0]
        data.qpos[:3] = pose[:3]
        data.qpos[3:7] = [np.cos(pose[4] / 2), 0, np.sin(pose[4] / 2), 0]
        data.qpos[7:] = pose[6:]
        return data

    def target(self, data: mj.MjData, j: int) -> np.ndarray:
        """Account for support via the Jacobian without applying base forces."""
        model = self.model
        mj.mj_fwdPosition(model, data)
        mj.mj_fwdVelocity(model, data)
        now = np.empty(model.nv)
        now[:3] = data.qpos[:3]
        now[6:] = data.qpos[7:]
        mj.mju_quat2Vel(now[3:6], data.qpos[3:7], 1.0)
        k = 14.0
        acc = (
            self.acc[j]
            + k * k * (self.ref[j] - now)
            + 2 * k * (self.vel[j] - data.qvel)
        )
        data.qacc[:] = acc
        tau = np.zeros(model.nv)
        mj.mj_rne(model, data, 1, tau)
        tau += model.dof_armature * acc
        force = tau[:3].copy()
        torque = data.xmat[1].reshape(3, 3) @ tau[3:6]
        points = data.xpos[self.ankles] + np.array([0.04, 0.0, -0.035])
        weights = np.array([self.share[j], 1 - self.share[j]])
        moment = torque - np.cross(weights @ points - now[:3], force)
        for body, w, point in zip(self.ankles, weights, points, strict=True):
            if w > 0:
                mj.mj_applyFT(model, data, -w * force, -w * moment, point, body, tau)
        # Estimate the mean pose and speed during the subsequent command hold.
        velocity = data.qvel[6:]
        mean_q = now[6:] + 0.009 * velocity + 0.000055 * acc[6:]
        mean_v = velocity + 0.009 * acc[6:]
        return (mean_q + (tau[6:] + self.kd * mean_v) / self.kp).clip(
            self.low, self.high
        )

    def step(self, data: mj.MjData, target: np.ndarray) -> bool:
        """Advance 2 ms with saturated PD torques, reporting any saturation."""
        raw = self.kp * (target - data.qpos[7:]) - self.kd * data.qvel[6:]
        data.qfrc_applied[6:] = raw.clip(-self.limits, self.limits)
        mj.mj_step(self.model, data)
        return bool((abs(raw) > self.limits).any())
