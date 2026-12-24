"""Synthesize clean G1 AMP motions (duck, hurdle, step-up/down) via 6D leg IK.

Uses straight-walking 29-DoF G1 CSV clips as base locomotion, keeping stance
feet locked to ground/step planes with damped-least-squares MuJoCo 6D leg IK.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import mujoco
import numpy as np
import torch
from mjlab.asset_zoo.robots import get_g1_robot_cfg

from embodied_learning.data.amp_features import (
    AMP_KEY_BODY_NAMES,
    extract_amp_observation,
)
from embodied_learning.data.amp_motion_bank import (
    AmpClipMetadata,
    save_amp_clip_npz,
    write_amp_manifest,
)
from embodied_learning.robots.g1 import CAT_JOINT_NAMES

_MIRROR_NEGATE_INDICES = (
    1,
    2,
    5,
    7,
    8,
    11,
    12,
    13,
    16,
    17,
    19,
    21,
    23,
    24,
    26,
    28,
)
_DUCK_PROFILES: tuple[tuple[str, float, float, float, float], ...] = (
    ("mild", -0.10, 0.25, 0.08, -0.03),
    ("med", -0.15, 0.38, 0.12, -0.05),
    ("deep", -0.20, 0.50, 0.16, -0.06),
)


def _quat_mul_wxyz(q1: np.ndarray, q2: np.ndarray) -> np.ndarray:
    w1, x1, y1, z1 = q1[..., 0], q1[..., 1], q1[..., 2], q1[..., 3]
    w2, x2, y2, z2 = q2[..., 0], q2[..., 1], q2[..., 2], q2[..., 3]
    out = np.stack(
        [
            w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
            w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
            w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
            w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
        ],
        axis=-1,
    )
    return out / np.linalg.norm(out, axis=-1, keepdims=True).clip(min=1e-8)


def _quat_conj_wxyz(q: np.ndarray) -> np.ndarray:
    out = q.copy()
    out[..., 1:] = -out[..., 1:]
    return out


def _quat_rot_vec_wxyz(q: np.ndarray, v: np.ndarray) -> np.ndarray:
    xyz = q[..., 1:]
    w = q[..., :1]
    t = 2.0 * np.cross(xyz, v, axis=-1)
    return v + w * t + np.cross(xyz, t, axis=-1)


def _quat_to_rotvec_wxyz(q: np.ndarray) -> np.ndarray:
    q = q / np.linalg.norm(q, axis=-1, keepdims=True).clip(min=1e-8)
    q = np.where(q[..., :1] < 0.0, -q, q)
    vec = q[..., 1:]
    v_norm = np.linalg.norm(vec, axis=-1, keepdims=True)
    angle = 2.0 * np.arctan2(v_norm, np.clip(q[..., :1], -1.0, 1.0))
    return np.where(
        v_norm > 1e-8, vec / np.where(v_norm > 1e-8, v_norm, 1.0) * angle, 0.0
    )


def _slerp_single(q0: np.ndarray, q1: np.ndarray, alpha: float) -> np.ndarray:
    dot = float(np.dot(q0, q1))
    if dot < 0.0:
        q1 = -q1
        dot = -dot
    dot = min(1.0, max(0.0, dot))
    if dot > 0.9995:
        out = (1.0 - alpha) * q0 + alpha * q1
    else:
        theta = math.acos(dot)
        sin_t = math.sin(theta)
        w0 = math.sin((1.0 - alpha) * theta) / sin_t
        w1 = math.sin(alpha * theta) / sin_t
        out = w0 * q0 + w1 * q1
    return (out / max(float(np.linalg.norm(out)), 1e-8)).astype(np.float32)


def _slerp_batch(q0: np.ndarray, q1: np.ndarray, alpha: np.ndarray) -> np.ndarray:
    dot = np.sum(q0 * q1, axis=-1, keepdims=True)
    q1 = np.where(dot < 0.0, -q1, q1)
    dot = np.clip(np.abs(dot), 0.0, 1.0)
    theta = np.arccos(dot)
    sin_t = np.sin(theta)
    use_lerp = sin_t < 1e-5
    safe_sin = np.where(use_lerp, 1.0, sin_t)
    w0 = np.where(use_lerp, 1.0 - alpha, np.sin((1.0 - alpha) * theta) / safe_sin)
    w1 = np.where(use_lerp, alpha, np.sin(alpha * theta) / safe_sin)
    out = w0 * q0 + w1 * q1
    return out / np.linalg.norm(out, axis=-1, keepdims=True).clip(min=1e-8)


def _yaw_only_quat(q: np.ndarray) -> np.ndarray:
    w, x, y, z = float(q[0]), float(q[1]), float(q[2]), float(q[3])
    yaw = math.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))
    return np.array(
        [math.cos(yaw / 2.0), 0.0, 0.0, math.sin(yaw / 2.0)], dtype=np.float32
    )


def _axis_angle_quat(axis: tuple[float, float, float], angle: float) -> np.ndarray:
    half = 0.5 * angle
    s = math.sin(half)
    return np.array(
        [math.cos(half), axis[0] * s, axis[1] * s, axis[2] * s], dtype=np.float32
    )


def _smoothstep(u: np.ndarray) -> np.ndarray:
    c = np.clip(u, 0.0, 1.0)
    return c * c * (3.0 - 2.0 * c)


def load_g1_csv_and_align(
    csv_path: Path, *, src_fps: float = 120.0, dst_fps: float = 50.0
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Load 36-col G1 CSV, resample to dst_fps, shift start to origin, yaw to +X."""
    raw = np.loadtxt(csv_path, delimiter=",", dtype=np.float32)
    if raw.ndim != 2 or raw.shape[1] != 36:
        raise ValueError(f"Expected 36 columns in {csv_path}, got {raw.shape}.")
    rp = raw[:, 0:3]
    rq = np.concatenate([raw[:, 6:7], raw[:, 3:6]], axis=-1)
    rq /= np.linalg.norm(rq, axis=-1, keepdims=True).clip(min=1e-8)
    jp = raw[:, 7:36]

    if abs(src_fps - dst_fps) > 1e-6:
        dur = (len(rp) - 1) / src_fps
        n_dst = max(2, int(round(dur * dst_fps)) + 1)
        t_dst = np.linspace(0.0, len(rp) - 1, n_dst, dtype=np.float64)
        i0 = np.floor(t_dst).astype(np.int64)
        i1 = np.minimum(i0 + 1, len(rp) - 1)
        alpha = (t_dst - i0)[:, None]
        rp = ((1.0 - alpha) * rp[i0] + alpha * rp[i1]).astype(np.float32)
        jp = ((1.0 - alpha) * jp[i0] + alpha * jp[i1]).astype(np.float32)
        rq = _slerp_batch(rq[i0], rq[i1], alpha).astype(np.float32)

    rp = rp.copy()
    rp[:, 0] -= rp[0, 0]
    rp[:, 1] -= rp[0, 1]
    disp = rp[-1, :2] - rp[0, :2]
    yaw = (
        math.atan2(float(disp[1]), float(disp[0]))
        if np.linalg.norm(disp) > 0.1
        else 0.0
    )
    q_rot = _axis_angle_quat((0.0, 0.0, 1.0), -yaw)
    q_rot_b = np.broadcast_to(q_rot, rp.shape[:-1] + (4,))
    rp_rot = _quat_rot_vec_wxyz(q_rot_b, rp).astype(np.float32)
    rq_rot = _quat_mul_wxyz(q_rot_b, rq).astype(np.float32)
    return rp_rot, rq_rot, jp.astype(np.float32)


def mirror_g1_trajectory(
    root_pos: np.ndarray, root_quat_wxyz: np.ndarray, joint_pos: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Mirror a 29-DoF G1 trajectory across the XZ plane (exact involution)."""
    rp = root_pos.copy()
    rp[..., 1] = -rp[..., 1]
    rq = root_quat_wxyz.copy()
    rq[..., 1] = -rq[..., 1]
    rq[..., 3] = -rq[..., 3]

    jp = joint_pos.copy()
    jp[..., 0:6] = joint_pos[..., 6:12]
    jp[..., 6:12] = joint_pos[..., 0:6]
    jp[..., 15:22] = joint_pos[..., 22:29]
    jp[..., 22:29] = joint_pos[..., 15:22]
    for idx in _MIRROR_NEGATE_INDICES:
        jp[..., idx] = -jp[..., idx]
    return rp, rq, jp


class G1LegIKModel:
    """Reusable CPU MuJoCo model for exact FK and decoupled 6D leg IK."""

    def __init__(self) -> None:
        spec = get_g1_robot_cfg().spec_fn()
        self.model = spec.compile()
        self.data = mujoco.MjData(self.model)
        self.q_adr = np.array(
            [
                self.model.jnt_qposadr[
                    mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, n)
                ]
                for n in CAT_JOINT_NAMES
            ],
            dtype=np.int64,
        )
        self.dof_adr = np.array(
            [
                self.model.jnt_dofadr[
                    mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, n)
                ]
                for n in CAT_JOINT_NAMES
            ],
            dtype=np.int64,
        )
        self.jnt_low = np.zeros(29, dtype=np.float64)
        self.jnt_high = np.zeros(29, dtype=np.float64)
        for i, n in enumerate(CAT_JOINT_NAMES):
            jid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, n)
            lo, hi = self.model.jnt_range[jid]
            self.jnt_low[i] = float(lo)
            self.jnt_high[i] = float(hi)
        # Keep knees slightly bent to avoid singular hyperextension.
        self.jnt_low[3] = max(self.jnt_low[3], 0.08)
        self.jnt_low[9] = max(self.jnt_low[9], 0.08)

        self.foot_bids = (
            mujoco.mj_name2id(
                self.model, mujoco.mjtObj.mjOBJ_BODY, "left_ankle_roll_link"
            ),
            mujoco.mj_name2id(
                self.model, mujoco.mjtObj.mjOBJ_BODY, "right_ankle_roll_link"
            ),
        )
        self.torso_bid = mujoco.mj_name2id(
            self.model, mujoco.mjtObj.mjOBJ_BODY, "torso_link"
        )
        self.key_bids = tuple(
            mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, n)
            for n in AMP_KEY_BODY_NAMES
        )
        self.leg_q_slices = (np.arange(0, 6), np.arange(6, 12))
        self.jacp = np.zeros((3, self.model.nv), dtype=np.float64)
        self.jacr = np.zeros((3, self.model.nv), dtype=np.float64)

    def fk_feet_and_head(
        self, root_pos: np.ndarray, root_quat: np.ndarray, joint_pos: np.ndarray
    ) -> dict[str, np.ndarray]:
        n = len(root_pos)
        foot_pos = np.zeros((n, 2, 3), dtype=np.float32)
        foot_quat = np.zeros((n, 2, 4), dtype=np.float32)
        head_z = np.zeros(n, dtype=np.float32)
        for t in range(n):
            self.data.qpos[:] = 0.0
            self.data.qpos[0:3] = root_pos[t]
            self.data.qpos[3:7] = root_quat[t]
            self.data.qpos[self.q_adr] = joint_pos[t]
            mujoco.mj_forward(self.model, self.data)
            for side, bid in enumerate(self.foot_bids):
                foot_pos[t, side] = self.data.xpos[bid]
                foot_quat[t, side] = self.data.xquat[bid]
            # Approximate head crown at torso + 0.40 m along torso +Z.
            t_z = _quat_rot_vec_wxyz(
                self.data.xquat[self.torso_bid], np.array([0.0, 0.0, 0.40])
            )
            head_z[t] = float(self.data.xpos[self.torso_bid][2] + t_z[2])
        return {"foot_pos": foot_pos, "foot_quat": foot_quat, "head_z": head_z}

    def solve_legs_ik(
        self,
        root_pos: np.ndarray,
        root_quat: np.ndarray,
        joint_pos_init: np.ndarray,
        target_foot_pos: np.ndarray,
        target_foot_quat: np.ndarray,
        *,
        iters: int = 25,
        damping: float = 0.03,
        pos_weight: float = 1.0,
        rot_weight: float = 0.45,
        max_dq: float = 0.25,
    ) -> tuple[np.ndarray, float, float]:
        """Solve 6D leg IK frame-by-frame with warm-start and DLS."""
        n = len(root_pos)
        out_q = joint_pos_init.copy().astype(np.float64)
        errs: list[float] = []
        reg = (damping**2) * np.eye(6, dtype=np.float64)

        for t in range(n):
            q_cur = out_q[t].copy()
            if t > 0:
                q_cur[:12] = out_q[t - 1, :12]
            self.data.qpos[:] = 0.0
            self.data.qpos[0:3] = root_pos[t]
            self.data.qpos[3:7] = root_quat[t]
            self.data.qpos[self.q_adr] = q_cur

            for side in (0, 1):
                bid = self.foot_bids[side]
                j_idx = self.leg_q_slices[side]
                q_col = self.q_adr[j_idx]
                d_col = self.dof_adr[j_idx]
                p_des = target_foot_pos[t, side].astype(np.float64)
                q_des = target_foot_quat[t, side].astype(np.float64)
                q_des = q_des / max(float(np.linalg.norm(q_des)), 1e-8)
                lo = self.jnt_low[j_idx]
                hi = self.jnt_high[j_idx]

                for _ in range(iters):
                    mujoco.mj_forward(self.model, self.data)
                    p_err = p_des - self.data.xpos[bid]
                    q_cur_b = self.data.xquat[bid]
                    q_err = _quat_mul_wxyz(q_des, _quat_conj_wxyz(q_cur_b))
                    r_err = _quat_to_rotvec_wxyz(q_err)
                    if (
                        float(np.linalg.norm(p_err)) < 5e-4
                        and float(np.linalg.norm(r_err)) < 3e-3
                    ):
                        break
                    mujoco.mj_jacBody(
                        self.model, self.data, self.jacp, self.jacr, bid
                    )
                    j6 = np.vstack(
                        [
                            pos_weight * self.jacp[:, d_col],
                            rot_weight * self.jacr[:, d_col],
                        ]
                    )
                    e6 = np.concatenate([pos_weight * p_err, rot_weight * r_err])
                    jt = j6.T
                    dq = np.linalg.solve(jt @ j6 + reg, jt @ e6)
                    dq = np.clip(dq, -max_dq, max_dq)
                    q_new = np.clip(self.data.qpos[q_col] + dq, lo, hi)
                    self.data.qpos[q_col] = q_new

                mujoco.mj_forward(self.model, self.data)
                errs.append(float(np.linalg.norm(p_des - self.data.xpos[bid])))

            out_q[t] = self.data.qpos[self.q_adr]

        arr = np.asarray(errs, dtype=np.float64)
        return out_q.astype(np.float32), float(arr.max()), float(arr.mean())

    def compute_amp_arrays(
        self,
        root_pos: np.ndarray,
        root_quat: np.ndarray,
        joint_pos: np.ndarray,
        *,
        fps: float = 50.0,
    ) -> dict[str, np.ndarray]:
        n = len(root_pos)
        key_pos = np.zeros((n, len(self.key_bids), 3), dtype=np.float32)
        for t in range(n):
            self.data.qpos[:] = 0.0
            self.data.qpos[0:3] = root_pos[t]
            self.data.qpos[3:7] = root_quat[t]
            self.data.qpos[self.q_adr] = joint_pos[t]
            mujoco.mj_forward(self.model, self.data)
            for bi, bid in enumerate(self.key_bids):
                key_pos[t, bi] = self.data.xpos[bid]
        dt = 1.0 / fps
        joint_vel = np.gradient(joint_pos, dt, axis=0).astype(np.float32)
        root_lin = np.gradient(root_pos, dt, axis=0).astype(np.float32)
        q_prev = root_quat[:-1]
        q_next = root_quat[1:]
        dot = np.sum(q_prev * q_next, axis=-1, keepdims=True)
        q_next = np.where(dot < 0.0, -q_next, q_next)
        dq = _quat_mul_wxyz(q_next, _quat_conj_wxyz(q_prev))
        omega = _quat_to_rotvec_wxyz(dq) / dt
        root_ang = np.concatenate([omega, omega[-1:]], axis=0).astype(np.float32)
        amp_obs = extract_amp_observation(
            joint_pos=torch.from_numpy(joint_pos),
            joint_vel=torch.from_numpy(joint_vel),
            root_pos_w=torch.from_numpy(root_pos),
            root_quat_wxyz=torch.from_numpy(root_quat),
            root_lin_vel_w=torch.from_numpy(root_lin),
            root_ang_vel_w=torch.from_numpy(root_ang),
            key_body_pos_w=torch.from_numpy(key_pos),
        ).numpy()
        return {
            "amp_obs": amp_obs,
            "joint_pos": joint_pos,
            "joint_vel": joint_vel,
            "root_pos_w": root_pos,
            "root_quat_wxyz": root_quat,
            "root_lin_vel_w": root_lin,
            "root_ang_vel_w": root_ang,
        }


def detect_swing_windows(
    foot_z: np.ndarray, *, lift_thresh: float = 0.025, min_len: int = 10
) -> list[tuple[int, int]]:
    """Detect contiguous swing intervals [start, end) above local ground height."""
    ground_z = float(np.percentile(foot_z, 10))
    swing = foot_z > ground_z + lift_thresh
    raw: list[tuple[int, int]] = []
    i = 0
    n = len(swing)
    while i < n:
        if not swing[i]:
            i += 1
            continue
        j = i
        while j < n and swing[j]:
            j += 1
        if raw and i - raw[-1][1] <= 3:
            raw[-1] = (raw[-1][0], j)
        else:
            raw.append((i, j))
        i = j
    return [(s, e) for s, e in raw if e - s >= min_len]


def synthesize_duck_clip(
    ik: G1LegIKModel,
    rp: np.ndarray,
    rq: np.ndarray,
    jp: np.ndarray,
    base_fk: dict[str, np.ndarray],
    *,
    dz: float,
    waist_pitch_add: float,
    root_pitch_add: float,
    root_x_shift: float,
    alpha: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, float, float]:
    """Lower pelvis & pitch torso forward smoothly while keeping feet 100% locked."""
    rp_out = rp.copy()
    rp_out[:, 0] += root_x_shift * alpha
    rp_out[:, 2] += dz * alpha
    q_pitch = np.stack(
        [_axis_angle_quat((0.0, 1.0, 0.0), float(root_pitch_add * a)) for a in alpha]
    )
    rq_out = _quat_mul_wxyz(rq, q_pitch).astype(np.float32)
    jp_init = jp.copy()
    jp_init[:, 14] = np.clip(
        jp[:, 14] + waist_pitch_add * alpha, ik.jnt_low[14], ik.jnt_high[14]
    )
    jp_out, max_err, mean_err = ik.solve_legs_ik(
        rp_out, rq_out, jp_init, base_fk["foot_pos"], base_fk["foot_quat"]
    )
    return rp_out, rq_out, jp_out, max_err, mean_err


def synthesize_hurdle_clip(
    ik: G1LegIKModel,
    rp: np.ndarray,
    rq: np.ndarray,
    jp: np.ndarray,
    base_fk: dict[str, np.ndarray],
    swings: tuple[list[tuple[int, int]], list[tuple[int, int]]],
    *,
    lift_m: float,
    pelvis_lift_m: float = 0.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, float, float, list[dict]]:
    """Add smooth sin^2 vertical swing lift & level swing foot pitch over bars."""
    n = len(rp)
    t_pos = base_fk["foot_pos"].copy()
    t_quat = base_fk["foot_quat"].copy()
    rp_out = rp.copy()
    peak_env = np.zeros(n, dtype=np.float32)
    events: list[dict] = []

    for side in (0, 1):
        for s, e in swings[side]:
            u = np.linspace(0.0, 1.0, e - s, dtype=np.float32)
            env = np.sin(math.pi * u) ** 2
            t_pos[s:e, side, 2] += lift_m * env
            peak_env[s:e] = np.maximum(peak_env[s:e], env)
            for k, t in enumerate(range(s, e)):
                q_yaw = _yaw_only_quat(t_quat[t, side])
                t_quat[t, side] = _slerp_single(
                    t_quat[t, side], q_yaw, float(0.5 * env[k])
                )
            mid = (s + e) // 2
            events.append(
                {
                    "side": side,
                    "start": int(s),
                    "end": int(e),
                    "mid": int(mid),
                    "x": float(t_pos[mid, side, 0]),
                    "y": float(t_pos[mid, side, 1]),
                }
            )
    rp_out[:, 2] += pelvis_lift_m * peak_env
    jp_out, max_err, mean_err = ik.solve_legs_ik(
        rp_out, rq, jp, t_pos, t_quat, iters=30
    )
    return rp_out, rq.copy(), jp_out, max_err, mean_err, events


def synthesize_step_up_down_clip(
    ik: G1LegIKModel,
    rp: np.ndarray,
    rq: np.ndarray,
    jp: np.ndarray,
    base_fk: dict[str, np.ndarray],
    swings: tuple[list[tuple[int, int]], list[tuple[int, int]]],
    *,
    step_h: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, float, float, dict]:
    """Synthesize step UP -> walk on step top -> step DOWN with exact 6D leg IK."""
    n = len(rp)
    t_pos = base_fk["foot_pos"].copy()
    t_quat = base_fk["foot_quat"].copy()
    rp_out = rp.copy()

    # Select 4 sequential alternating swings: up1, up2, down1, down2.
    all_sw = sorted(
        [(s, e, 0) for s, e in swings[0]] + [(s, e, 1) for s, e in swings[1]],
        key=lambda x: x[0],
    )
    up1 = next((w for w in all_sw if w[0] >= 35), all_sw[0])
    up2 = next((w for w in all_sw if w[0] > up1[0] + 5 and w[2] != up1[2]), None)
    if up2 is None:
        raise ValueError("Not enough alternating swing windows for step-up.")
    dn1 = next(
        (w for w in all_sw if w[0] >= up2[1] + 90 and w[2] == up1[2]),
        None,
    )
    if dn1 is None:
        dn1 = next(
            (w for w in all_sw if w[0] >= up2[1] + 45 and w[2] == up1[2]), None
        )
    dn2 = (
        next((w for w in all_sw if w[0] > dn1[0] + 5 and w[2] == up2[2]), None)
        if dn1 is not None
        else None
    )
    if dn1 is None or dn2 is None:
        raise ValueError("Not enough alternating swing windows for step-down.")

    def _apply_up(w: tuple[int, int, int], *, raise_pelvis: bool) -> None:
        s, e, side = w
        u = np.linspace(0.0, 1.0, e - s, dtype=np.float32)
        env = np.sin(math.pi * u) ** 2
        t_pos[s:e, side, 2] += step_h * _smoothstep(u) + 0.06 * env
        t_pos[e:, side, 2] += step_h
        for k, t in enumerate(range(s, e)):
            q_yaw = _yaw_only_quat(t_quat[t, side])
            t_quat[t, side] = _slerp_single(
                t_quat[t, side], q_yaw, float(0.5 * env[k])
            )
        # Only lift pelvis once the lead foot is planted on +H (during up2).
        if raise_pelvis:
            rp_out[s:e, 2] += step_h * _smoothstep(u)
            rp_out[e:, 2] += step_h

    def _apply_down(w: tuple[int, int, int], *, lower_pelvis: bool) -> None:
        s, e, side = w
        u = np.linspace(0.0, 1.0, e - s, dtype=np.float32)
        env = np.sin(math.pi * u) ** 2
        # Subtract the +step_h tail applied during step-up smoothly down to 0.
        t_pos[s:e, side, 2] -= step_h * _smoothstep(u) - 0.03 * env
        t_pos[e:, side, 2] -= step_h
        for k, t in enumerate(range(s, e)):
            q_yaw = _yaw_only_quat(t_quat[t, side])
            t_quat[t, side] = _slerp_single(
                t_quat[t, side], q_yaw, float(0.5 * env[k])
            )
        # Lower pelvis during dn1 so the lead foot easily reaches ground.
        if lower_pelvis:
            rp_out[s:e, 2] -= step_h * _smoothstep(u)
            rp_out[e:, 2] -= step_h

    _apply_up(up1, raise_pelvis=False)
    _apply_up(up2, raise_pelvis=True)
    _apply_down(dn1, lower_pelvis=True)
    _apply_down(dn2, lower_pelvis=False)

    jp_out, max_err, mean_err = ik.solve_legs_ik(
        rp_out, rq, jp, t_pos, t_quat, iters=30
    )
    # Record step front/back X edges halfway between swing landings for viz.
    front_x = 0.5 * (
        float(t_pos[up1[0], up1[2], 0]) + float(t_pos[up1[1], up1[2], 0])
    )
    back_x = 0.5 * (
        float(t_pos[dn1[0], dn1[2], 0]) + float(t_pos[dn1[1], dn1[2], 0])
    )
    meta = {
        "step_h": float(step_h),
        "front_x": front_x,
        "back_x": back_x,
        "up1": list(up1),
        "up2": list(up2),
        "dn1": list(dn1),
        "dn2": list(dn2),
        "n": int(n),
    }
    return rp_out, rq.copy(), jp_out, max_err, mean_err, meta


def _slice_windows(
    arrays: dict[str, np.ndarray], *, win: int = 150, stride: int = 75
) -> list[dict[str, np.ndarray]]:
    n = len(arrays["root_pos_w"])
    if n <= win:
        return [arrays]
    out: list[dict[str, np.ndarray]] = []
    start = 0
    while start + win <= n:
        out.append({k: v[start : start + win] for k, v in arrays.items()})
        start += stride
    return out


def load_atom_g1_npz(
    npz_path: Path, *, dst_fps: float = 50.0
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Load an atom_g1 G1 npz, reorder to CAT_JOINT_NAMES, resample, shift XY."""
    with np.load(npz_path, allow_pickle=True) as z:
        qpos = np.asarray(z["qpos"], dtype=np.float32)
        src_fps = float(np.asarray(z["fps"]).reshape(-1)[0])
        jnames = tuple(str(x) for x in z["robot_joint_names"].tolist())
    if qpos.ndim != 2 or qpos.shape[1] != 36:
        raise ValueError(f"Expected qpos [T, 36] in {npz_path}, got {qpos.shape}.")
    rp = qpos[:, 0:3].copy()
    rq = qpos[:, 3:7].copy()
    rq /= np.linalg.norm(rq, axis=-1, keepdims=True).clip(min=1e-8)
    jp_raw = qpos[:, 7:36]
    if jnames == CAT_JOINT_NAMES:
        jp = jp_raw.copy()
    else:
        perm = [jnames.index(n) for n in CAT_JOINT_NAMES]
        jp = jp_raw[:, perm].copy()

    if abs(src_fps - dst_fps) > 1e-6:
        dur = (len(rp) - 1) / src_fps
        n_dst = max(2, int(round(dur * dst_fps)) + 1)
        t_dst = np.linspace(0.0, len(rp) - 1, n_dst, dtype=np.float64)
        i0 = np.floor(t_dst).astype(np.int64)
        i1 = np.minimum(i0 + 1, len(rp) - 1)
        alpha = (t_dst - i0)[:, None]
        rp = ((1.0 - alpha) * rp[i0] + alpha * rp[i1]).astype(np.float32)
        jp = ((1.0 - alpha) * jp[i0] + alpha * jp[i1]).astype(np.float32)
        rq = _slerp_batch(rq[i0], rq[i1], alpha).astype(np.float32)

    rp[:, 0] -= rp[0, 0]
    rp[:, 1] -= rp[0, 1]
    return rp, rq, jp


def build_ik_v5_bank(
    csv_paths: list[Path],
    output_dir: Path,
    *,
    src_fps: float = 120.0,
    atom_npz_dir: Path | None = None,
) -> Path:
    clips_dir = output_dir / "clips"
    clips_dir.mkdir(parents=True, exist_ok=True)
    ik = G1LegIKModel()
    clips_meta: list[AmpClipMetadata] = []
    summary_meta: dict[str, dict] = {}
    ik_errors: dict[str, list[tuple[float, float]]] = {
        "overhead": [],
        "hurdle": [],
        "step": [],
    }

    def _save_family(
        clip_prefix: str,
        category: str,
        arrays: dict[str, np.ndarray],
        *,
        full_clip: bool = False,
        extra: dict | None = None,
    ) -> None:
        if full_clip:
            rel = Path("clips") / f"{clip_prefix}.npz"
            save_amp_clip_npz(output_dir / rel, fps=50.0, **arrays)
            clips_meta.append(
                AmpClipMetadata(
                    clip_id=clip_prefix,
                    path=rel.as_posix(),
                    category=category,
                    contact_type="bipedal",
                    num_frames=int(len(arrays["root_pos_w"])),
                    fps=50.0,
                    source="g1_ik_v5",
                )
            )
            if extra is not None:
                summary_meta[clip_prefix] = extra
            return
        for wi, seg in enumerate(_slice_windows(arrays, win=150, stride=75)):
            cid = f"{clip_prefix}_seg{wi:02d}"
            rel = Path("clips") / f"{cid}.npz"
            save_amp_clip_npz(output_dir / rel, fps=50.0, **seg)
            clips_meta.append(
                AmpClipMetadata(
                    clip_id=cid,
                    path=rel.as_posix(),
                    category=category,
                    contact_type="bipedal",
                    num_frames=int(len(seg["root_pos_w"])),
                    fps=50.0,
                    source="g1_ik_v5",
                )
            )
            if extra is not None:
                summary_meta[cid] = extra

    for csv_path in csv_paths:
        stem = csv_path.stem.replace("walk_forward_loop_002__", "")
        rp0, rq0, jp0 = load_g1_csv_and_align(
            csv_path, src_fps=src_fps, dst_fps=50.0
        )
        variants = [
            (f"{stem}", rp0, rq0, jp0),
            (f"{stem}_mir", *mirror_g1_trajectory(rp0, rq0, jp0)),
        ]
        for vname, rp, rq, jp in variants:
            base_fk = ik.fk_feet_and_head(rp, rq, jp)
            swings = (
                detect_swing_windows(base_fk["foot_pos"][:, 0, 2]),
                detect_swing_windows(base_fk["foot_pos"][:, 1, 2]),
            )

            # 1. Clean straight locomotion.
            loco_arr = ik.compute_amp_arrays(rp, rq, jp, fps=50.0)
            _save_family(f"loco_{vname}", "locomotion", loco_arr)

            # 2. Overhead ducking: sustained + upright->duck->upright transitions.
            n = len(rp)
            ones = np.ones(n, dtype=np.float32)
            for pname, dz, wp_add, rp_add, dx_sh in _DUCK_PROFILES:
                rp_d, rq_d, jp_d, me, ae = synthesize_duck_clip(
                    ik,
                    rp,
                    rq,
                    jp,
                    base_fk,
                    dz=dz,
                    waist_pitch_add=wp_add,
                    root_pitch_add=rp_add,
                    root_x_shift=dx_sh,
                    alpha=ones,
                )
                ik_errors["overhead"].append((me, ae))
                fk_d = ik.fk_feet_and_head(rp_d, rq_d, jp_d)
                arr_d = ik.compute_amp_arrays(rp_d, rq_d, jp_d, fps=50.0)
                _save_family(
                    f"duck_{pname}_{vname}",
                    "overhead",
                    arr_d,
                    extra={
                        "profile": pname,
                        "min_head_z": float(fk_d["head_z"].min()),
                        "max_head_z": float(fk_d["head_z"].max()),
                        "ik_max_err": me,
                    },
                )

                # Smooth 3.0 s (150 frame) upright -> duck -> upright transition.
                win = min(150, n)
                t_sec = np.arange(win, dtype=np.float32) / 50.0
                alpha = np.zeros(win, dtype=np.float32)
                up_m = (t_sec >= 0.6) & (t_sec < 1.1)
                hold_m = (t_sec >= 1.1) & (t_sec < 1.9)
                dn_m = (t_sec >= 1.9) & (t_sec < 2.4)
                alpha[up_m] = 0.5 * (
                    1.0 - np.cos(math.pi * (t_sec[up_m] - 0.6) / 0.5)
                )
                alpha[hold_m] = 1.0
                alpha[dn_m] = 0.5 * (
                    1.0 + np.cos(math.pi * (t_sec[dn_m] - 1.9) / 0.5)
                )
                sub_fk = {k: v[:win] for k, v in base_fk.items()}
                rp_t, rq_t, jp_t, me_t, ae_t = synthesize_duck_clip(
                    ik,
                    rp[:win],
                    rq[:win],
                    jp[:win],
                    sub_fk,
                    dz=dz,
                    waist_pitch_add=wp_add,
                    root_pitch_add=rp_add,
                    root_x_shift=dx_sh,
                    alpha=alpha,
                )
                ik_errors["overhead"].append((me_t, ae_t))
                fk_t = ik.fk_feet_and_head(rp_t, rq_t, jp_t)
                arr_t = ik.compute_amp_arrays(rp_t, rq_t, jp_t, fps=50.0)
                _save_family(
                    f"ducktrans_{pname}_{vname}",
                    "overhead",
                    arr_t,
                    full_clip=True,
                    extra={
                        "profile": f"trans_{pname}",
                        "min_head_z": float(fk_t["head_z"].min()),
                        "x_duck_start": float(rp_t[int(0.8 * 50), 0]),
                        "x_duck_end": float(rp_t[int(2.1 * 50), 0]),
                        "ik_max_err": me_t,
                    },
                )

            # 3. Hurdle step-over clips.
            for lift in (0.10, 0.14, 0.18):
                rp_h, rq_h, jp_h, me_h, ae_h, ev = synthesize_hurdle_clip(
                    ik, rp, rq, jp, base_fk, swings, lift_m=lift
                )
                ik_errors["hurdle"].append((me_h, ae_h))
                arr_h = ik.compute_amp_arrays(rp_h, rq_h, jp_h, fps=50.0)
                tag = f"hurdle_{int(round(lift * 100)):02d}_{vname}"
                _save_family(
                    tag,
                    "low_obstacle",
                    arr_h,
                    extra={"lift_m": lift, "events": ev, "ik_max_err": me_h},
                )

            # 4. Step-up -> walk on top -> step-down clips.
            for step_h in (0.08, 0.12, 0.16):
                rp_s, rq_s, jp_s, me_s, ae_s, smeta = synthesize_step_up_down_clip(
                    ik, rp, rq, jp, base_fk, swings, step_h=step_h
                )
                ik_errors["step"].append((me_s, ae_s))
                arr_s = ik.compute_amp_arrays(rp_s, rq_s, jp_s, fps=50.0)
                tag = f"step_{int(round(step_h * 100)):02d}_{vname}"
                _save_family(
                    tag,
                    "low_obstacle",
                    arr_s,
                    extra={**smeta, "ik_max_err": me_s},
                )
                # Also keep one contiguous showcase copy for video rendering.
                if vname == stem and abs(step_h - 0.12) < 1e-3 or (
                    vname == stem and abs(step_h - 0.16) < 1e-3
                ):
                    save_amp_clip_npz(
                        output_dir / f"showcase_{tag}.npz", fps=50.0, **arr_s
                    )
                    summary_meta[f"showcase_{tag}"] = smeta

    if atom_npz_dir is not None and atom_npz_dir.is_dir():
        for npz_path in sorted(atom_npz_dir.glob("*.npz")):
            rp_a, rq_a, jp_a = load_atom_g1_npz(npz_path, dst_fps=50.0)
            stem_a = npz_path.stem.replace("_stageii_unitree_g1", "")
            stem_a = stem_a.replace("_-__", "_").replace("_-_", "_")
            if "stand" in stem_a.lower():
                for tag_a, r_p, r_q, j_p in (
                    (f"stand_{stem_a}", rp_a, rq_a, jp_a),
                    (
                        f"stand_{stem_a}_mir",
                        *mirror_g1_trajectory(rp_a, rq_a, jp_a),
                    ),
                ):
                    arr_a = ik.compute_amp_arrays(r_p, r_q, j_p, fps=50.0)
                    _save_family(tag_a, "stand", arr_a, full_clip=True)
            else:
                items_a = [(f"atom_{stem_a}", rp_a, rq_a, jp_a)]
                if "forward_only" in stem_a.lower():
                    items_a.append(
                        (
                            f"atom_{stem_a}_mir",
                            *mirror_g1_trajectory(rp_a, rq_a, jp_a),
                        )
                    )
                for tag_a, r_p, r_q, j_p in items_a:
                    arr_a = ik.compute_amp_arrays(r_p, r_q, j_p, fps=50.0)
                    _save_family(tag_a, "locomotion", arr_a)

    manifest_path = output_dir / "manifest.json"
    digest = write_amp_manifest(manifest_path, clips_meta)
    (output_dir / "synthesis_meta.json").write_text(
        json.dumps(summary_meta, indent=2) + "\n", encoding="utf-8"
    )
    print(f"Built {len(clips_meta)} clips -> {manifest_path} (sha256={digest[:12]})")
    for fam, errs in ik_errors.items():
        if errs:
            mx = max(e[0] for e in errs)
            mn = float(np.mean([e[1] for e in errs]))
            print(
                f"  IK [{fam:8s}]: max_err={mx * 1000:.2f} mm, "
                f"mean_err={mn * 1000:.2f} mm"
            )
    return manifest_path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--csvs", type=Path, nargs="+", required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--src-fps", type=float, default=120.0)
    parser.add_argument("--atom-npz-dir", type=Path, default=None)
    args = parser.parse_args()
    build_ik_v5_bank(
        args.csvs,
        args.output_dir,
        src_fps=args.src_fps,
        atom_npz_dir=args.atom_npz_dir,
    )


if __name__ == "__main__":
    main()
