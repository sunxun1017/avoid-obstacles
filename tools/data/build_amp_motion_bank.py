"""Build standardized 50 Hz 29-DoF AMP motion clips from LAFAN1 G1 CSV files.

Uses CPU MuJoCo forward kinematics on the native mjlab G1 model to compute exact
world-space key-body positions and XY/yaw-invariant 83-dim AMP observations.
"""

from __future__ import annotations

import argparse
import pickle
from pathlib import Path

import numpy as np
import torch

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


def classify_lafan_clip(stem: str) -> tuple[str, str]:
    """Map LAFAN1 clip filename stem to (category, contact_type)."""
    lower = stem.lower()
    if lower.startswith("obstacles"):
        return "low_obstacle", "bipedal"
    if lower.startswith("jumps"):
        return "low_obstacle", "bipedal"
    if lower.startswith("fight") or "dodge" in lower or "sidestep" in lower:
        return "dodge", "bipedal"
    if lower.startswith("ground") or "crawl" in lower or "fallandgetup" in lower:
        return "overhead", "hand_contact"
    if "crouch" in lower or "duck" in lower or "aiming" in lower:
        return "overhead", "bipedal"
    if "uneven" in lower or "terrain" in lower or "stair" in lower:
        return "irregular", "bipedal"
    return "locomotion", "bipedal"


def _slerp_batch(q0: np.ndarray, q1: np.ndarray, alpha: np.ndarray) -> np.ndarray:
    """Batch quaternion SLERP for wxyz unit quaternions."""
    dot = np.sum(q0 * q1, axis=-1, keepdims=True)
    q1 = np.where(dot < 0.0, -q1, q1)
    dot = np.clip(np.abs(dot), 0.0, 1.0)
    theta = np.arccos(dot)
    sin_theta = np.sin(theta)
    use_lerp = sin_theta < 1e-5
    w0 = np.where(
        use_lerp,
        1.0 - alpha,
        np.sin((1.0 - alpha) * theta) / np.where(use_lerp, 1.0, sin_theta),
    )
    w1 = np.where(
        use_lerp, alpha, np.sin(alpha * theta) / np.where(use_lerp, 1.0, sin_theta)
    )
    out = w0 * q0 + w1 * q1
    return out / np.linalg.norm(out, axis=-1, keepdims=True).clip(min=1e-8)


def resample_trajectory(
    root_pos: np.ndarray,
    root_quat_wxyz: np.ndarray,
    joint_pos: np.ndarray,
    *,
    src_fps: float,
    dst_fps: float = 50.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Resample root pose and 29-DoF joints from src_fps to dst_fps."""
    n_src = len(root_pos)
    if n_src < 2:
        raise ValueError("Source trajectory must have >= 2 frames.")
    if abs(src_fps - dst_fps) < 1e-6:
        return root_pos.copy(), root_quat_wxyz.copy(), joint_pos.copy()

    duration = (n_src - 1) / src_fps
    n_dst = max(2, int(round(duration * dst_fps)) + 1)
    t_dst = np.linspace(0.0, n_src - 1, n_dst, dtype=np.float64)
    i0 = np.floor(t_dst).astype(np.int64)
    i1 = np.minimum(i0 + 1, n_src - 1)
    alpha = (t_dst - i0)[:, None]

    pos_out = (1.0 - alpha) * root_pos[i0] + alpha * root_pos[i1]
    q_out = (1.0 - alpha) * joint_pos[i0] + alpha * joint_pos[i1]
    quat_out = _slerp_batch(root_quat_wxyz[i0], root_quat_wxyz[i1], alpha)
    return (
        pos_out.astype(np.float32),
        quat_out.astype(np.float32),
        q_out.astype(np.float32),
    )


def load_lafan_g1_csv(csv_path: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Load LAFAN1_Retargeting_Dataset G1 CSV (36 cols: xyz, qxqyqzqw, 29 joints)."""
    raw = np.loadtxt(csv_path, delimiter=",", dtype=np.float32)
    if raw.ndim != 2 or raw.shape[1] != 36:
        raise ValueError(f"Expected 36 columns in {csv_path}, got {raw.shape}.")
    root_pos = raw[:, 0:3]
    # LAFAN1_Retargeting_Dataset stores root quat as xyzw -> convert to wxyz.
    root_quat_wxyz = np.concatenate([raw[:, 6:7], raw[:, 3:6]], axis=-1)
    root_quat_wxyz /= np.linalg.norm(root_quat_wxyz, axis=-1, keepdims=True).clip(
        min=1e-8
    )
    joint_pos = raw[:, 7:36]
    return root_pos, root_quat_wxyz, joint_pos


def compute_fk_amp_clip(
    root_pos: np.ndarray,
    root_quat_wxyz: np.ndarray,
    joint_pos: np.ndarray,
    *,
    fps: float = 50.0,
) -> dict[str, np.ndarray]:
    """Run CPU MuJoCo FK on native mjlab G1 to compute velocities and AMP obs."""
    import mujoco
    from mjlab.asset_zoo.robots import get_g1_robot_cfg

    robot_cfg = get_g1_robot_cfg()
    spec = robot_cfg.spec_fn()
    model = spec.compile()
    data = mujoco.MjData(model)

    joint_qpos_adr = []
    for name in CAT_JOINT_NAMES:
        jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, name)
        if jid < 0:
            raise RuntimeError(f"Joint {name} not found in mjlab G1 model.")
        joint_qpos_adr.append(int(model.jnt_qposadr[jid]))
    joint_qpos_adr_arr = np.asarray(joint_qpos_adr, dtype=np.int64)

    body_ids = []
    for bname in AMP_KEY_BODY_NAMES:
        bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, bname)
        if bid < 0:
            raise RuntimeError(f"Body {bname} not found in mjlab G1 model.")
        body_ids.append(bid)

    num_frames = len(root_pos)
    key_body_pos_w = np.zeros((num_frames, len(body_ids), 3), dtype=np.float32)

    for t in range(num_frames):
        data.qpos[:] = 0.0
        data.qpos[0:3] = root_pos[t]
        data.qpos[3:7] = root_quat_wxyz[t]
        data.qpos[joint_qpos_adr_arr] = joint_pos[t]
        mujoco.mj_forward(model, data)
        for bi, bid in enumerate(body_ids):
            key_body_pos_w[t, bi] = data.xpos[bid]

    dt = 1.0 / fps
    joint_vel = np.gradient(joint_pos, dt, axis=0).astype(np.float32)
    root_lin_vel_w = np.gradient(root_pos, dt, axis=0).astype(np.float32)

    # Angular velocity in world frame from quaternion finite difference.
    q_prev = root_quat_wxyz[:-1]
    q_next = root_quat_wxyz[1:]
    dot = np.sum(q_prev * q_next, axis=-1, keepdims=True)
    q_next = np.where(dot < 0.0, -q_next, q_next)
    # dq = q_next * conj(q_prev)
    w1, x1, y1, z1 = q_next.T
    w2, x2, y2, z2 = q_prev[:, 0], -q_prev[:, 1], -q_prev[:, 2], -q_prev[:, 3]
    dq_w = w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2
    dq_x = w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2
    dq_y = w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2
    dq_z = w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2
    vec = np.stack([dq_x, dq_y, dq_z], axis=-1)
    v_norm = np.linalg.norm(vec, axis=-1, keepdims=True)
    angle = 2.0 * np.arctan2(v_norm, np.clip(dq_w[:, None], -1.0, 1.0))
    omega = np.where(
        v_norm > 1e-8, vec / np.where(v_norm > 1e-8, v_norm, 1.0) * (angle / dt), 0.0
    )
    root_ang_vel_w = np.concatenate([omega, omega[-1:]], axis=0).astype(np.float32)

    amp_obs = extract_amp_observation(
        joint_pos=torch.from_numpy(joint_pos),
        joint_vel=torch.from_numpy(joint_vel),
        root_pos_w=torch.from_numpy(root_pos),
        root_quat_wxyz=torch.from_numpy(root_quat_wxyz),
        root_lin_vel_w=torch.from_numpy(root_lin_vel_w),
        root_ang_vel_w=torch.from_numpy(root_ang_vel_w),
        key_body_pos_w=torch.from_numpy(key_body_pos_w),
    ).numpy()

    return {
        "amp_obs": amp_obs,
        "joint_pos": joint_pos,
        "joint_vel": joint_vel,
        "root_pos_w": root_pos,
        "root_quat_wxyz": root_quat_wxyz,
        "root_lin_vel_w": root_lin_vel_w,
        "root_ang_vel_w": root_ang_vel_w,
    }


def load_gmr_pkl(
    pkl_path: Path,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    """Load a GMR retargeted G1 .pkl clip (root_pos, root_rot xyzw, dof_pos, fps)."""
    with pkl_path.open("rb") as f:
        data = pickle.load(f)
    root_pos = np.asarray(data["root_pos"], dtype=np.float32)
    root_rot = np.asarray(data["root_rot"], dtype=np.float32)
    if root_rot.shape[-1] != 4:
        raise ValueError(
            f"Unexpected root_rot shape in {pkl_path}: {root_rot.shape}"
        )
    root_quat_wxyz = np.concatenate([root_rot[:, 3:4], root_rot[:, 0:3]], axis=-1)
    root_quat_wxyz /= np.linalg.norm(root_quat_wxyz, axis=-1, keepdims=True).clip(
        min=1e-8
    )
    joint_pos = np.asarray(data["dof_pos"], dtype=np.float32)
    if joint_pos.shape[1] != 29:
        raise ValueError(f"Expected 29 DoF in {pkl_path}, got {joint_pos.shape}.")
    fps = float(data.get("fps", 30.0))
    return root_pos, root_quat_wxyz, joint_pos, fps


def _is_excluded(stem: str, exclude_prefixes: tuple[str, ...]) -> bool:
    lower = stem.lower()
    return any(lower.startswith(p.lower()) for p in exclude_prefixes if p)


def extract_clean_segments(
    arrays: dict[str, np.ndarray],
    *,
    min_root_z: float = 0.45,
    max_joint_vel: float = 25.0,
    min_len: int = 30,
    window_len: int = 150,
) -> list[dict[str, np.ndarray]]:
    """Split a clip into physically valid, contiguous sub-clips (no stitching)."""
    root_z = arrays["root_pos_w"][:, 2]
    max_dq = np.max(np.abs(arrays["joint_vel"]), axis=-1)
    finite = np.all(np.isfinite(arrays["amp_obs"]), axis=-1)
    valid = finite & (root_z >= min_root_z) & (max_dq <= max_joint_vel)

    segments: list[dict[str, np.ndarray]] = []
    n = len(valid)
    i = 0
    while i < n:
        if not valid[i]:
            i += 1
            continue
        j = i
        while j < n and valid[j]:
            j += 1
        start = i
        while j - start >= min_len:
            end = min(start + window_len, j)
            if j - end < min_len:
                end = j
            segments.append({k: v[start:end] for k, v in arrays.items()})
            start = end
        i = j
    return segments


def classify_segment_kinematics(
    amp_obs: np.ndarray, joint_pos: np.ndarray, stem: str
) -> tuple[str, str]:
    """Classify a clean contiguous segment by measured physical kinematics."""
    root_z = amp_obs[:, 58]
    torso_z_b = amp_obs[:, 82]
    grav_z = amp_obs[:, 61]
    head_z = root_z + torso_z_b + 0.40 * np.clip(-grav_z, 0.0, 1.0)
    waist_pitch_deg = np.degrees(joint_pos[:, 14])
    foot_diff = np.abs(amp_obs[:, 70] - amp_obs[:, 73])
    vy = np.abs(amp_obs[:, 63])

    if (
        float(np.percentile(head_z, 25)) < 1.16
        and float(np.percentile(waist_pitch_deg, 75)) > 15.0
    ):
        return "overhead", "bipedal"
    if float(np.percentile(foot_diff, 95)) > 0.18:
        return "low_obstacle", "bipedal"
    if float(np.percentile(vy, 95)) > 0.75:
        return "dodge", "bipedal"
    return classify_lafan_clip(stem)


def build_from_lafan_csv_dir(
    csv_dir: Path,
    output_dir: Path,
    *,
    gmr_pkl_dir: Path | None = None,
    exclude_prefixes: tuple[str, ...] = ("dance", "fallandgetup", "aiming"),
    src_fps: float = 30.0,
    dst_fps: float = 50.0,
    min_root_z: float = 0.45,
    max_joint_vel: float = 25.0,
    window_len: int = 150,
    max_clips: int | None = None,
) -> Path:
    """Convert clean G1 CSV and GMR .pkl clips into a physically cleaned AMP bank."""
    csv_files = [
        p
        for p in sorted(csv_dir.glob("*.csv"))
        if not _is_excluded(p.stem, exclude_prefixes)
    ]
    pkl_files: list[Path] = []
    if gmr_pkl_dir is not None and gmr_pkl_dir.is_dir():
        pkl_files = [
            p
            for p in sorted(gmr_pkl_dir.glob("*.pkl"))
            if not _is_excluded(p.stem, exclude_prefixes)
        ]
    if max_clips is not None:
        csv_files = csv_files[:max_clips]
    if not csv_files and not pkl_files:
        raise FileNotFoundError(f"No matching .csv or .pkl files in {csv_dir}")

    clips_meta: list[AmpClipMetadata] = []
    clips_dir = output_dir / "clips"
    clips_dir.mkdir(parents=True, exist_ok=True)

    sources: list[tuple[Path, str]] = [
        *((p, "LAFAN1_Retargeting_Dataset") for p in csv_files),
        *((p, "Ubisoft_LAFAN1_GMR") for p in pkl_files),
    ]

    for src_path, source_name in sources:
        if src_path.suffix == ".csv":
            root_pos, root_quat, q = load_lafan_g1_csv(src_path)
            in_fps = src_fps
        else:
            root_pos, root_quat, q, in_fps = load_gmr_pkl(src_path)
        root_pos, root_quat, q = resample_trajectory(
            root_pos, root_quat, q, src_fps=in_fps, dst_fps=dst_fps
        )
        arrays = compute_fk_amp_clip(root_pos, root_quat, q, fps=dst_fps)
        segments = extract_clean_segments(
            arrays,
            min_root_z=min_root_z,
            max_joint_vel=max_joint_vel,
            window_len=window_len,
        )
        for seg_idx, seg in enumerate(segments):
            category, contact_type = classify_segment_kinematics(
                seg["amp_obs"], seg["joint_pos"], src_path.stem
            )
            clip_id = f"{src_path.stem}_seg{seg_idx:03d}"
            rel_path = Path("clips") / f"{clip_id}.npz"
            save_amp_clip_npz(output_dir / rel_path, fps=dst_fps, **seg)
            clips_meta.append(
                AmpClipMetadata(
                    clip_id=clip_id,
                    path=rel_path.as_posix(),
                    category=category,
                    contact_type=contact_type,
                    num_frames=int(seg["amp_obs"].shape[0]),
                    fps=dst_fps,
                    source=source_name,
                    license="research",
                )
            )

    manifest_path = output_dir / "manifest.json"
    digest = write_amp_manifest(manifest_path, clips_meta)
    print(
        f"Built {len(clips_meta)} clean AMP segments -> {manifest_path} "
        f"(sha256={digest[:12]})"
    )
    return manifest_path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--csv-dir", type=Path, required=True)
    parser.add_argument("--gmr-pkl-dir", type=Path, default=None)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument(
        "--exclude-prefixes",
        type=str,
        default="dance,fallandgetup,aiming",
        help="Comma-separated filename prefixes to exclude.",
    )
    parser.add_argument("--src-fps", type=float, default=30.0)
    parser.add_argument("--dst-fps", type=float, default=50.0)
    parser.add_argument("--min-root-z", type=float, default=0.45)
    parser.add_argument("--max-joint-vel", type=float, default=25.0)
    parser.add_argument("--window-len", type=int, default=150)
    parser.add_argument("--max-clips", type=int, default=None)
    args = parser.parse_args()
    excludes = tuple(
        x.strip() for x in args.exclude_prefixes.split(",") if x.strip()
    )
    build_from_lafan_csv_dir(
        args.csv_dir,
        args.output_dir,
        gmr_pkl_dir=args.gmr_pkl_dir,
        exclude_prefixes=excludes,
        src_fps=args.src_fps,
        dst_fps=args.dst_fps,
        min_root_z=args.min_root_z,
        max_joint_vel=args.max_joint_vel,
        window_len=args.window_len,
        max_clips=args.max_clips,
    )


if __name__ == "__main__":
    main()
