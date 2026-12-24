"""GPU-backed 29-DoF AMP motion clip bank with category-balanced sampling."""

from __future__ import annotations

import hashlib
import io
import json
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch
from torch import Tensor

from embodied_learning.data.amp_features import (
    AMP_CATEGORIES,
    AMP_CONTACT_TYPES,
    AMP_FRAME_DIM,
    AMP_JOINT_DIM,
    AmpFeatureSpec,
)

AMP_CONTEXT_NAMES = ("locomotion", "overhead", "hurdle", "stand", "step")
_CLIP_WIDTHS = {
    "amp_obs": AMP_FRAME_DIM,
    "joint_pos": AMP_JOINT_DIM,
    "joint_vel": AMP_JOINT_DIM,
    "root_pos_w": 3,
    "root_quat_wxyz": 4,
    "root_lin_vel_w": 3,
    "root_ang_vel_w": 3,
}


def _frame_metadata(
    n: int,
    frame_context: np.ndarray | None,
    rsi_valid: np.ndarray | None,
    phase_weight: np.ndarray | None,
) -> dict[str, np.ndarray]:
    """Validate optional per-frame metadata when writing and reading clips."""
    arrays = {}
    if frame_context is not None:
        ctx = np.asarray(frame_context)
        if (
            ctx.shape != (n,)
            or ctx.dtype.kind not in "iu"
            or (ctx < 0).any()
            or (ctx >= len(AMP_CONTEXT_NAMES)).any()
        ):
            raise ValueError("Expected integer frame_context [T] in [0, 4].")
        arrays["frame_context"] = ctx.astype(np.int64)
    if rsi_valid is not None:
        valid = np.asarray(rsi_valid)
        if valid.shape != (n,) or valid.dtype.kind != "b":
            raise ValueError("Expected boolean rsi_valid [T].")
        arrays["rsi_valid"] = valid
    if phase_weight is not None:
        weight = np.asarray(phase_weight, dtype=np.float32)
        if (
            weight.shape != (n,)
            or not np.isfinite(weight).all()
            or (weight < 0).any()
        ):
            raise ValueError("Expected finite nonnegative phase_weight [T].")
        arrays["phase_weight"] = weight
    return arrays


@dataclass(frozen=True)
class AmpClipMetadata:
    """Metadata for a single standardized 50 Hz 29-DoF AMP clip."""

    clip_id: str
    path: str
    category: str
    contact_type: str
    num_frames: int
    fps: float
    source: str
    license: str = "research"
    sha256: str | None = None

    def __post_init__(self) -> None:
        if self.category not in AMP_CATEGORIES:
            raise ValueError(f"Unknown AMP category: {self.category}")
        if self.contact_type not in AMP_CONTACT_TYPES:
            raise ValueError(f"Unknown AMP contact_type: {self.contact_type}")
        if self.num_frames < 2:
            raise ValueError("AMP clip must have at least 2 frames.")
        if not np.isfinite(self.fps) or self.fps <= 0:
            raise ValueError("AMP clip fps must be positive.")


def manifest_sha256(manifest_path: Path) -> str:
    """Return SHA256 hex digest of a motion bank manifest file."""
    return hashlib.sha256(manifest_path.read_bytes()).hexdigest()


def _read_frames(
    data: np.lib.npyio.NpzFile, meta: AmpClipMetadata, schema_fps: float | None
) -> dict[str, np.ndarray]:
    """Validate every v6 frame, including the last (transition destination)."""
    strict = meta.source == "g1_scene_v6"
    if strict:
        required = {
            *_CLIP_WIDTHS,
            "fps",
            "frame_context",
            "phase_weight",
            "rsi_valid",
        }
        missing = required.difference(data.files)
        if missing:
            raise ValueError(f"{meta.clip_id} missing arrays: {sorted(missing)}")
        fps = data["fps"]
        if (
            fps.size != 1
            or fps.item() != meta.fps
            or meta.fps != schema_fps
            or meta.fps != AmpFeatureSpec().fps
        ):
            raise ValueError(f"{meta.clip_id} requires matching 50 Hz fps.")
    arrays = {}
    for key, width in _CLIP_WIDTHS.items():
        values = np.asarray(data[key], dtype=np.float32)
        if strict:
            if values.shape != (meta.num_frames, width):
                raise ValueError(
                    f"{meta.clip_id} expected {key} [{meta.num_frames}, {width}]."
                )
            if not np.isfinite(values).all():
                raise ValueError(f"{meta.clip_id} contains non-finite {key}.")
        arrays[key] = values
    return arrays


def save_amp_clip_npz(
    output_path: Path,
    *,
    amp_obs: np.ndarray,
    joint_pos: np.ndarray,
    joint_vel: np.ndarray,
    root_pos_w: np.ndarray,
    root_quat_wxyz: np.ndarray,
    root_lin_vel_w: np.ndarray,
    root_ang_vel_w: np.ndarray,
    fps: float = 50.0,
    frame_context: np.ndarray | None = None,
    rsi_valid: np.ndarray | None = None,
    phase_weight: np.ndarray | None = None,
) -> None:
    """Persist a standardized 29-DoF AMP motion clip to compressed .npz."""
    amp_arr = np.asarray(amp_obs, dtype=np.float32)
    q_arr = np.asarray(joint_pos, dtype=np.float32)
    dq_arr = np.asarray(joint_vel, dtype=np.float32)
    if amp_arr.ndim != 2 or amp_arr.shape[1] != AMP_FRAME_DIM:
        raise ValueError(f"Expected amp_obs [T, {AMP_FRAME_DIM}].")
    if q_arr.shape != (len(amp_arr), AMP_JOINT_DIM) or dq_arr.shape != q_arr.shape:
        raise ValueError(f"Expected joint_pos/vel [T, {AMP_JOINT_DIM}].")
    if not (
        np.isfinite(amp_arr).all()
        and np.isfinite(q_arr).all()
        and np.isfinite(dq_arr).all()
    ):
        raise ValueError("AMP clip contains non-finite values.")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        output_path,
        amp_obs=amp_arr,
        joint_pos=q_arr,
        joint_vel=dq_arr,
        root_pos_w=np.asarray(root_pos_w, dtype=np.float32),
        root_quat_wxyz=np.asarray(root_quat_wxyz, dtype=np.float32),
        root_lin_vel_w=np.asarray(root_lin_vel_w, dtype=np.float32),
        root_ang_vel_w=np.asarray(root_ang_vel_w, dtype=np.float32),
        fps=np.asarray([fps], dtype=np.float32),
        schema_version=np.asarray([AmpFeatureSpec().version]),
        **_frame_metadata(len(amp_arr), frame_context, rsi_valid, phase_weight),
    )


def write_amp_manifest(
    manifest_path: Path,
    clips: list[AmpClipMetadata],
    *,
    spec: AmpFeatureSpec | None = None,
) -> str:
    """Write manifest.json for an AMP motion bank and return its SHA256."""
    feature_spec = spec or AmpFeatureSpec()
    payload = {
        "schema": asdict(feature_spec),
        "num_clips": len(clips),
        "clips": [
            {k: v for k, v in asdict(clip).items() if v is not None}
            for clip in clips
        ],
    }
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    return manifest_sha256(manifest_path)


class AmpMotionBank:
    """In-memory GPU/CPU bank of standardized 29-DoF AMP state transitions."""

    def __init__(
        self,
        *,
        s_t: Tensor,
        s_next: Tensor,
        category_ids: Tensor,
        categories: tuple[str, ...],
        clips: tuple[AmpClipMetadata, ...],
        ref_joint_pos: Tensor | None = None,
        ref_joint_vel: Tensor | None = None,
        ref_root_pos_w: Tensor | None = None,
        ref_root_quat_wxyz: Tensor | None = None,
        ref_root_lin_vel_w: Tensor | None = None,
        ref_root_ang_vel_w: Tensor | None = None,
        manifest_digest: str = "",
        transition_context: Tensor | None = None,
        phase_weight: Tensor | None = None,
        rsi_valid: Tensor | None = None,
    ) -> None:
        if (
            s_t.ndim != 2
            or s_t.shape != s_next.shape
            or s_t.shape[1] != AMP_FRAME_DIM
        ):
            raise ValueError(f"Expected s_t/s_next [N, {AMP_FRAME_DIM}].")
        if len(s_t) == 0:
            raise ValueError("AmpMotionBank cannot be empty.")
        self.s_t = s_t
        self.s_next = s_next
        self.category_ids = category_ids
        self.categories = categories
        self.clips = clips
        self.ref_joint_pos = ref_joint_pos
        self.ref_joint_vel = ref_joint_vel
        self.ref_root_pos_w = ref_root_pos_w
        self.ref_root_quat_wxyz = ref_root_quat_wxyz
        self.ref_root_lin_vel_w = ref_root_lin_vel_w
        self.ref_root_ang_vel_w = ref_root_ang_vel_w
        self.manifest_digest = manifest_digest
        self.device = s_t.device

        self._indices_by_category: dict[str, Tensor] = {}
        self._context_pools: dict[int, tuple[Tensor, Tensor]] = {}
        self._rsi_indices: dict[str, Tensor] = {}
        for idx, cat in enumerate(categories):
            matches = torch.nonzero(category_ids == idx, as_tuple=False).squeeze(-1)
            if len(matches) > 0:
                self._indices_by_category[cat] = matches
                if rsi_valid is not None:
                    safe = matches[rsi_valid[matches]]
                    if len(safe):
                        self._rsi_indices[cat] = safe
        if transition_context is not None:
            if phase_weight is None:
                phase_weight = torch.ones_like(
                    transition_context, dtype=torch.float32
                )
            for i in range(len(AMP_CONTEXT_NAMES)):
                pool = torch.where((transition_context == i) & (phase_weight > 0))[0]
                if len(pool):
                    self._context_pools[i] = (pool, phase_weight[pool])

    @property
    def num_transitions(self) -> int:
        return int(self.s_t.shape[0])

    @property
    def available_categories(self) -> tuple[str, ...]:
        return tuple(self._indices_by_category.keys())

    @property
    def available_contexts(self) -> tuple[int, ...]:
        """Return the codes with positive-weight expert transitions."""
        return tuple(self._context_pools)

    @property
    def num_valid_rsi(self) -> int:
        """Count eligible locomotion reset frames at the starts of transitions."""
        return len(self._rsi_indices.get("locomotion", ()))

    @classmethod
    def from_manifest(
        cls,
        manifest_path: str | Path,
        *,
        device: str | torch.device = "cpu",
        allowed_categories: tuple[str, ...] | None = None,
        allowed_contact_types: tuple[str, ...] | None = None,
        exclude_clip_prefixes: tuple[str, ...] = (),
    ) -> AmpMotionBank:
        """Load all matching clips from manifest.json into contiguous tensors."""
        path = Path(manifest_path)
        raw = json.loads(path.read_text(encoding="utf-8"))
        spec = AmpFeatureSpec()
        if raw.get("schema", {}).get("version") != spec.version:
            raise ValueError("AMP manifest schema version mismatch.")

        clips_meta: list[AmpClipMetadata] = []
        s_t_list: list[np.ndarray] = []
        s_next_list: list[np.ndarray] = []
        cat_id_list: list[np.ndarray] = []
        q_list: list[np.ndarray] = []
        dq_list: list[np.ndarray] = []
        pos_list: list[np.ndarray] = []
        quat_list: list[np.ndarray] = []
        lin_list: list[np.ndarray] = []
        ang_list: list[np.ndarray] = []
        contexts: list[np.ndarray] = []
        weights: list[np.ndarray] = []
        rsi_masks: list[np.ndarray] = []

        cat_to_id = {name: i for i, name in enumerate(AMP_CATEGORIES)}

        for item in raw["clips"]:
            meta = AmpClipMetadata(**item)
            if (
                allowed_categories is not None
                and meta.category not in allowed_categories
            ):
                continue
            if (
                allowed_contact_types is not None
                and meta.contact_type not in allowed_contact_types
            ):
                continue
            if exclude_clip_prefixes and any(
                meta.clip_id.lower().startswith(p.lower())
                for p in exclude_clip_prefixes
                if p
            ):
                continue
            clip_file = Path(meta.path)
            if not clip_file.is_absolute():
                clip_file = path.parent / clip_file
            source: Path | io.BytesIO = clip_file
            if meta.sha256 is not None:
                content = clip_file.read_bytes()
                if hashlib.sha256(content).hexdigest() != meta.sha256:
                    raise ValueError(f"AMP clip sha256 mismatch in {clip_file}.")
                source = io.BytesIO(content)
            with np.load(source) as data:
                arrays = _read_frames(data, meta, raw["schema"].get("fps"))
                obs = arrays["amp_obs"]
                if obs.ndim != 2 or len(obs) < 2 or obs.shape[1] != AMP_FRAME_DIM:
                    raise ValueError(f"Invalid amp_obs shape in {clip_file}.")
                s_t_list.append(obs[:-1])
                s_next_list.append(obs[1:])
                cat_id_list.append(
                    np.full(
                        obs.shape[0] - 1, cat_to_id[meta.category], dtype=np.int64
                    )
                )
                q_list.append(arrays["joint_pos"][:-1])
                dq_list.append(arrays["joint_vel"][:-1])
                pos_list.append(arrays["root_pos_w"][:-1])
                quat_list.append(arrays["root_quat_wxyz"][:-1])
                root_lin = arrays["root_lin_vel_w"]
                lin_list.append(root_lin[:-1])
                ang_list.append(arrays["root_ang_vel_w"][:-1])
                tags = _frame_metadata(
                    len(obs),
                    data.get("frame_context"),
                    data.get("rsi_valid"),
                    data.get("phase_weight"),
                )
                context = tags.get("frame_context")
                if context is None:
                    # V5 stored both hurdles and steps as low_obstacle.
                    legacy = {"locomotion": 0, "overhead": 1, "stand": 3}
                    code = legacy.get(meta.category, -1)
                    if meta.category == "low_obstacle":
                        code = 4 if meta.clip_id.lower().startswith("step_") else 2
                    context = np.full(len(obs), code, dtype=np.int64)
                # The environment labels the state after the action. RSI resets
                # to the source frame and must be screened at that position.
                contexts.append(context[1:])
                weight = tags.get("phase_weight", np.ones(len(obs), np.float32))
                weights.append(weight[1:])
                safe = tags.get("rsi_valid")
                if safe is None:
                    # Body-frame forward speed and yaw rate use the v1 layout.
                    safe = (
                        (obs[:, 62] > 0.25)
                        & (np.abs(obs[:, 67]) < 0.60)
                        & (root_lin[:, 0] > 0.25)
                        & (meta.category == "locomotion")
                    )
                rsi_masks.append((safe & (context == 0))[:-1])
                clips_meta.append(meta)

        if not s_t_list:
            raise ValueError(f"No matching AMP clips found in {path}.")

        dev = torch.device(device)
        return cls(
            s_t=torch.from_numpy(np.concatenate(s_t_list, axis=0)).to(dev),
            s_next=torch.from_numpy(np.concatenate(s_next_list, axis=0)).to(dev),
            category_ids=torch.from_numpy(np.concatenate(cat_id_list, axis=0)).to(
                dev
            ),
            categories=AMP_CATEGORIES,
            clips=tuple(clips_meta),
            ref_joint_pos=torch.from_numpy(np.concatenate(q_list, axis=0)).to(dev),
            ref_joint_vel=torch.from_numpy(np.concatenate(dq_list, axis=0)).to(dev),
            ref_root_pos_w=torch.from_numpy(np.concatenate(pos_list, axis=0)).to(
                dev
            ),
            ref_root_quat_wxyz=torch.from_numpy(
                np.concatenate(quat_list, axis=0)
            ).to(dev),
            ref_root_lin_vel_w=torch.from_numpy(np.concatenate(lin_list, axis=0)).to(
                dev
            ),
            ref_root_ang_vel_w=torch.from_numpy(np.concatenate(ang_list, axis=0)).to(
                dev
            ),
            manifest_digest=manifest_sha256(path),
            transition_context=torch.from_numpy(np.concatenate(contexts)).to(dev),
            phase_weight=torch.from_numpy(np.concatenate(weights)).to(dev),
            rsi_valid=torch.from_numpy(np.concatenate(rsi_masks)).to(dev),
        )

    def resolve_context(self, context: Tensor) -> Tensor:
        """Route unsupported step segments to walking for scoring and replay."""
        if context.ndim != 1 or context.dtype != torch.long:
            raise ValueError("AMP context must be int64 [B].")
        if 4 not in self._context_pools:
            return torch.where(context == 4, 0, context)
        return context

    def sample_context_transitions(
        self, context: Tensor, *, generator: torch.Generator | None = None
    ) -> tuple[Tensor, Tensor]:
        """Match each policy context with a phase-weighted expert transition."""
        context = self.resolve_context(context)
        idx = torch.empty_like(context)
        codes, counts = context.unique(return_counts=True)
        for code, count in zip(codes.tolist(), counts.tolist(), strict=True):
            if code not in self._context_pools:
                raise ValueError(f"No expert transitions for AMP context {code}.")
            pool, weights = self._context_pools[code]
            pick = torch.multinomial(weights, count, True, generator=generator)
            idx[context == code] = pool[pick]
        return self.s_t[idx], self.s_next[idx]

    def _sample_indices(
        self,
        batch_size: int,
        category_weights: dict[str, float] | None = None,
        generator: torch.Generator | None = None,
        only_valid_rsi: bool = False,
    ) -> Tensor:
        if batch_size < 1:
            raise ValueError("batch_size must be >= 1.")
        pools = self._rsi_indices if only_valid_rsi else self._indices_by_category
        if only_valid_rsi and not pools:
            raise ValueError("No valid flat-ground RSI states in the motion bank.")
        if only_valid_rsi and not category_weights:
            category_weights = {cat: float(len(pool)) for cat, pool in pools.items()}
        if not category_weights:
            return torch.randint(
                0,
                self.num_transitions,
                (batch_size,),
                device=self.device,
                generator=generator,
            )

        active = [
            (cat, float(weight))
            for cat, weight in category_weights.items()
            if weight > 0.0 and cat in pools
        ]
        if not active:
            raise ValueError(
                "None of the weighted AMP categories exist in this bank."
            )
        if only_valid_rsi and len(active) == 1:
            pool = pools[active[0][0]]
            return pool[
                torch.randint(
                    len(pool), (batch_size,), device=self.device, generator=generator
                )
            ]

        probs = torch.tensor(
            [w for _, w in active], dtype=torch.float32, device=self.device
        )
        probs = probs / probs.sum()
        chosen_cats = torch.multinomial(
            probs, batch_size, replacement=True, generator=generator
        )
        indices = torch.empty(batch_size, dtype=torch.long, device=self.device)
        for cat_idx, (cat_name, _) in enumerate(active):
            mask = chosen_cats == cat_idx
            count = int(mask.sum().item())
            if count == 0:
                continue
            pool = pools[cat_name]
            pick = torch.randint(
                0, len(pool), (count,), device=self.device, generator=generator
            )
            indices[mask] = pool[pick]
        return indices

    def sample_transitions(
        self,
        batch_size: int,
        *,
        category_weights: dict[str, float] | None = None,
        generator: torch.Generator | None = None,
    ) -> tuple[Tensor, Tensor]:
        """Sample expert (s_t, s_{t+1}) transition pairs."""
        idx = self._sample_indices(
            batch_size, category_weights=category_weights, generator=generator
        )
        return self.s_t[idx], self.s_next[idx]

    def sample_reference_states(
        self,
        batch_size: int,
        *,
        category_weights: dict[str, float] | None = None,
        generator: torch.Generator | None = None,
        only_valid_rsi: bool = False,
    ) -> dict[str, Tensor]:
        """Sample full 29-DoF reference states for optional RSI resets."""
        if (
            self.ref_joint_pos is None
            or self.ref_joint_vel is None
            or self.ref_root_pos_w is None
            or self.ref_root_quat_wxyz is None
            or self.ref_root_lin_vel_w is None
            or self.ref_root_ang_vel_w is None
        ):
            raise RuntimeError("Reference state arrays were not loaded.")
        idx = self._sample_indices(
            batch_size,
            category_weights=category_weights,
            generator=generator,
            only_valid_rsi=only_valid_rsi,
        )
        return {
            "joint_pos": self.ref_joint_pos[idx],
            "joint_vel": self.ref_joint_vel[idx],
            "root_pos_w": self.ref_root_pos_w[idx],
            "root_quat_wxyz": self.ref_root_quat_wxyz[idx],
            "root_lin_vel_w": self.ref_root_lin_vel_w[idx],
            "root_ang_vel_w": self.ref_root_ang_vel_w[idx],
        }
