"""Train RFWM Stage A arms on sparse-scan sequence chunks."""

# ruff: noqa: E402
from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import time
from dataclasses import asdict
from pathlib import Path

import torch
from torch import Tensor

CODE = Path(__file__).resolve().parents[2]
for extra in (CODE / "src", CODE / "tools/experiments"):
    if str(extra) not in sys.path:
        sys.path.insert(0, str(extra))

from train_cat_curriculum import write_json

from embodied_learning.perception.local_sensor_encoding import apply_sensor_noise
from embodied_learning.policies.field_world_model import (
    DEFAULT_MAX_SENSOR_AGE_STEPS,
    RecurrentFieldWorldModel,
    RFWMConfig,
    build_sequence_targets,
    compute_rfwm_loss,
    weighted_field_loss,
)


def _git_sha() -> str:
    try:
        return (
            subprocess.check_output(
                ["git", "-C", str(CODE), "rev-parse", "--short", "HEAD"],
                stderr=subprocess.DEVNULL,
            )
            .decode()
            .strip()
        )
    except Exception:
        return "unknown"


class SparseScanChunkDataset:
    """Chunked episode loader with sparse ``float16`` scan frame lookup."""

    def __init__(
        self,
        paths: list[Path],
        *,
        chunk_len: int = 64,
        stride: int = 16,
    ) -> None:
        if chunk_len < 2 or stride < 1:
            raise ValueError("chunk_len must be >= 2 and stride >= 1.")
        self.chunk_len = chunk_len
        self.datasets: list[dict[str, Tensor]] = []
        self.chunks: list[tuple[int, int, int, int]] = []

        for ds_idx, path in enumerate(paths):
            data = torch.load(path, map_location="cpu", weights_only=False)
            self.datasets.append(data)
            valid_mask = data["valid_mask"]
            n_ep = valid_mask.shape[0]
            for ep_idx in range(n_ep):
                ep_len = int(valid_mask[ep_idx].sum().item())
                if ep_len < 2:
                    continue
                if ep_len <= chunk_len:
                    self.chunks.append((ds_idx, ep_idx, 0, ep_len))
                    continue
                starts = list(range(0, ep_len - chunk_len + 1, stride))
                last_start = ep_len - chunk_len
                if starts[-1] != last_start:
                    starts.append(last_start)
                for start in starts:
                    self.chunks.append((ds_idx, ep_idx, start, chunk_len))

        if not self.chunks:
            raise ValueError("No valid training chunks found in datasets.")
        first_scans = self.datasets[0]["scan_frames"]
        self.scan_shape = tuple(first_scans.shape[1:])

    def __len__(self) -> int:
        return len(self.chunks)

    def fetch_batch(
        self,
        indices: list[int],
        *,
        device: torch.device,
    ) -> dict[str, Tensor]:
        """Materialize one ``[B, chunk_len, ...]`` batch onto ``device``."""
        batch = len(indices)
        t_len = self.chunk_len
        proprio = torch.zeros(batch, t_len, 88, dtype=torch.float32)
        step_delta = torch.zeros(batch, t_len, 4, dtype=torch.float32)
        step_delta[..., 3] = 1.0
        actions = torch.zeros(batch, t_len, 12, dtype=torch.float32)
        field_77 = torch.zeros(batch, t_len, 77, dtype=torch.float32)
        root_vel = torch.zeros(batch, t_len, 3, dtype=torch.float32)
        feet_contact = torch.zeros(batch, t_len, 2, dtype=torch.float32)
        dones = torch.ones(batch, t_len, dtype=torch.bool)
        valid_mask = torch.zeros(batch, t_len, dtype=torch.bool)
        sensor_valid = torch.zeros(batch, t_len, dtype=torch.bool)
        sensor_age = torch.ones(batch, t_len, dtype=torch.float32)
        scan_image = torch.zeros(batch, t_len, *self.scan_shape, dtype=torch.float32)

        for row, chunk_idx in enumerate(indices):
            ds_idx, ep_idx, start, length = self.chunks[chunk_idx]
            ds = self.datasets[ds_idx]
            end = start + length
            proprio[row, :length] = ds["proprio"][ep_idx, start:end]
            step_delta[row, :length] = ds["step_delta"][ep_idx, start:end]
            actions[row, :length] = ds["actions"][ep_idx, start:end]
            field_77[row, :length] = ds["field_77"][ep_idx, start:end]
            root_vel[row, :length] = ds["root_vel"][ep_idx, start:end]
            feet_contact[row, :length] = ds["feet_contact"][ep_idx, start:end]
            dones[row, :length] = ds["dones"][ep_idx, start:end]
            valid_mask[row, :length] = ds["valid_mask"][ep_idx, start:end]
            svalid = ds["sensor_valid"][ep_idx, start:end]
            sensor_valid[row, :length] = svalid
            sensor_age[row, :length] = ds["sensor_age"][ep_idx, start:end]

            sidx = ds["scan_frame_idx"][ep_idx, start:end]
            has_scan = svalid & (sidx >= 0)
            if has_scan.any():
                valid_t = torch.nonzero(has_scan, as_tuple=True)[0]
                frame_ids = sidx[valid_t].long()
                scan_image[row, valid_t] = ds["scan_frames"][frame_ids].float()

        return {
            "proprio": proprio.to(device),
            "step_delta": step_delta.to(device),
            "actions": actions.to(device),
            "field_77": field_77.to(device),
            "root_vel": root_vel.to(device),
            "feet_contact": feet_contact.to(device),
            "dones": dones.to(device),
            "valid_mask": valid_mask.to(device),
            "sensor_valid": sensor_valid.to(device),
            "sensor_age": sensor_age.to(device),
            "scan_image": scan_image.to(device),
        }


def _augment_batch(
    batch: dict[str, Tensor],
    *,
    sensor_noise_std: float,
    sensor_dropout: float,
    delta_scale_noise: float,
    delta_pos_noise: float,
    delta_yaw_noise: float,
) -> dict[str, Tensor]:
    if sensor_noise_std > 0.0 or sensor_dropout > 0.0:
        svalid = batch["sensor_valid"]
        if svalid.any():
            imgs = batch["scan_image"]
            imgs[svalid] = apply_sensor_noise(
                imgs[svalid],
                range_noise_std=sensor_noise_std,
                dropout_prob=sensor_dropout,
            )

    delta = batch["step_delta"].clone()
    if delta_scale_noise > 0.0:
        scale = (
            1.0
            + torch.randn(
                *delta.shape[:2], 1, dtype=delta.dtype, device=delta.device
            )
            * delta_scale_noise
        ).clamp(0.5, 1.5)
        delta[..., :2] = delta[..., :2] * scale
    if delta_pos_noise > 0.0:
        delta[..., :2] = (
            delta[..., :2] + torch.randn_like(delta[..., :2]) * delta_pos_noise
        )
    if delta_yaw_noise > 0.0:
        dyaw = torch.atan2(delta[..., 2], delta[..., 3])
        dyaw = dyaw + torch.randn_like(dyaw) * delta_yaw_noise
        delta[..., 2] = torch.sin(dyaw)
        delta[..., 3] = torch.cos(dyaw)
    batch["step_delta"] = delta
    return batch


def _run_batch(
    model: RecurrentFieldWorldModel,
    batch: dict[str, Tensor],
    *,
    cfg: RFWMConfig,
    deterministic: bool,
) -> tuple[Tensor, dict[str, Tensor], Tensor]:
    seq_out = model.forward_sequence(
        batch["proprio"],
        batch["step_delta"],
        batch["actions"],
        batch["scan_image"],
        batch["sensor_valid"],
        batch["sensor_age"],
        deterministic=deterministic,
    )
    targets = build_sequence_targets(
        field_seq=batch["field_77"],
        root_vel_seq=batch["root_vel"],
        feet_contact_seq=batch["feet_contact"],
        proprio_seq=batch["proprio"][..., : cfg.proprio_pred_dim],
        dones=batch["dones"],
        horizon_long=cfg.horizon_long,
        proprio_pred_dim=cfg.proprio_pred_dim,
    )
    targets.valid_mask = batch["valid_mask"]
    loss, metrics = compute_rfwm_loss(seq_out, targets, config=cfg)

    with torch.no_grad():
        valid = batch["valid_mask"]
        blind_mask = valid & ~batch["sensor_valid"]
        if blind_mask.any():
            _, blind_m = weighted_field_loss(
                seq_out.field_pred,
                batch["field_77"],
                mask=blind_mask,
                config=cfg,
            )
            metrics["blind_near_sdf_mae"] = blind_m["near_sdf_mae"]
        else:
            metrics["blind_near_sdf_mae"] = loss.new_zeros(())

        vel_err = (seq_out.root_vel_pred - batch["root_vel"]).abs().mean(-1)
        denom = valid.sum().clamp_min(1)
        metrics["root_vel_mae"] = (vel_err * valid).sum() / denom
        pred_c = torch.sigmoid(seq_out.feet_contact_logits) > 0.5
        true_c = batch["feet_contact"] > 0.5
        c_acc = (pred_c == true_c).float().mean(-1)
        metrics["contact_acc"] = (c_acc * valid).sum() / denom

    return loss, metrics, valid.sum()


@torch.no_grad()
def evaluate_dataset(
    model: RecurrentFieldWorldModel,
    dataset: SparseScanChunkDataset,
    *,
    cfg: RFWMConfig,
    batch_size: int,
    device: torch.device,
) -> dict[str, float]:
    """Evaluate Gate 0 open-loop metrics across an entire dev dataset."""
    model.eval()
    totals: dict[str, float] = {}
    weight_sum = 0.0
    for start in range(0, len(dataset), batch_size):
        indices = list(range(start, min(start + batch_size, len(dataset))))
        batch = dataset.fetch_batch(indices, device=device)
        _, metrics, w = _run_batch(model, batch, cfg=cfg, deterministic=True)
        wf = float(w.item())
        weight_sum += wf
        for key, val in metrics.items():
            totals[key] = totals.get(key, 0.0) + float(val.item()) * wf
    return {
        f"dev_{k}": round(v / max(weight_sum, 1.0), 6) for k, v in totals.items()
    }


def atomic_torch_save(
    payload: object,
    path: Path,
    *,
    min_free_gb: float = 2.0,
) -> None:
    """Write a PyTorch payload atomically after verifying free disk space."""
    path.parent.mkdir(parents=True, exist_ok=True)
    free_bytes = shutil.disk_usage(path.parent).free
    min_bytes = int(min_free_gb * (1024**3))
    if free_bytes < min_bytes:
        raise OSError(
            f"Insufficient disk space in {path.parent}: "
            f"{free_bytes / (1024**3):.2f} GiB free < "
            f"{min_free_gb:.2f} GiB required."
        )
    tmp = path.with_suffix(path.suffix + ".tmp")
    try:
        torch.save(payload, tmp)
        os.replace(tmp, path)
    except Exception:
        if tmp.exists():
            tmp.unlink()
        raise


def train_stage_a(
    *,
    train_datasets: list[Path],
    dev_dataset: Path,
    output_dir: Path,
    ablation_mode: str = "full_rfwm",
    sensor_mode: str = "lidar",
    epochs: int = 40,
    batch_size: int = 64,
    chunk_len: int = 160,
    stride: int = 32,
    horizon_long: int = 10,
    max_sensor_age_steps: int = DEFAULT_MAX_SENSOR_AGE_STEPS,
    min_free_gb: float = 2.0,
    lr: float = 3e-4,
    weight_decay: float = 1e-4,
    grad_clip: float = 2.0,
    sensor_noise_std: float = 0.015,
    sensor_dropout: float = 0.05,
    delta_scale_noise: float = 0.10,
    delta_pos_noise: float = 0.004,
    delta_yaw_noise: float = 0.01,
    device: str = "cuda:0",
    seed: int = 42,
    resume: Path | None = None,
) -> dict:
    """Train one RFWM Stage A arm and persist best/latest checkpoints."""
    t0 = time.perf_counter()
    torch.manual_seed(seed)
    dev = torch.device(device)

    train_ds = SparseScanChunkDataset(
        train_datasets, chunk_len=chunk_len, stride=stride
    )
    dev_ds = SparseScanChunkDataset(
        [dev_dataset], chunk_len=chunk_len, stride=chunk_len
    )

    cfg = RFWMConfig(
        sensor_mode=sensor_mode,
        ablation_mode=ablation_mode,
        horizon_long=horizon_long,
        max_sensor_age_steps=max_sensor_age_steps,
    )
    model = RecurrentFieldWorldModel(cfg).to(dev)
    if resume is not None:
        saved = torch.load(resume, map_location="cpu", weights_only=False)
        model.load_state_dict(saved["model_state"])

    optimizer = torch.optim.AdamW(
        model.parameters(), lr=lr, weight_decay=weight_decay
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=max(epochs, 1)
    )

    output_dir.mkdir(parents=True, exist_ok=True)
    best_field_loss = float("inf")
    history: list[dict] = []
    git_sha = _git_sha()

    for epoch in range(1, epochs + 1):
        model.train()
        perm = torch.randperm(len(train_ds)).tolist()
        ep_totals: dict[str, float] = {}
        ep_weight = 0.0
        for start in range(0, len(perm), batch_size):
            idx_slice = perm[start : start + batch_size]
            batch = train_ds.fetch_batch(idx_slice, device=dev)
            batch = _augment_batch(
                batch,
                sensor_noise_std=sensor_noise_std,
                sensor_dropout=sensor_dropout,
                delta_scale_noise=delta_scale_noise,
                delta_pos_noise=delta_pos_noise,
                delta_yaw_noise=delta_yaw_noise,
            )
            optimizer.zero_grad(set_to_none=True)
            loss, metrics, w = _run_batch(model, batch, cfg=cfg, deterministic=False)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            optimizer.step()

            wf = float(w.item())
            ep_weight += wf
            for k, v in metrics.items():
                ep_totals[k] = ep_totals.get(k, 0.0) + float(v.item()) * wf

        scheduler.step()
        train_metrics = {
            f"train_{k}": round(v / max(ep_weight, 1.0), 6)
            for k, v in ep_totals.items()
        }
        dev_metrics = evaluate_dataset(
            model, dev_ds, cfg=cfg, batch_size=batch_size, device=dev
        )
        row = {"epoch": epoch, **train_metrics, **dev_metrics}
        history.append(row)

        ckpt_payload = {
            "model_state": model.state_dict(),
            "config": asdict(cfg),
            "epoch": epoch,
            "dev_metrics": dev_metrics,
            "git_sha": git_sha,
        }
        atomic_torch_save(
            ckpt_payload, output_dir / "latest.pt", min_free_gb=min_free_gb
        )
        if dev_metrics["dev_field_loss"] < best_field_loss:
            best_field_loss = dev_metrics["dev_field_loss"]
            atomic_torch_save(
                ckpt_payload, output_dir / "best.pt", min_free_gb=min_free_gb
            )

        if epoch == 1 or epoch % 5 == 0 or epoch == epochs:
            print(json.dumps(row), flush=True)

    summary = {
        "git_sha": git_sha,
        "ablation_mode": ablation_mode,
        "sensor_mode": sensor_mode,
        "epochs": epochs,
        "train_chunks": len(train_ds),
        "dev_chunks": len(dev_ds),
        "best_dev_field_loss": best_field_loss,
        "last_epoch": history[-1],
        "best_checkpoint": str(output_dir / "best.pt"),
        "wall_s": round(time.perf_counter() - t0, 2),
        "history": history,
    }
    write_json(output_dir / "train_summary.json", summary)
    return summary


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train-datasets", type=Path, nargs="+", required=True)
    parser.add_argument("--dev-dataset", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--ablation-mode",
        choices=("full_rfwm", "gru_no_wm", "single_frame_mlp"),
        default="full_rfwm",
    )
    parser.add_argument("--sensor-mode", choices=("lidar", "depth"), default="lidar")
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--chunk-len", type=int, default=160)
    parser.add_argument("--stride", type=int, default=32)
    parser.add_argument("--horizon-long", type=int, default=10)
    parser.add_argument(
        "--max-sensor-age-steps",
        type=int,
        default=DEFAULT_MAX_SENSOR_AGE_STEPS,
    )
    parser.add_argument("--min-free-gb", type=float, default=2.0)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--grad-clip", type=float, default=2.0)
    parser.add_argument("--sensor-noise-std", type=float, default=0.015)
    parser.add_argument("--sensor-dropout", type=float, default=0.05)
    parser.add_argument("--delta-scale-noise", type=float, default=0.10)
    parser.add_argument("--delta-pos-noise", type=float, default=0.004)
    parser.add_argument("--delta-yaw-noise", type=float, default=0.01)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--resume", type=Path, default=None)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    summary = train_stage_a(
        train_datasets=args.train_datasets,
        dev_dataset=args.dev_dataset,
        output_dir=args.output,
        ablation_mode=args.ablation_mode,
        sensor_mode=args.sensor_mode,
        epochs=args.epochs,
        batch_size=args.batch_size,
        chunk_len=args.chunk_len,
        stride=args.stride,
        horizon_long=args.horizon_long,
        max_sensor_age_steps=args.max_sensor_age_steps,
        min_free_gb=args.min_free_gb,
        lr=args.lr,
        weight_decay=args.weight_decay,
        grad_clip=args.grad_clip,
        sensor_noise_std=args.sensor_noise_std,
        sensor_dropout=args.sensor_dropout,
        delta_scale_noise=args.delta_scale_noise,
        delta_pos_noise=args.delta_pos_noise,
        delta_yaw_noise=args.delta_yaw_noise,
        device=args.device,
        seed=args.seed,
        resume=args.resume,
    )
    print(
        json.dumps(
            {
                "best_dev_field_loss": summary["best_dev_field_loss"],
                "last_epoch": summary["last_epoch"],
                "wall_s": summary["wall_s"],
            },
            indent=2,
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
