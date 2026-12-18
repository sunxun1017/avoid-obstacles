import json
import sys
from pathlib import Path

import torch

CODE = Path(__file__).resolve().parents[1]
if str(CODE / "tools/experiments") not in sys.path:
    sys.path.insert(0, str(CODE / "tools/experiments"))

from collect_rfwm_dataset import advance_scan_schedule  # noqa: E402
from train_rfwm_stage_a import (  # noqa: E402
    SparseScanChunkDataset,
    atomic_torch_save,
    train_stage_a,
)

from embodied_learning.perception.fast_local_eikonal import (  # noqa: E402
    FastLocalEikonalConfig,
    FastLocalEikonalField,
)
from embodied_learning.perception.occupancy import OccupancyMapper  # noqa: E402
from embodied_learning.perception.rays import RayMeasurements  # noqa: E402


def _write_synthetic_dataset(
    path: Path, *, num_episodes: int = 3, ep_len: int = 18
) -> None:
    max_t = ep_len + 4
    proprio = torch.randn(num_episodes, max_t, 88)
    step_delta = torch.randn(num_episodes, max_t, 4)
    actions = torch.randn(num_episodes, max_t, 12)
    field_77 = torch.randn(num_episodes, max_t, 77) * 0.2
    root_vel = torch.randn(num_episodes, max_t, 3)
    feet_contact = torch.randint(0, 2, (num_episodes, max_t, 2)).float()
    dones = torch.zeros(num_episodes, max_t, dtype=torch.bool)
    dones[:, ep_len - 1 :] = True
    valid_mask = torch.zeros(num_episodes, max_t, dtype=torch.bool)
    valid_mask[:, :ep_len] = True
    sensor_valid = torch.zeros(num_episodes, max_t, dtype=torch.bool)
    sensor_valid[:, ::5] = True
    sensor_valid &= valid_mask
    sensor_age = torch.zeros(num_episodes, max_t)

    scan_frames = torch.randn(
        int(sensor_valid.sum().item()), 2, 32, 128, dtype=torch.float16
    )
    scan_idx = torch.full((num_episodes, max_t), -1, dtype=torch.int32)
    coords = torch.nonzero(sensor_valid, as_tuple=False)
    for k, (b, t) in enumerate(coords.tolist()):
        scan_idx[b, t] = k

    torch.save(
        {
            "proprio": proprio,
            "step_delta": step_delta,
            "actions": actions,
            "field_77": field_77,
            "root_vel": root_vel,
            "feet_contact": feet_contact,
            "dones": dones,
            "valid_mask": valid_mask,
            "sensor_valid": sensor_valid,
            "sensor_age": sensor_age,
            "scan_frame_idx": scan_idx,
            "scan_frames": scan_frames,
        },
        path,
    )


def test_fast_local_eikonal_feet_only_reblending() -> None:
    mapper = OccupancyMapper(
        num_envs=1,
        shape=(25, 25, 25),
        voxel_size=0.04,
        origin=(-0.4, -0.4, 0.0),
    )
    field_feet = FastLocalEikonalField(
        mapper,
        config=FastLocalEikonalConfig(
            local_xy_cells=15,
            field_backend="source",
            preprocess=True,
            foot_radius_m=0.30,
        ),
    )
    origins = torch.tensor([[[0.0, 0.0, 0.40]]])
    ends = torch.tensor([[[0.24, 0.0, 0.40]]])
    mask = torch.ones(1, 1, dtype=torch.bool)
    rays = RayMeasurements(origins, ends, mask, mask)
    goals = torch.tensor([[0.40, 0.0, 0.50]])
    rpos = torch.tensor([[0.0, 0.0, 0.40]])
    field_feet.update(rays, goals, rpos, timestamp=0.0)

    assert field_feet._fields[0] is not None
    assert field_feet._foot_fields[0] is not None
    assert not torch.allclose(
        field_feet._fields[0].guidance, field_feet._foot_fields[0].guidance
    )

    pts = torch.zeros(1, 11, 3)
    pts[:, :, 0] = 0.10
    pts[:, :, 2] = 0.35
    out = field_feet.sample(pts, timestamp=0.02)
    assert out.sample.guidance.shape == (1, 11, 3)
    assert torch.isfinite(out.sample.guidance).all()


def test_stage_a_dataset_and_training_roundtrip(tmp_path: Path) -> None:
    train_pt = tmp_path / "train.pt"
    dev_pt = tmp_path / "dev.pt"
    _write_synthetic_dataset(train_pt, num_episodes=3, ep_len=16)
    _write_synthetic_dataset(dev_pt, num_episodes=2, ep_len=16)

    ds = SparseScanChunkDataset([train_pt], chunk_len=12, stride=4)
    assert len(ds) >= 3
    batch = ds.fetch_batch([0, 1], device=torch.device("cpu"))
    assert batch["scan_image"].shape == (2, 12, 2, 32, 128)

    for mode in ("full_rfwm", "gru_no_wm", "single_frame_mlp"):
        out_dir = tmp_path / mode
        summary = train_stage_a(
            train_datasets=[train_pt],
            dev_dataset=dev_pt,
            output_dir=out_dir,
            ablation_mode=mode,
            epochs=2,
            batch_size=2,
            chunk_len=12,
            stride=4,
            device="cpu",
            seed=7,
        )
        assert (out_dir / "best.pt").is_file()
        assert (out_dir / "latest.pt").is_file()
        assert (out_dir / "train_summary.json").is_file()
        loaded = json.loads((out_dir / "train_summary.json").read_text())
        assert loaded["ablation_mode"] == mode
        assert "dev_blind_near_sdf_mae" in summary["last_epoch"]


def test_atomic_torch_save_and_low_disk_guard(tmp_path: Path) -> None:
    target = tmp_path / "ckpt.pt"
    atomic_torch_save({"epoch": 1}, target, min_free_gb=0.0)
    assert target.is_file()
    assert not target.with_suffix(".pt.tmp").exists()

    try:
        atomic_torch_save({"epoch": 2}, target, min_free_gb=1e9)
    except OSError:
        pass
    else:
        raise AssertionError("Expected OSError when min_free_gb exceeds free disk.")

    assert not target.with_suffix(".pt.tmp").exists()
    preserved = torch.load(target, map_location="cpu", weights_only=False)
    assert preserved == {"epoch": 1}


def test_advance_scan_schedule_drop_and_blackout() -> None:
    has_prev = torch.tensor([False])
    ticks = torch.tensor([0])
    bo = torch.tensor([0])
    steps = torch.tensor([20])

    drop_valid = []
    for _t in range(10):
        sv, age, steps, ticks, bo = advance_scan_schedule(
            has_prev=has_prev,
            ticks_to_next_scan=ticks,
            blackout_remaining=bo,
            steps_since_scan=steps,
            scan_period_min=5,
            scan_period_max=5,
            scan_drop_prob=1.0,
            blackout_prob=0.0,
            blackout_min_steps=10,
            blackout_max_steps=10,
            max_sensor_age_steps=20,
        )
        drop_valid.append(bool(sv[0].item()))
        has_prev = torch.tensor([True])

    assert drop_valid[0] is True
    assert not any(drop_valid[1:10])
    assert int(steps[0].item()) == 9
    assert int(ticks[0].item()) == 0
    assert torch.isclose(age[0], torch.tensor(9.0 / 20.0))

    has_prev = torch.tensor([False])
    ticks = torch.tensor([0])
    bo = torch.tensor([0])
    steps = torch.tensor([20])
    bo_valid = []
    for _t in range(16):
        sv, _age, steps, ticks, bo = advance_scan_schedule(
            has_prev=has_prev,
            ticks_to_next_scan=ticks,
            blackout_remaining=bo,
            steps_since_scan=steps,
            scan_period_min=5,
            scan_period_max=5,
            scan_drop_prob=0.0,
            blackout_prob=1.0 if _t < 10 else 0.0,
            blackout_min_steps=10,
            blackout_max_steps=10,
            max_sensor_age_steps=20,
        )
        bo_valid.append(bool(sv[0].item()))
        has_prev = torch.tensor([True])

    assert bo_valid[0] is True
    assert not any(bo_valid[1:15])
    assert bo_valid[15] is True
