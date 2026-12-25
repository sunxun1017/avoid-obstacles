"""Check fixed routing, guided reset isolation, truncation and group metrics."""

import json
from pathlib import Path

import pytest
import torch

from embodied_learning.algorithms.amp_ppo import _RolloutCounts
from embodied_learning.data.amp_groups import TrainingGroups, mixed_records
from embodied_learning.data.field_scenes import SceneManifest, load_scene_manifest
from tools.experiments.train_amp_traversal import build_phase2_manifest


@pytest.fixture
def grouped(tmp_path: Path):
    original = load_scene_manifest(
        build_phase2_manifest(tmp_path / "base.json", "train", v6=True)
    )
    full = load_scene_manifest(
        build_phase2_manifest(
            tmp_path / "groups.json", "train", v6=True, grouped=True
        )
    )
    assert len(full.scenes) == 36
    assert SceneManifest(full.scenes[:25]).identity == original.identity
    return TrainingGroups(full, 25, 4096, torch.device("cpu"))


def test_group_routes(grouped: TrainingGroups) -> None:
    assert grouped.describe()["slots"] == dict(
        hurdle=1280, roof=1280, mixed=1024, recovery=512
    )
    assert grouped.standing.sum() == grouped.dynamic.sum() == 256
    ids = torch.arange(4096)
    scenes = grouped.draw(ids)
    assert set(scenes[:1280].tolist()) == set(range(7, 13)) | set(range(19, 25)) | {
        33,
        34,
    }
    assert set(scenes[1280:2560].tolist()) == set(range(1, 7)) | set(
        range(13, 19)
    ) | {35}
    assert set(scenes[2560:3584].tolist()) == set(range(25, 29))
    assert (scenes[3584:] < 25).all()
    grouped.stage = 1
    assert set(grouped.draw(ids[2560:3584]).tolist()) == set(range(25, 33))
    assert grouped.draw(ids[:0]).numel() == 0
    assert grouped.group[::4].bincount().tolist() == [320, 320, 256, 128]


def test_landing_deadlines_and_partial_resets(grouped: TrainingGroups) -> None:
    steps = torch.zeros_like(grouped.group)
    clear = steps == 0
    for i in range(100):
        assert not grouped.deadline(clear, steps + i).any()
    grouped.draw(torch.tensor([1, 1299]))
    first = grouped.deadline(clear, steps + 101)
    assert first.sum() == 2558
    assert not first[1] and not first[1299]
    assert not grouped.deadline(clear, steps + 149)[3584:].any()
    assert grouped.deadline(clear, steps + 150)[3584:].sum() == 256
    assert grouped.deadline(clear, steps + 300)[3584:].sum() == 512
    assert not grouped.deadline(clear, steps + 1099)[2560:3584].any()


def test_group_metrics_do_not_mix_events(grouped: TrainingGroups) -> None:
    cnt = _RolloutCounts(torch.device("cpu"))
    miss = grouped.group == 1
    zero = miss & ~miss
    info = dict(
        group_id=grouped.group,
        amp_context=grouped.group,
        fall=miss,
        obstacle_collision=zero,
        cleared_obstacle=zero,
        reached_goal=zero,
        balanced_now=zero,
        practice_complete=zero,
        recovery_dynamic=grouped.dynamic,
        reset_phase_8=zero,
        reset_phase_9=zero,
        reset_phase_10=zero,
    )
    cnt.update(info)
    cnt.update(info)
    metrics = cnt.metrics()
    assert metrics["groups/roof/falls"] == 2560 == metrics["events/falls"]
    assert metrics["groups/hurdle/falls"] == 0
    assert metrics["groups/recovery/dynamic_frames"] == 512
    assert metrics["groups/mixed/frames"] == 2048


def test_new_routes_do_not_reuse_dev_geometry() -> None:
    train, dev = mixed_records("train"), mixed_records("dev")

    def geometries(records):
        return {json.dumps(x["boxes"], sort_keys=True) for x in records}

    assert geometries(train).isdisjoint(geometries(dev))
    for s in train + dev:
        assert {box["center"][2] > 0.60 for box in s["boxes"]} == {True, False}
        assert all(
            b["center"][0] + b["half_size"][0] < c["center"][0] - c["half_size"][0]
            for b, c in zip(s["boxes"][:-1], s["boxes"][1:], strict=True)
        )
    assert len(dev) == 2


def test_grouped_manifest_refuses_unpaired_mode(tmp_path: Path) -> None:
    for split, key in (("dev", "all"), ("train", "roof")):
        with pytest.raises(ValueError, match="joint"):
            build_phase2_manifest(
                tmp_path / "bad.json", split, key, v6=True, grouped=True
            )
