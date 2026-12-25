"""Check v6 joint scene remapping, training data integrity and episode history."""

import json
from pathlib import Path

import numpy as np
import pytest
import torch

from embodied_learning.data.amp_guidance import GuidedBank
from embodied_learning.data.field_scenes import load_scene_manifest

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "data/amp/g1_guided_v6"


@pytest.fixture
def merge(monkeypatch):
    pytest.importorskip("mjlab")
    monkeypatch.syspath_prepend(str(ROOT))
    from tools.data.merge_guided_amp import merge_guided_banks

    return merge_guided_banks


def test_merged_bank_matches_each_source_scene(merge, tmp_path):
    report = merge(SOURCE, tmp_path)
    layout = load_scene_manifest(tmp_path / "all.json")
    bank = GuidedBank(tmp_path / "all.npz", layout, "cpu")
    assert report["count"] == 91352
    assert report["accepted"] == len(layout.scenes) * 4 == 100
    assert len({r["name"] for r in report["audit"]}) == 100
    assert bank.digest == report["sha256"]
    starts = torch.where(bank.step == 0)[0]
    assert len(starts) == 100
    assert (bank.history(starts, 1) == 0).all()
    assert torch.equal(bank.history(starts + 1, 1), bank.frames[starts, 71:])
    for task in ("hurdle_step", "roof"):
        old = load_scene_manifest(SOURCE / f"{task}.json")
        source = GuidedBank(SOURCE / f"{task}.npz", old, "cpu")
        assert source.digest == report["sources"][task]["sha256"]
        for sid, scene in enumerate(old.scenes):
            mask = bank.scene.numpy() == layout.scenes.index(scene)
            original = source.scene.numpy() == sid
            for key in ("frames", "step", "phase", "goal"):
                assert np.array_equal(
                    getattr(bank, key).numpy()[mask],
                    getattr(source, key).numpy()[original],
                )
    with pytest.raises(FileExistsError):
        merge(SOURCE, tmp_path)


def test_rejects_nontraining_controls(merge, tmp_path):
    for name in ("hurdle_step.json", "hurdle_step.npz"):
        (tmp_path / name).symlink_to(SOURCE / name)
    report = json.loads((SOURCE / "hurdle_step_audit.json").read_text())
    report["split"] = "dev"
    (tmp_path / "hurdle_step_audit.json").write_text(json.dumps(report))
    with pytest.raises(ValueError, match="audited bank"):
        merge(tmp_path, tmp_path / "output")
    assert not (tmp_path / "output/all.npz").exists()
