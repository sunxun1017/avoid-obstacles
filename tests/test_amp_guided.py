"""Verify guided v6 reset boundaries, supervised warm start and stage credit."""

from pathlib import Path

import pytest
import torch

from embodied_learning.algorithms.amp_cloning import ActionCloning
from embodied_learning.algorithms.amp_ppo import AmpActorCritic
from embodied_learning.data.amp_guidance import GuidedBank
from embodied_learning.data.amp_phase import motion_window
from embodied_learning.data.field_scenes import load_scene_manifest
from embodied_learning.tasks.amp_guided_reward import GuidedProgress

ROOT = Path(__file__).resolve().parents[1] / "data/amp/g1_guided_v6"


@pytest.mark.parametrize("task", ["hurdle_step", "roof"])
def test_matching_resets_and_causal_history(task):
    manifest = load_scene_manifest(ROOT / f"{task}.json")
    bank = GuidedBank(ROOT / f"{task}.npz", manifest, "cpu")
    ids = torch.arange(len(manifest.scenes)).repeat(100)
    idx = bank.sample(ids)
    assert torch.equal(bank.scene[idx], ids)
    assert (bank.step[idx] >= 2).all()
    assert (bank.phase[idx[ids == 0]] == 4).all()
    assert set(bank.phase[idx[ids != 0]].tolist()) == {1, 2, 3}
    starts = torch.where(bank.step == 0)[0]
    assert len(starts) == 52
    assert (bank.history(starts, 1) == 0).all()
    assert (bank.history(starts + 1, 2) == 0).all()
    torch.testing.assert_close(bank.history(starts + 1, 1), bank.frames[starts, 71:])
    with pytest.raises(ValueError, match="audited"):
        GuidedBank(
            ROOT / f"{task}.npz",
            load_scene_manifest(
                ROOT / ("roof.json" if task == "hurdle_step" else "hurdle_step.json")
            ),
            "cpu",
        )


def test_cloning_reduces_error_without_updating_noise_or_repeating_on_resume():
    torch.manual_seed(33)
    ac = AmpActorCritic(262, 29, (32,))
    clone = ActionCloning(
        torch.randn(100, 262), torch.zeros(100, 29), torch.arange(100) % 5
    )
    noise = ac.log_std.detach().clone()
    result = clone.prepare(ac, 15)
    assert result["after"] < result["before"]
    assert torch.equal(noise, ac.log_std)
    before = clone.inputs.clone()
    assert clone.prepare(ac, 0) == {}
    assert torch.equal(before, clone.inputs)


def _step(p, bounds, *, roof=False, safe=True, contact=(False, True)):
    boxes = torch.tensor(
        [[[0.0, 0.0, 1.30 if roof else 0.03, 0.05, 1.0, 0.10 if roof else 0.03]]]
    )
    aux = dict(
        root_xy=torch.tensor([[0.20 if roof else -0.25, 0.0]]),
        foot_bounds=torch.tensor([bounds]),
        pelvis_z=torch.tensor([0.78]),
        goal_dist=torch.ones(1),
        target_speed=torch.ones(1),
    )
    ev = dict(safe_progress=torch.tensor([safe]), cleared_count=torch.zeros(1))
    terms = {
        key: torch.ones(1)
        for key in ("field_vel_track", "heading_align", "sdf_barrier")
    }
    return p.guided(
        boxes,
        aux,
        ev,
        torch.tensor([[roof]]),
        torch.zeros(1),
        torch.zeros(1, 3),
        torch.zeros(1, 3),
        torch.tensor([contact]),
        terms,
        torch.zeros(1),
        torch.zeros(1),
        torch.tensor([False]),
    )


def test_hurdle_lift_before_overlap_and_single_landing():
    p = GuidedProgress(1, 1, torch.device("cpu"))
    feet = [[-0.32, -0.12, 0.09], [-0.50, -0.30, 0.0]]
    assert _step(p, feet, safe=False)[0].item() == 0
    first, gate, signal = _step(p, feet)
    assert (
        first.item() > 1
        and gate.item() == 1
        and signal["swing_clearance"].item() == 0
    )
    assert _step(p, feet)[0].item() < first.item()
    feet[0] = [-0.10, 0.10, 0.10]
    assert _step(p, feet)[2]["swing_clearance"].item() == 1
    assert _step(p, feet)[2]["swing_clearance"].item() == 0
    feet[0] = [0.09, 0.29, 0.0]
    assert _step(p, feet, contact=(True, True))[2]["foot_landing"].item() == 1
    assert _step(p, feet, contact=(True, True))[2]["foot_landing"].item() == 0
    p.reset(torch.tensor([0]), torch.ones(1))
    assert p.lift.sum() == p.landed.sum() == 0


def test_recovery_needs_consecutive_planted_support_and_no_collision():
    p = GuidedProgress(1, 1, torch.device("cpu"))
    feet = [[-0.02, 0.20, 0.03], [0.08, 0.30, 0.0]]

    def step(**kw):
        return _step(p, feet, roof=True, **kw)[2]["roof_recovery"].item()

    for _ in range(18):
        assert step(contact=(True, False)) == 0
    for _ in range(14):
        assert step() == 0
    assert step(safe=False) == 0
    for _ in range(14):
        assert step() == 0
    assert step() == 1
    assert step() == 0


def test_boundary_roof_context_uses_physical_clearance():
    z = torch.zeros(2)
    roof, _ = motion_window(z, z, z, z, z, torch.tensor([1.42, 1.41]) - 0.10)
    assert roof.tolist() == [False, True]
