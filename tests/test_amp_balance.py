"""Check terminal balance, the standing cohort and first-episode reporting."""

import math
from pathlib import Path

import pytest
import torch

from embodied_learning.data.amp_guidance import GuidedBank
from embodied_learning.data.field_scenes import load_scene_manifest
from embodied_learning.tasks.amp_balance import (
    STAND_REFERENCE,
    Parking,
    balance_terms,
    parking_schedule,
    support_margin,
)
from embodied_learning.tasks.amp_evaluation import TraversalEvents


def test_parking_hysteresis_and_partial_reset():
    park = Parking(3, torch.device("cpu"))

    def read(x, speed=0.05, **kwargs):
        delta = torch.zeros(3, 3)
        delta[:, 0] = torch.tensor(x)
        return park.command(
            delta,
            delta.norm(dim=1),
            torch.full((3,), speed),
            enter=0.22,
            leave=0.30,
            **kwargs,
        )

    read([0.2, 0.1, 0.4], 0.21, update=True)
    assert not park.active.any()
    for _ in range(81):
        read([0.2, 0.1, 0.4], update=True)
    vec, alpha, active = read([-0.001, 0.26, 0.27], update=True)
    assert active.tolist() == [True, True, False]
    torch.testing.assert_close(alpha, torch.tensor([1.0, 1.0, 0.0]))
    assert (vec[:, 0] == 1).all()
    _, _, expert = read([0.4, 0.4, 0.04], update=False, expert=True)
    assert expert.tolist() == [False, False, True]
    park.reset(torch.tensor([0]), torch.ones(3, 2))
    assert park.active.tolist() == [False, True, False]
    assert park.blend.tolist() == [0, 1, 0]
    assert park.previous_com[:, 0].tolist() == [1, 0, 0]
    read([0.23, 0.31, 0.23], update=True)
    assert not park.active.any()


def test_only_loaded_feet_count_and_speed_reduces_forward_margin():
    bounds = torch.tensor([[[-0.05, 0.10, 0.0], [0.15, 0.33, 0.1]]]).repeat(2, 1, 1)
    margin, capture = support_margin(
        bounds,
        torch.tensor([[True, False], [False, False]]),
        torch.tensor([0.06, 0.06]),
        torch.tensor([0.2, 0.0]),
    )
    assert margin[0].item() == pytest.approx(0.04)
    assert capture[0] < 0 and margin[1] < 0 and torch.isfinite(capture).all()


def test_standing_scores_ignore_center_and_reject_pelvis_lean():
    ref = torch.tensor(STAND_REFERENCE)
    half = torch.deg2rad(torch.tensor([7.0, 7.0, 27.0, 7.0, 7.0, 27.0])) / 2
    zero = torch.zeros_like(half)
    t = balance_terms(
        joint=ref.expand(6, -1),
        reference=ref,
        torso_quat=torch.stack([half.cos(), zero, half.sin(), zero], 1),
        height=zero + 0.744,
        com=torch.zeros(6, 2),
        com_velocity=torch.zeros(6, 2),
        omega=torch.zeros(6, 3),
        bounds=torch.tensor([[[-0.08, 0.10, 0.0]]]).expand(6, 2, -1),
        contact=torch.ones(6, 2, dtype=torch.bool),
        distance=torch.tensor([0.04, 0.18, 0.04, 0.26, 0.45, 0.45]),
        gate=torch.tensor([1.0, 1.0, 1.0, 1.0, 0.0, 0.0]),
        open_space=torch.tensor([True] * 5 + [False]),
        goal_radius=0.25,
    )
    score = t["quality"]
    assert score[0] == score[1] > score[2] > score[3]
    assert t["balanced"][:3].tolist() == [True, True, False]
    assert t["cost"][2] > 0 and t["cost"][5] == 0
    assert t["torso_pitch"][2].item() == pytest.approx(math.radians(27))


@pytest.mark.parametrize("task", ["roof", "hurdle_step"])
def test_standing_samples_remain_in_their_training_scene(task):
    torch.manual_seed(12)
    root = Path(__file__).resolve().parents[1] / "data/amp/g1_guided_v6"
    bank = GuidedBank(
        root / f"{task}.npz", load_scene_manifest(root / f"{task}.json"), "cpu"
    )
    ends = (
        torch.cat(
            (torch.where(bank.step == 0)[0][1:], torch.tensor([len(bank.step)]))
        )
        - 1
    )
    mean = bank.frames[ends[:, None] - torch.arange(100), 13:42].mean((0, 1))
    torch.testing.assert_close(
        mean, torch.tensor(STAND_REFERENCE), rtol=0, atol=0.001
    )
    bank.build_stand_pools()
    scenes = torch.arange(len(bank.goals)).repeat(100)
    idx, stage, delta = bank.sample_stand(scenes)
    assert torch.equal(bank.scene[idx], scenes)
    assert set(stage.tolist()) == {0, 1, 2}
    assert (bank.step[idx] >= 3).all()
    gap = bank.goals[scenes, bank.goal[idx], 0] - bank.frames[idx, 0]
    assert (gap[stage == 0] > 0.22).all() and (gap[stage == 1] < 0.20).all()
    rest = stage == 2
    assert (gap[rest] < 0.055).all()
    assert (gap[rest] < delta[rest, 0]).any() and (gap[rest] > delta[rest, 0]).any()
    assert (delta.abs() <= torch.tensor([0.11, 0.03, 0.09, 0.03])).all()
    assert (
        bank.frames[idx[rest], 13:42].mean(0) - torch.tensor(STAND_REFERENCE)
    ).abs().max() < 0.025


def test_first_milestone_cannot_hide_later_instability():
    record = TraversalEvents(torch.zeros(3), flat=True)
    no = torch.zeros(3, dtype=torch.bool)
    yes = ~no
    for t in range(210):
        fall = torch.tensor([False, t == 130, False])
        sample = dict.fromkeys(
            (
                "under_roof",
                "entered_roof",
                "cleared_first_obstacle",
                "cleared_obstacle",
                "obstacle_collision",
            ),
            no,
        )
        sample.update(
            head_top_z=yes.float(),
            pelvis_z=yes.float(),
            waist_pitch=no.float(),
            reached_goal=yes,
            strict_settled_now=yes,
            balanced_now=torch.tensor([True, True, t != 165]),
            fall=fall,
            root_xy=torch.zeros(3, 2),
            torso_pitch=yes.float() * 0.12,
            support_margin=yes.float() * 0.07,
            capture_margin=yes.float() * 0.06,
        )
        record.update(sample, fall)
    report = record.summary()
    assert report["safe_success"] == 2
    assert report["balanced_finish"] == 1
    assert report["terminal"]["balanced_steps"] == [210, 131, 44]
    assert report["terminal"]["successful_mean_abs_torso_deg"] == pytest.approx(
        math.degrees(0.12), abs=1e-5
    )


@pytest.mark.parametrize("origin", [750, 1250])
def test_park_schedule_preserves_reviewed_policy_and_forces_practice(origin):
    park = Parking(4, torch.device("cpu"), parking_schedule(origin, origin))
    park.full[-1] = True
    delta = torch.tensor(
        [[0.12, 0.04, 0.0], [0.1, -0.03, 0.0], [0.08, 0.03, 0.0], [0.08, 0.03, 0.0]]
    )
    d = delta[:, :2].norm(dim=1)
    for _ in range(81):
        direction, alpha, active = park.command(
            delta, d, torch.zeros(4), enter=0.22, leave=0.30, update=True
        )
    assert active.all()
    assert alpha.tolist() == [0, 0, 0, 1]
    assert torch.equal(direction[:3], delta[:3] / d[:3, None])
    assert direction[-1].tolist() == [1.0, 0.0, 0.0]
    park.strength = parking_schedule(origin + 125, origin)
    _, alpha, _ = park.command(
        delta, d, torch.zeros(4), enter=0.22, leave=0.30, update=False
    )
    assert alpha.tolist() == [0.5, 0.5, 0.5, 1.0]
    assert (
        parking_schedule(origin + 250, origin)
        == parking_schedule(origin + 501, origin)
        == 1.0
    )
