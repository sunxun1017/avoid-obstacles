"""Verify compact G1 reflection, paired supervision and PPO accounting."""

from dataclasses import replace
from pathlib import Path

import pytest
import torch

from embodied_learning.algorithms.amp import AmpConfig
from embodied_learning.algorithms.amp_cloning import ActionCloning
from embodied_learning.algorithms.amp_ppo import (
    AmpActorCritic,
    AmpPpoConfig,
    _RolloutCounts,
    train_amp_ppo,
)
from embodied_learning.data.amp_motion_bank import AmpMotionBank
from embodied_learning.data.amp_symmetry import mirror_joints, mirror_obs


def test_joint_and_site_reflection_are_involutions_with_gradients() -> None:
    x = torch.arange(1, 176, dtype=torch.float64)
    y = mirror_obs(x)
    assert torch.equal(mirror_obs(y), x)
    assert y[:6].tolist() == [-1, 2, -3, 4, -5, 6]
    joints = torch.arange(1, 30).repeat(2, 6, 1)
    expected = [
        7,
        -8,
        -9,
        10,
        11,
        -12,
        1,
        -2,
        -3,
        4,
        5,
        -6,
        -13,
        -14,
        15,
        23,
        -24,
        -25,
        26,
        -27,
        28,
        -29,
        16,
        -17,
        -18,
        19,
        -20,
        21,
        -22,
    ]
    assert mirror_joints(joints)[1, 2].tolist() == expected
    assert torch.equal(mirror_joints(mirror_joints(joints)), joints)
    for start in (6, 35, 64):
        sl = slice(start, start + 29)
        assert torch.equal(y[sl], mirror_joints(x[sl]))
    for start in (93, 126):
        src = x[start : start + 33].reshape(11, 3)
        dst = y[start : start + 33].reshape(11, 3)
        assert torch.equal(
            dst, src[[0, 1, 2, 4, 3, 6, 5, 8, 7, 10, 9]] * torch.tensor([1, -1, 1])
        )
    assert y[159:170].tolist() == [
        160,
        161,
        162,
        164,
        163,
        166,
        165,
        168,
        167,
        170,
        169,
    ]
    assert y[170:].tolist() == [171, -172, 173, 174, 175]
    with torch.inference_mode():
        mirror_joints(joints.float())
    a = joints.float().requires_grad_()
    mirror_joints(a).square().mean().backward()
    torch.testing.assert_close(a.grad, 2 * a / a.numel())
    with pytest.raises(ValueError):
        mirror_obs(torch.zeros(2, 262))


def test_stage_weights_and_paired_bc_resume() -> None:
    torch.manual_seed(28)
    ac = AmpActorCritic(175, 29, (32,))
    obs = torch.randn(100, 175)
    target = torch.randn(100, 29) * 0.15
    phase = torch.arange(100) % 5
    stage = torch.tensor([0] * 40 + [1] * 50 + [2] * 10)
    kind = torch.tensor([0] * 40 + [1] * 10 + [2] * 40 + [0] * 10)
    clone = ActionCloning(obs, target, phase, stage=stage, skill_kind=kind)
    assert clone.prob[:40].sum().item() == pytest.approx(0.4)
    assert clone.prob[40:50].sum().item() == pytest.approx(0.2)
    assert clone.prob[50:90].sum().item() == pytest.approx(0.2)
    assert clone.prob[90:].sum().item() == pytest.approx(0.2)
    bad = kind.clone()
    bad[50] = 0
    with pytest.raises(ValueError, match="bar or roof"):
        ActionCloning(obs, target, phase, stage=stage, skill_kind=bad)
    with pytest.raises(ValueError, match="all configured"):
        ActionCloning(obs, target, phase, stage=stage.clamp_max(1))
    report = clone.prepare(ac, 15, mirror=True)
    assert report["after"] < report["before"]
    assert "phase_3_mirror_mse" in report and "phase_3_mse" in report
    norm = ac.obs_normalizer
    torch.testing.assert_close(norm.mean, mirror_obs(norm.mean))
    torch.testing.assert_close(norm.var, mirror_obs(norm.var).abs())
    indices = torch.tensor([2, 5, 23, 65])
    base = obs[indices]
    inputs = norm.normalize(torch.cat((base, mirror_obs(base))))
    labels = torch.cat((target[indices], mirror_joints(target[indices])))
    loss = (ac.actor(inputs) - labels).square().mean()
    torch.testing.assert_close(clone.loss(ac.actor, indices), loss)
    count = norm.count.clone()
    assert clone.prepare(ac, 0, mirror=True) == {}
    assert torch.equal(count, norm.count)
    torch.testing.assert_close(clone.loss(ac.actor, indices), loss)


def test_phase_counters_use_distinct_pre_and_post_reset_sources() -> None:
    counts = _RolloutCounts(torch.device("cpu"))
    flags = torch.tensor([True, False, True, False])
    info = dict(
        phase_source=torch.tensor([0, 0, 1, 2]),
        reset_source=torch.tensor([3, 0, 2, 2]),
        phase_mirrored=flags,
        reset_mirrored=~flags,
        phase_policy_walk=flags,
        reset_policy_walk=flags,
        hurdle_posture_cost=torch.tensor([0.3, 0.1, 0.0, 0.1]),
        preparation_gate=flags,
    )
    counts.update(info, torch.tensor([True, False, True, False]))
    counts.update({"foot_slip_cost": torch.tensor([0.08, 0.02])})
    stats = counts.metrics()
    assert stats["phase/entry_frames"] == 2
    assert stats["phase/entry_resets"] == 0
    assert stats["phase/skill_resets"] == stats["phase/recovery_resets"] == 1
    assert stats["phase/mirrored_frames"] == 2
    assert stats["phase/mirrored_resets"] == 0
    assert stats["phase/policy_walk_resets"] == 2
    assert stats["reward/hurdle_posture_cost_mean"] == pytest.approx(0.125)
    assert stats["reward/foot_slip_cost_mean"] == pytest.approx(0.05)
    assert stats["reward/preparation_gate_mean"] == 0.5
    assert "reward/foot_drag_cost_mean" not in stats


class _CompactEnv:
    device = torch.device("cpu")
    num_envs = 4
    obs_dim = 175
    action_dim = 29

    def reset(self):
        return torch.randn(self.num_envs, self.obs_dim)

    def step(self, actions):
        assert actions.shape == (4, 29)
        s = torch.randn(4, 83)
        info = {"amp_s_t": s, "amp_s_next": s + 0.01}
        return self.reset(), torch.randn(4), torch.zeros(4, dtype=torch.bool), info


def test_mirror_ppo_synthetic_resume(tmp_path: Path) -> None:
    torch.manual_seed(41)
    with pytest.raises(ValueError, match="Mirror weight"):
        AmpPpoConfig(mirror_weight=float("nan"))
    bank = AmpMotionBank(
        s_t=torch.randn(20, 83),
        s_next=torch.randn(20, 83),
        category_ids=torch.zeros(20, dtype=torch.long),
        categories=("locomotion",),
        clips=(),
        manifest_digest="synthetic",
    )
    cfg = AmpPpoConfig(
        iterations=1,
        rollout_steps=3,
        epochs=1,
        mini_batches=2,
        hidden_dims=(16,),
        mirror_weight=0.05,
        bc_steps=12,
        amp=AmpConfig(
            disc_hidden_dims=(16,), disc_batch_size=4, replay_buffer_size=24
        ),
    )
    clone = ActionCloning(
        torch.randn(80, 175), torch.zeros(80, 29), torch.arange(80) % 5
    )
    records = []

    def exercise(config, src=None):
        return train_amp_ppo(
            _CompactEnv(),
            bank,
            config,
            tmp_path,
            cloning=clone,
            resume=src,
            on_metrics=records.append,
        )

    checkpoint = exercise(cfg)
    with pytest.raises(ValueError, match="mirror weight"):
        exercise(replace(cfg, mirror_weight=0), checkpoint)
    exercise(cfg, checkpoint)
    assert [r["env_steps"] for r in records] == [12, 24]
    for report in records:
        assert report["ppo/mirror_mse"] > 0
        assert report["ppo/mirror_loss"] == pytest.approx(
            0.05 * report["ppo/mirror_mse"]
        )


def test_new_recovery_does_not_change_outgoing_group_metrics() -> None:
    counts = _RolloutCounts(torch.device("cpu"))
    mask = torch.tensor([True, False, False])
    off = torch.zeros_like(mask)
    info = dict(
        phase_source=torch.tensor([0, 1, 3]),
        reset_source=torch.tensor([3, 1, 3]),
        phase_mirrored=off,
        reset_mirrored=mask,
        phase_policy_walk=off,
        reset_policy_walk=off,
        group_id=torch.tensor([2, 0, 3]),
        amp_context=torch.tensor([2, 0, 3]),
        fall=mask,
        obstacle_collision=off,
        cleared_obstacle=off,
        reached_goal=off,
        balanced_now=off,
        practice_complete=off,
        recovery_dynamic=off,
        reset_phase_8=off,
        reset_phase_9=mask,
        reset_phase_10=off,
    )
    counts.update(info, mask)
    counts.update(
        {**info, "fall": off, "reset_source": torch.tensor([0, 1, 3])}, off
    )
    metrics = counts.metrics()
    assert metrics["groups/mixed/falls"] == 1
    assert metrics["groups/mixed/bar_restarts"] == 0
    assert metrics["groups/recovery/bar_restarts"] == 1
    assert metrics["phase/recovery_resets"] == 1
    assert metrics["phase/entry_resets"] == 0
