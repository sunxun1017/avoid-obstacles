"""Verify compact G1 reflection, paired supervision and PPO accounting."""

from dataclasses import replace
from pathlib import Path

import pytest
import torch

from embodied_learning.algorithms.amp import AmpConfig, AmpDiscriminator
from embodied_learning.algorithms.amp_cloning import ActionCloning
from embodied_learning.algorithms.amp_ppo import (
    AmpActorCritic,
    AmpPpoConfig,
    _RolloutCounts,
    train_amp_ppo,
)
from embodied_learning.data.amp_features import extract_amp_observation
from embodied_learning.data.amp_motion_bank import AmpMotionBank
from embodied_learning.data.amp_symmetry import (
    mirror_amp_obs,
    mirror_joints,
    mirror_obs,
    symmetrize_joint_scale,
)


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


def test_amp_frame_reflection_matches_physical_mirror() -> None:
    torch.manual_seed(7)
    x = torch.randn(4, 83, dtype=torch.float64)
    assert torch.equal(mirror_amp_obs(mirror_amp_obs(x)), x)
    g = x.float().requires_grad_()
    mirror_amp_obs(g).square().mean().backward()
    torch.testing.assert_close(g.grad, 2 * g / g.numel())
    with pytest.raises(ValueError):
        mirror_amp_obs(torch.zeros(2, 82))

    q = torch.randn(3, 29)
    dq = torch.randn(3, 29)
    pos = torch.randn(3, 3)
    quat = torch.randn(3, 4)
    quat = quat / quat.norm(dim=-1, keepdim=True)
    lin = torch.randn(3, 3)
    ang = torch.randn(3, 3)
    keys = torch.randn(3, 5, 3)

    orig = extract_amp_observation(
        joint_pos=q,
        joint_vel=dq,
        root_pos_w=pos,
        root_quat_wxyz=quat,
        root_lin_vel_w=lin,
        root_ang_vel_w=ang,
        key_body_pos_w=keys,
    )
    polar = torch.tensor([1.0, -1.0, 1.0])
    axial = torch.tensor([-1.0, 1.0, -1.0])
    quat_sign = torch.tensor([1.0, -1.0, 1.0, -1.0])
    mir_keys = keys[:, [1, 0, 3, 2, 4]] * polar
    reflected = extract_amp_observation(
        joint_pos=mirror_joints(q),
        joint_vel=mirror_joints(dq),
        root_pos_w=pos * polar,
        root_quat_wxyz=quat * quat_sign,
        root_lin_vel_w=lin * polar,
        root_ang_vel_w=ang * axial,
        key_body_pos_w=mir_keys,
    )
    torch.testing.assert_close(reflected, mirror_amp_obs(orig), atol=1e-5, rtol=1e-5)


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


class _ContextualCompactEnv(_CompactEnv):
    def step(self, actions):
        obs, rew, dones, info = super().step(actions)
        info["amp_context"] = torch.tensor([0, 0, 2, 1], dtype=torch.long)
        info["amp_hurdle_blend"] = torch.tensor([0.0, 0.25, 0.75, 0.0])
        return obs, rew, dones, info


def test_mirror_augment_ppo_amp_and_blended_style_resume(tmp_path: Path) -> None:
    torch.manual_seed(53)
    disc_cfg = AmpConfig(
        contextual=True,
        disc_hidden_dims=(16,),
        disc_batch_size=8,
        replay_buffer_size=32,
        style_softplus_tau=0.05,
    )
    disc = AmpDiscriminator(disc_cfg)
    s_t = torch.randn(4, 83)
    s_n = s_t + 0.02
    ctx = torch.tensor([0, 0, 2, 1], dtype=torch.long)
    blend = torch.tensor([0.0, 0.25, 0.75, 0.0])
    r_loco = disc.predict_style_reward(s_t, s_n, torch.zeros_like(ctx))
    r_hurdle = disc.predict_style_reward(s_t, s_n, torch.full_like(ctx, 2))
    r_roof = disc.predict_style_reward(s_t, s_n, torch.ones_like(ctx))
    r_blend = disc.predict_style_reward(s_t, s_n, ctx, hurdle_blend=blend)
    expected = torch.stack(
        (
            r_loco[0],
            0.75 * r_loco[1] + 0.25 * r_hurdle[1],
            0.25 * r_loco[2] + 0.75 * r_hurdle[2],
            r_roof[3],
        )
    )
    torch.testing.assert_close(r_blend, expected, atol=1e-6, rtol=1e-6)

    n = 30
    bank = AmpMotionBank(
        s_t=torch.randn(n, 83),
        s_next=torch.randn(n, 83),
        category_ids=torch.zeros(n, dtype=torch.long),
        categories=("locomotion",),
        clips=(),
        manifest_digest="synthetic-ctx",
        transition_context=torch.arange(n) % 3,
    )
    cfg = AmpPpoConfig(
        iterations=1,
        rollout_steps=4,
        epochs=1,
        mini_batches=2,
        hidden_dims=(16,),
        mirror_weight=0.20,
        mirror_augment=True,
        bc_steps=10,
        amp=disc_cfg,
    )
    clone = ActionCloning(
        torch.randn(80, 175), torch.zeros(80, 29), torch.arange(80) % 5
    )
    records: list[dict[str, float]] = []
    ckpt_path = train_amp_ppo(
        _ContextualCompactEnv(),
        bank,
        cfg,
        tmp_path,
        cloning=clone,
        on_metrics=records.append,
    )
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    d_mean = ckpt["amp_discriminator"]["normalizer.mean"]
    d_var = ckpt["amp_discriminator"]["normalizer.var"]
    torch.testing.assert_close(d_mean, mirror_amp_obs(d_mean), atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(
        d_var, mirror_amp_obs(d_var).abs(), atol=1e-5, rtol=1e-5
    )
    log_std = ckpt["actor_critic"]["log_std"]
    torch.testing.assert_close(log_std, symmetrize_joint_scale(log_std))
    with pytest.raises(ValueError, match="entropy_coef"):
        train_amp_ppo(
            _ContextualCompactEnv(),
            bank,
            replace(cfg, entropy_coef=0.001),
            tmp_path,
            cloning=clone,
            resume=ckpt_path,
        )
    with pytest.raises(ValueError, match="mirror augmentation"):
        train_amp_ppo(
            _ContextualCompactEnv(),
            bank,
            replace(cfg, mirror_augment=False),
            tmp_path,
            cloning=clone,
            resume=ckpt_path,
        )
    train_amp_ppo(
        _ContextualCompactEnv(),
        bank,
        cfg,
        tmp_path,
        cloning=clone,
        resume=ckpt_path,
        on_metrics=records.append,
    )
    assert [r["env_steps"] for r in records] == [16, 32]
    assert records[-1]["ppo/mirror_loss"] == pytest.approx(
        0.20 * records[-1]["ppo/mirror_mse"]
    )
    # Pure symmetry augmentation works even with zero auxiliary MSE weight.
    pure_records: list[dict[str, float]] = []
    train_amp_ppo(
        _ContextualCompactEnv(),
        bank,
        replace(cfg, mirror_weight=0.0),
        tmp_path / "pure_aug",
        cloning=clone,
        on_metrics=pure_records.append,
    )
    assert pure_records[0]["ppo/mirror_mse"] > 0
    assert pure_records[0]["ppo/mirror_loss"] == 0.0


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


def test_amp_disc_target_loss_gates_adversarial_term_only() -> None:
    torch.manual_seed(17)
    cfg = AmpConfig(
        frame_dim=83,
        disc_hidden_dims=(32,),
        disc_target_loss=0.12,
        grad_penalty_weight=10.0,
        logit_reg_weight=0.05,
    )
    disc = AmpDiscriminator(cfg)
    # Force expert_logits ~ +1 and policy_logits ~ -1 so amp_loss << 0.078.
    with torch.no_grad():
        for p in disc.parameters():
            p.zero_()
        disc.trunk[0].weight[0, 0] = 1.0
        disc.head.weight[0, 0] = 1.0
    exp = torch.ones((8, 83))
    pol = -3.0 * torch.ones((8, 83))
    loss, metrics = disc.compute_loss(
        policy_s_t=pol, policy_s_next=pol, expert_s_t=exp, expert_s_next=exp
    )
    assert metrics["amp/disc_loss"] < 0.05
    assert metrics["amp/adv_gate"] == 0.0
    assert loss.item() > 0.0  # grad_pen and logit_reg stay active.

    # When discriminator is uncertain (amp_loss >= target), adv_gate is 1.0.
    same = torch.zeros((8, 83))
    _, high_metrics = disc.compute_loss(
        policy_s_t=same, policy_s_next=same, expert_s_t=same, expert_s_next=same
    )
    assert high_metrics["amp/disc_loss"] >= 0.12
    assert high_metrics["amp/adv_gate"] == 1.0
    with pytest.raises(ValueError, match="disc_target_loss"):
        AmpConfig(disc_target_loss=-0.1)


def test_symmetrize_joint_scale_averages_left_right_without_sign_flip() -> None:
    v = torch.arange(1.0, 30.0)
    sym = symmetrize_joint_scale(v)
    torch.testing.assert_close(sym[:6], sym[6:12])
    torch.testing.assert_close(sym[15:22], sym[22:29])
    torch.testing.assert_close(sym[12:15], v[12:15])
    assert (sym > 0).all()


def test_mirror_augment_stays_bounded_under_large_ood_asymmetry(
    tmp_path: Path,
) -> None:
    """Large initial OOD mirror mismatch + small std must not explode ratio_m."""
    torch.manual_seed(99)

    class _OodAsymEnv(_ContextualCompactEnv):
        def __init__(self) -> None:
            super().__init__()
            self._fixed_obs = torch.randn(self.num_envs, 175) * 3.0
            self._fixed_obs[:, 0] = 4.0

        def reset(self) -> torch.Tensor:
            return self._fixed_obs.clone()

        def step(self, actions: torch.Tensor):
            _, rew, dones, infos = super().step(actions)
            rew = torch.where(
                torch.arange(self.num_envs) % 2 == 0,
                torch.full_like(rew, -4.0),
                rew,
            )
            return self._fixed_obs.clone(), rew, dones, infos

    bank = AmpMotionBank(
        s_t=torch.randn(24, 83),
        s_next=torch.randn(24, 83),
        category_ids=torch.zeros(24, dtype=torch.long),
        categories=("locomotion",),
        clips=(),
        manifest_digest="ood-asym",
        transition_context=torch.arange(24) % 3,
    )
    cfg = AmpPpoConfig(
        iterations=10,
        rollout_steps=8,
        epochs=5,
        mini_batches=2,
        learning_rate=1e-4,
        init_noise_std=0.12,
        hidden_dims=(32,),
        mirror_weight=0.20,
        mirror_augment=True,
        entropy_coef=0.001,
        amp=AmpConfig(
            contextual=True,
            disc_hidden_dims=(16,),
            disc_batch_size=8,
            replay_buffer_size=64,
            disc_target_loss=0.12,
        ),
    )
    recs: list[dict[str, float]] = []
    train_amp_ppo(_OodAsymEnv(), bank, cfg, tmp_path, on_metrics=recs.append)
    assert len(recs) == 10
    assert all(abs(r["ppo/pi_loss"]) < 1.0 for r in recs)
    assert all(r["ppo/kl"] < 0.5 for r in recs)
    assert recs[-1]["ppo/mirror_mse"] < recs[0]["ppo/mirror_mse"]
