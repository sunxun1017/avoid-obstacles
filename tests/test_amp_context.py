"""Tests for phase-matched motion sampling and conditioned AMP rewards."""

import hashlib
import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
import torch

from embodied_learning.algorithms.amp import (
    AmpConfig,
    AmpDiscriminator,
    AmpReplayBuffer,
)
from embodied_learning.algorithms.amp_ppo import (
    AmpPpoConfig,
    _adjust_ppo_lr,
    _load_training_checkpoint,
    _RolloutCounts,
)
from embodied_learning.data.amp_motion_bank import (
    AmpClipMetadata,
    AmpMotionBank,
    save_amp_clip_npz,
    write_amp_manifest,
)


def _clip(
    root: Path, name: str, category: str, offset: int, **arrays: np.ndarray
) -> AmpClipMetadata:
    n = 7
    obs = np.zeros((n, 83), dtype=np.float32)
    obs[:, 0] = np.arange(n) + offset
    obs[1:3, 62] = 0.65
    zeros = np.zeros((n, 3))
    path = f"{name}.npz"
    save_amp_clip_npz(
        root / path,
        amp_obs=obs,
        joint_pos=obs[:, :29],
        joint_vel=obs[:, 29:58],
        root_pos_w=zeros,
        root_quat_wxyz=np.tile([1, 0, 0, 0], (n, 1)),
        root_lin_vel_w=obs[:, 62:65],
        root_ang_vel_w=zeros,
        **arrays,
    )
    return AmpClipMetadata(name, path, category, "bipedal", n, 50.0, "synthetic")


@pytest.fixture
def v6_clip(tmp_path: Path) -> AmpClipMetadata:
    clip = _clip(
        tmp_path,
        "flat",
        "locomotion",
        0,
        frame_context=np.zeros(7, dtype=np.int64),
        phase_weight=np.ones(7),
        rsi_valid=np.ones(7, dtype=bool),
    )
    return replace(clip, source="g1_scene_v6")


def test_optional_digest_matches_loaded_bytes(
    tmp_path: Path, v6_clip: AmpClipMetadata
) -> None:
    path = tmp_path / "manifest.json"
    clip = tmp_path / v6_clip.path
    write_amp_manifest(path, [v6_clip])
    assert "sha256" not in json.loads(path.read_text())["clips"][0]
    assert AmpMotionBank.from_manifest(path).num_transitions == 6
    digest = hashlib.sha256(clip.read_bytes()).hexdigest()
    hashed = replace(v6_clip, sha256=digest)
    written = write_amp_manifest(path, [hashed])
    bank = AmpMotionBank.from_manifest(path)
    assert bank.clips == (hashed,)
    assert write_amp_manifest(path, list(bank.clips)) == written
    clip.write_bytes(clip.read_bytes() + b"changed")
    with pytest.raises(ValueError, match="sha256"):
        AmpMotionBank.from_manifest(path)


@pytest.mark.parametrize(
    "key", ["frame_context", "phase_weight", "rsi_valid", "fps"]
)
def test_missing_v6_arrays_do_not_fall_back_to_legacy(
    tmp_path: Path, v6_clip: AmpClipMetadata, key: str
) -> None:
    path = tmp_path / "manifest.json"
    write_amp_manifest(path, [v6_clip])
    clip = tmp_path / v6_clip.path
    with np.load(clip) as data:
        arrays = {k: data[k] for k in data.files if k != key}
    np.savez(clip, **arrays)
    with pytest.raises(ValueError, match=key):
        AmpMotionBank.from_manifest(path)


@pytest.mark.parametrize(
    "key",
    [
        "amp_obs",
        "joint_pos",
        "joint_vel",
        "root_pos_w",
        "root_quat_wxyz",
        "root_lin_vel_w",
        "root_ang_vel_w",
        "phase_weight",
    ],
)
def test_reject_nonfinite_v6_last_frame(
    tmp_path: Path, v6_clip: AmpClipMetadata, key: str
) -> None:
    path = tmp_path / "manifest.json"
    write_amp_manifest(path, [v6_clip])
    clip = tmp_path / v6_clip.path
    with np.load(clip) as data:
        arrays = dict(data)
    arrays[key][-1] = np.nan
    np.savez(clip, **arrays)
    with pytest.raises(ValueError, match=key):
        AmpMotionBank.from_manifest(path)


def test_v6_frame_count_and_fps_must_agree(
    tmp_path: Path, v6_clip: AmpClipMetadata
) -> None:
    path = tmp_path / "manifest.json"
    write_amp_manifest(path, [replace(v6_clip, num_frames=8)])
    with pytest.raises(ValueError, match="amp_obs"):
        AmpMotionBank.from_manifest(path)
    write_amp_manifest(path, [replace(v6_clip, fps=30.0)])
    with pytest.raises(ValueError, match="fps"):
        AmpMotionBank.from_manifest(path)
    write_amp_manifest(path, [v6_clip])
    clip = tmp_path / v6_clip.path
    with np.load(clip) as data:
        arrays = dict(data)
    arrays["fps"] = np.array([100.0])
    np.savez(clip, **arrays)
    with pytest.raises(ValueError, match="fps"):
        AmpMotionBank.from_manifest(path)


def test_context_sampling_uses_arrival_phase_and_valid_reset_source(
    tmp_path: Path,
) -> None:
    clip = _clip(
        tmp_path,
        "obstacle",
        "locomotion",
        0,
        frame_context=np.array([0, 0, 1, 2, 3, 1, 2]),
        phase_weight=np.array([1, 1, 9, 0, 1, 1, 1]),
        rsi_valid=np.array([False, True, False, False, False, False, False]),
    )
    path = tmp_path / "manifest.json"
    write_amp_manifest(path, [clip])
    bank = AmpMotionBank.from_manifest(path)
    context = torch.tensor([2, 3, 4, 0, 1]).repeat(2000)
    assert bank.available_contexts == (0, 1, 2, 3)
    assert bank.num_valid_rsi == 1
    assert bank.resolve_context(context)[:5].tolist() == [2, 3, 0, 0, 1]
    start, end = bank.sample_context_transitions(
        context, generator=torch.Generator().manual_seed(42)
    )
    assert (end[:, 0] == start[:, 0] + 1).all()
    assert (end[:, 0].view(-1, 5)[:, :4] == torch.tensor([6, 4, 1, 1])).all()
    roof = end[context == 1, 0]
    assert set(roof.tolist()) == {2, 5}
    assert 0.86 < (roof == 2).float().mean() < 0.94
    states = bank.sample_reference_states(32, only_valid_rsi=True)
    assert (states["joint_pos"][:, 0] == 1).all()


def test_legacy_bank_separates_hurdles_and_steps(tmp_path: Path) -> None:
    clips = [
        _clip(tmp_path, "walk", "locomotion", 0),
        _clip(tmp_path, "duck", "overhead", 10),
        _clip(tmp_path, "hurdle_10", "low_obstacle", 20),
        _clip(tmp_path, "stand", "stand", 30),
        _clip(tmp_path, "step_08", "low_obstacle", 40),
    ]
    path = tmp_path / "manifest.json"
    write_amp_manifest(path, clips)
    bank = AmpMotionBank.from_manifest(path)
    ctx = torch.arange(5).repeat(10)
    assert bank.available_contexts == (0, 1, 2, 3, 4)
    assert bank.num_valid_rsi == 2
    start, end = bank.sample_context_transitions(ctx)
    assert (start[:, 0] // 10 == ctx).all()
    assert (end[:, 0] // 10 == ctx).all()
    states = bank.sample_reference_states(32, only_valid_rsi=True)
    assert set(states["joint_pos"][:, 0].tolist()) <= {1, 2}
    bank = AmpMotionBank.from_manifest(path, allowed_categories=("stand",))
    with pytest.raises(ValueError, match="RSI"):
        bank.sample_reference_states(1, only_valid_rsi=True)
    with pytest.raises(ValueError, match="context"):
        bank.sample_context_transitions(torch.tensor([2]))


@pytest.mark.parametrize(
    ("key", "invalid"),
    [
        ("frame_context", np.full(7, 5)),
        ("rsi_valid", np.ones(6, dtype=bool)),
        ("phase_weight", np.full(7, np.nan)),
        ("phase_weight", np.full(7, -1)),
    ],
)
def test_invalid_frame_metadata(
    tmp_path: Path, key: str, invalid: np.ndarray
) -> None:
    with pytest.raises(ValueError, match=key):
        _clip(tmp_path, "walk", "locomotion", 0, **{key: invalid})


def test_context_stays_paired_on_wrap_and_overwrite() -> None:
    replay = AmpReplayBuffer(5, 1, "cpu")
    for n in (4, 3, 12):
        x = torch.arange(n).float()[:, None]
        replay.insert(x, x + 1, x[:, 0].long() % 5)
        start, end, context = replay.sample_with_context(100)
        assert torch.equal(context, start[:, 0].long() % 5)
        assert torch.equal(start + 1, end)
    assert start.min() >= 7


def test_rare_obstacle_context_gets_equal_sampling_probability() -> None:
    replay = AmpReplayBuffer(100, 1, "cpu")
    x = torch.zeros(100, 1)
    context = torch.zeros(100, dtype=torch.long)
    context[-1] = 1
    replay.insert(x, x, context)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(42)
        _, _, sampled = replay.sample_with_context(5000)
    assert 0.46 < sampled.float().mean() < 0.54


@pytest.mark.parametrize("tau", [-0.01, float("nan"), float("inf")])
def test_amp_softplus_requires_valid_temperature(tau: float) -> None:
    with pytest.raises(ValueError, match="temperature"):
        AmpConfig(style_softplus_tau=tau)


def test_soft_amp_smooths_only_the_reward_floor() -> None:
    base = AmpConfig(contextual=True, disc_hidden_dims=(8,))
    soft = replace(
        base,
        style_softplus_tau=0.05,
        style_reward_weight=0.4,
        task_reward_weight=0.6,
    )
    hard_disc = AmpDiscriminator(base)
    disc = AmpDiscriminator(soft)
    logits = torch.tensor([-1.1, -1.05, -1.0, -0.5, 1.0])
    with torch.no_grad():
        hard_disc.head.weight.zero_()
        hard_disc.head.bias.copy_(logits)
    disc.load_state_dict(hard_disc.state_dict())
    x = torch.zeros(5, base.frame_dim)
    context = torch.arange(5)
    score = 1 - 0.25 * (logits - 1).square()
    torch.testing.assert_close(
        hard_disc.predict_style_reward(x, x, context), score.relu()
    )
    torch.testing.assert_close(disc(x, x, context).flatten(), logits)
    reward = disc.predict_style_reward(x, x, context)
    expected = 0.05 * torch.logaddexp(torch.zeros_like(score), score / 0.05)
    torch.testing.assert_close(reward, expected)
    assert 0 < reward[0] < reward[1] < reward[2]
    task = torch.linspace(-2.0, 2.0, 5)
    torch.testing.assert_close(
        disc.combine_rewards(task, reward), 0.6 * task + 0.4 * expected
    )


def test_conditional_heads_use_same_context_for_score_and_loss() -> None:
    disc = AmpDiscriminator(AmpConfig(disc_hidden_dims=(8,), contextual=True))
    x = torch.randn(5, 83)
    context = torch.arange(5)
    with pytest.raises(ValueError, match="context"):
        disc(x, x)
    with torch.no_grad():
        disc.head.weight.zero_()
        disc.head.bias.copy_(torch.linspace(-1, 1, 5))
    reward = disc.predict_style_reward(x, x, context)
    assert torch.all(reward.diff() > 0)
    _, metrics = disc.compute_loss(
        policy_s_t=x,
        policy_s_next=x,
        expert_s_t=x,
        expert_s_next=x,
        context=torch.full_like(context, 1),
    )
    assert metrics["amp/expert_logit"] == metrics["amp/policy_logit"] == -0.5


@pytest.mark.parametrize("contextual", [False, True])
def test_checkpoint_rejects_context_switch_but_supports_legacy(
    tmp_path: Path, contextual: bool
) -> None:
    path = tmp_path / "model.pt"
    # V5 checkpoints do not store the contextual flag.
    flags = {"contextual": True} if contextual else {}
    config = AmpConfig(contextual=contextual, disc_hidden_dims=(8,))
    disc = AmpDiscriminator(config)
    torch.save(
        {"config": {"amp": flags}, "amp_discriminator": disc.state_dict()}, path
    )
    ckpt = _load_training_checkpoint(path, torch.device("cpu"), config)
    AmpDiscriminator(config).load_state_dict(ckpt["amp_discriminator"])
    with pytest.raises(ValueError, match="context mode mismatch"):
        _load_training_checkpoint(
            path, torch.device("cpu"), AmpConfig(contextual=not contextual)
        )


def test_rollout_events_count_terminal_and_unfiltered_context_frames() -> None:
    counts = _RolloutCounts(torch.device("cpu"))
    counts.update(
        {
            "entered_roof": torch.tensor([True, False, False]),
            "cleared_first_obstacle": torch.tensor([False, True, False]),
            "amp_valid": torch.tensor([True, True, False]),
            "amp_context": torch.tensor([1, 2, 4]),
            "fall": torch.tensor([False, False, True]),
        }
    )
    counts.update(
        {
            "cleared_first_obstacle": torch.tensor([True, False, False]),
            "cleared_obstacle": torch.tensor([True, True, False]),
            "amp_context": torch.tensor([1, 2, 0]),
        }
    )
    metrics = counts.metrics()
    assert metrics["events/entered_roof"] == 1
    assert metrics["events/cleared_first_obstacle"] == 2
    assert metrics["events/cleared_obstacle"] == 2
    assert metrics["events/falls"] == 1
    assert metrics["events/goal_hits"] == 0
    assert metrics["amp/frames_overhead"] == metrics["amp/frames_hurdle"] == 2
    assert metrics["amp/frames_locomotion"] == metrics["amp/frames_step"] == 1
    assert metrics["amp/frames_stand"] == 0
    assert not any(key.startswith("amp/samples_") for key in metrics)


def test_ppo_lr_adapts_from_restored_rate() -> None:
    cfg = AmpPpoConfig(learning_rate=3e-4)
    param = torch.nn.Parameter(torch.ones(1))
    saved = torch.optim.Adam([param], lr=9e-5).state_dict()
    optimizer = torch.optim.Adam([param], lr=cfg.learning_rate)
    optimizer.load_state_dict(saved)
    _adjust_ppo_lr(optimizer, cfg, cfg.desired_kl)
    assert optimizer.param_groups[0]["lr"] == pytest.approx(9e-5)
    _adjust_ppo_lr(optimizer, cfg, 3.0 * cfg.desired_kl)
    assert optimizer.param_groups[0]["lr"] == pytest.approx(6e-5)
    _adjust_ppo_lr(optimizer, cfg, 0.0)
    assert optimizer.param_groups[0]["lr"] == pytest.approx(9e-5)
