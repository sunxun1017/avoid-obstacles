"""Tests for bidirectional CAT <-> Unitree expert handoff logic."""

from math import isclose

import torch

from embodied_learning.policies.cat_expert_handoff import (
    _MODE_CODES,
    BidirectionalHandoffMixer,
    ExpertMode,
    HandoffConfig,
)


def test_bidirectional_weight_evolution_and_reset():
    cfg = HandoffConfig(blend_steps=4, target_delta_rad=0.06, ramp_steps=5)
    mixer = BidirectionalHandoffMixer(2, "cpu", cfg)
    mixer.reset(initial_mode=ExpertMode.UNITREE_WALK)
    assert mixer.unitree_weight.tolist() == [1.0, 1.0]

    cat_code = _MODE_CODES[ExpertMode.CAT_TRAVERSAL]
    walk_code = _MODE_CODES[ExpertMode.UNITREE_WALK]
    stand_code = _MODE_CODES[ExpertMode.UNITREE_STAND]

    mixer.set_modes(torch.tensor([cat_code, walk_code]))
    weights = []
    transitions = []
    for _ in range(5):
        w = mixer.step_blend().clone()
        weights.append(round(float(w[0]), 4))
        transitions.append(bool(mixer.transitioning[0]))
        assert isclose(float(w[1]), 1.0)
        assert not bool(mixer.transitioning[1])
    assert weights == [0.75, 0.5, 0.25, 0.0, 0.0]
    assert transitions == [True, True, True, True, False]

    mixer.set_modes(torch.tensor([walk_code, stand_code]))
    back_weights = []
    for _ in range(5):
        w = mixer.step_blend().clone()
        back_weights.append(round(float(w[0]), 4))
        assert isclose(float(w[1]), 1.0)
    assert back_weights == [0.25, 0.5, 0.75, 1.0, 1.0]

    mixer.reset(torch.tensor([0]), initial_mode=ExpertMode.CAT_TRAVERSAL)
    assert mixer.unitree_weight.tolist() == [0.0, 1.0]


def test_mix_targets_direct_vs_smooth_and_gains():
    previous = torch.zeros(2, 4)
    cat_targets = torch.full((2, 4), 0.40)
    unitree_targets = torch.full((2, 4), -0.40)

    smooth = BidirectionalHandoffMixer(
        2, "cpu", HandoffConfig(blend_steps=4, target_delta_rad=0.06)
    )
    smooth.set_modes(
        torch.tensor(
            [
                _MODE_CODES[ExpertMode.CAT_TRAVERSAL],
                _MODE_CODES[ExpertMode.UNITREE_WALK],
            ]
        )
    )
    smooth.step_blend()  # slot 0 -> 0.75 (transitioning=True), slot 1 -> 1.0 (False)
    mixed = smooth.mix_targets(previous, cat_targets, unitree_targets)
    # slot 0 raw lerp: 0.4*(0.25) + (-0.4)*(0.75) = -0.20, clamped to -0.06
    torch.testing.assert_close(mixed[0], torch.full((4,), -0.06))
    torch.testing.assert_close(mixed[1], unitree_targets[1])

    kp_cat = torch.full((4,), 100.0)
    kd_cat = torch.full((4,), 2.0)
    kp_uni = torch.full((4,), 200.0)
    kd_uni = torch.full((4,), 6.0)
    kp, kd = smooth.mix_gains(kp_cat, kd_cat, kp_uni, kd_uni)
    torch.testing.assert_close(kp[0], torch.full((4,), 175.0))
    torch.testing.assert_close(kd[0], torch.full((4,), 5.0))
    torch.testing.assert_close(kp[1], kp_uni)

    direct = BidirectionalHandoffMixer(
        1, "cpu", HandoffConfig(blend_steps=1, target_delta_rad=0.06)
    )
    direct.set_modes(torch.tensor([_MODE_CODES[ExpertMode.CAT_TRAVERSAL]]))
    direct.step_blend()
    direct_out = direct.mix_targets(
        previous[:1], cat_targets[:1], unitree_targets[:1]
    )
    torch.testing.assert_close(direct_out, cat_targets[:1])


def test_ramp_brake_and_stand_override():
    mixer = BidirectionalHandoffMixer(2, "cpu", HandoffConfig(ramp_steps=4))
    commands = torch.tensor([[0.52, -0.12, 0.20], [0.40, 0.0, 0.0]])
    mixer.start_ramp_brake(torch.tensor([True, False]), commands)
    mixer.set_modes(
        torch.tensor(
            [
                _MODE_CODES[ExpertMode.UNITREE_WALK],
                _MODE_CODES[ExpertMode.UNITREE_WALK],
            ]
        )
    )
    assert mixer.ramping.tolist() == [True, False]
    steps = []
    for _ in range(5):
        out = mixer.apply_ramp(commands)
        steps.append(round(float(out[0, 0]), 4))
        torch.testing.assert_close(out[1], commands[1])
    assert steps == [0.52, 0.39, 0.26, 0.13, 0.0]

    mixer.set_modes(
        torch.tensor(
            [
                _MODE_CODES[ExpertMode.UNITREE_WALK],
                _MODE_CODES[ExpertMode.UNITREE_STAND],
            ]
        )
    )
    out = mixer.apply_ramp(commands)
    torch.testing.assert_close(out[1], torch.zeros(3))
    mixer.set_modes(
        torch.tensor(
            [
                _MODE_CODES[ExpertMode.CAT_TRAVERSAL],
                _MODE_CODES[ExpertMode.UNITREE_STAND],
            ]
        )
    )
    assert mixer.ramping.tolist() == [False, False]


def test_history_sync_roundtrip():
    previous = torch.zeros(2, 29)
    executed = torch.full((2, 29), 0.25)
    eff = BidirectionalHandoffMixer.sync_cat_effective_action(previous, executed)
    assert eff.shape == (2, 12)
    torch.testing.assert_close(eff, torch.full((2, 12), 0.5))

    offset = torch.full((29,), 0.10)
    scale = torch.full((29,), 0.25)
    synced = BidirectionalHandoffMixer.sync_unitree_last_action(
        executed, offset, scale
    )
    torch.testing.assert_close(synced, torch.full((2, 29), 0.6))
