"""Regression and controlled counterexamples for optional G1 transfer shaping."""

import math

import pytest
import torch

from embodied_learning.data.amp_phase import hurdle_window_weight
from embodied_learning.tasks.amp_guided_reward import GuidedProgress
from embodied_learning.tasks.amp_transfer import TransferHistory, hurdle_posture_cost
from embodied_learning.tasks.cat_amp_reward import traversal_reward

CPU = torch.device("cpu")


def _step(
    p: GuidedProgress,
    *,
    shaped=True,
    narrow=False,
    x=-0.10,
    h=0.0,
    vx=0.0,
    vy=0.0,
    pitch=0,
    ctx=2,
    roof=False,
    safe=True,
    contact=(True, True),
    sdf_f=1.0,
    sdf_h=1.0,
    speed=0.0,
    distance=2.0,
):
    boxes = torch.tensor([[[0.05, 0, 0.03, 0.05, 1.0, 0.03]]])
    sdf = torch.ones(1, 11)
    sdf[0, 3] = sdf_f
    sdf[0, 0] = sdf_h
    aux = dict(
        root_xy=torch.tensor([[x - 0.25, 0.0]]),
        foot_bounds=torch.tensor([[[x - 0.2, x, h], [-0.75, -0.55, 0.0]]]),
        pelvis_z=torch.tensor([0.78]),
        goal_dist=torch.tensor([distance]),
        target_speed=torch.tensor([0.45]),
        sdf=sdf,
    )
    events = dict(
        safe_progress=torch.tensor([safe]),
        cleared_count=torch.zeros(1),
        amp_context=torch.tensor([ctx]),
        under_roof=torch.tensor([roof]),
    )
    terms = dict(
        field_vel_track=torch.ones(1),
        heading_align=torch.ones(1),
        sdf_barrier=torch.nn.functional.softplus(
            (0.05 - sdf.amin(1)) / 0.02
        ).clamp_max(5),
    )
    opt = {}
    if shaped:
        half = math.radians(pitch / 2)
        opt = dict(
            torso_quat=torch.tensor([[math.cos(half), 0, math.sin(half), 0]]),
            root_ang_vel_b=torch.zeros(1, 3),
            foot_speed=torch.tensor([[speed, 0.0]]),
        )
    motion = p.motion(
        aux["goal_dist"], events["safe_progress"], braking=0.45, target_step=0.009
    )
    reward, gate, signals = p.guided(
        boxes,
        aux,
        events,
        torch.zeros(1, 1, dtype=torch.bool),
        torch.zeros(1),
        torch.zeros(1, 3),
        torch.tensor([[vx, vy, 0.0]]),
        torch.tensor([contact]),
        terms,
        *motion,
        narrow_hurdle=narrow,
        **opt,
    )
    return reward.item(), gate.item(), signals, terms


def _progress():
    p = GuidedProgress(1, 1, CPU)
    p.reset(torch.arange(1), torch.tensor([2.0]))
    return p


def test_legacy_and_smooth_drive():
    old, _, events, terms = _step(_progress(), shaped=False, distance=1.99)
    assert old == pytest.approx(0.10)
    assert terms["field_vel_track"].item() == pytest.approx(0.3)
    assert "hurdle_posture_cost" not in events
    proposed, _, _, terms = _step(_progress(), distance=1.99)
    assert proposed == pytest.approx(0.35)
    assert terms["field_vel_track"].item() == pytest.approx(0.85)
    assert terms["heading_align"].item() == pytest.approx(0.90)
    outer, _, _, terms = _step(_progress(), x=-0.5, distance=1.99)
    assert outer == pytest.approx(proposed)
    assert terms["field_vel_track"].item() == 1
    mid = _step(_progress(), x=-0.31)[3]
    assert mid["field_vel_track"].item() == pytest.approx(0.925)
    assert _step(_progress(), distance=2 - 0.0045)[0] == pytest.approx(
        0.175, abs=1e-5
    )


def test_no_lift_backpay_or_repeated_credit():
    p = _progress()
    args = dict(contact=(False, True))
    assert _step(p, x=-0.21, h=0.07, **args)[0] == 0
    assert _step(p, h=0.08, **args)[0] == 0
    assert _step(p, h=0.11, **args)[0] == pytest.approx(0.50)
    assert _step(p, h=0.05, **args)[0] == 0
    assert _step(p, h=0.11, **args)[0] == 0
    assert _step(p, x=-0.21, h=0.11, **args)[0] == 0
    assert _step(p, h=0.12, **args)[0] == 0
    assert _step(p, h=0.12, **args)[0] == 0
    # No recurring bonus from a raised but stationary foot.
    assert _step(p, h=0.12, distance=1.99, **args)[0] == pytest.approx(0.45)
    assert _step(p, h=0.12, distance=1.99, **args)[0] == 0


def test_lift_from_seed_inside_window():
    p = _progress()
    p.seed(
        torch.tensor([0]),
        torch.tensor([[[0.05, 0, 0.03, 0.05, 1, 0.03]]]),
        torch.tensor([[[-0.30, -0.10, 0.06], [-0.75, -0.55, 0.0]]]),
        torch.zeros(1),
        torch.zeros((1, 1), dtype=torch.bool),
        torch.zeros((1, 1), dtype=torch.bool),
    )
    assert _step(p, h=0.09, contact=(False, True))[0] == pytest.approx(0.50)


def test_prep_only_covers_moving_double_stance_with_finite_budget():
    p = _progress()
    assert _step(p)[1] == 0
    for _ in range(20):
        reward, gate, events, _ = _step(p, vy=0.10)
        assert gate == 1 and reward == 0 and events["preparation_gate"].item()
    assert _step(p, vy=0.1)[1] == 0
    p.reset(torch.tensor([0]), torch.tensor([2.0]))
    assert _step(p, vy=0.1, safe=False)[1] == 0
    assert _step(p, vy=0.1)[1] == 1
    for _ in range(35):
        reward, gate, _, _ = _step(p)
    assert reward == pytest.approx(-0.12) and gate == 0
    assert _step(p, vy=0.1)[1] == 0


def test_hurdle_posture_does_not_disable_landing_or_change_roof():
    for pitch in (32, -32):
        _, _, events, _ = _step(_progress(), x=0.36, pitch=pitch)
        assert events["foot_landing"].item() == 1
        assert 0.10 < events["hurdle_posture_cost"].item() <= 0.25
        for roof, ctx in ((True, 2), (False, 1), (False, 0), (False, 3)):
            _, _, e, _ = _step(_progress(), pitch=pitch, roof=roof, ctx=ctx)
            assert e["hurdle_posture_cost"].item() == 0
    assert _step(_progress(), pitch=14)[0] == 0
    quat = torch.tensor([[1.0, 0, 0, 0], [0.96, 0.28, 0, 0], [1.0, 0, 0, 0]])
    omega = torch.tensor([[0.0, 0, 4.0], [0.0, 0.0, 0.0], [7.0, 0, 0]])
    angle = hurdle_posture_cost(quat, omega)
    assert (
        angle[0] == 0
        and 0 < angle[1] <= 0.25
        and angle[2] <= 0.25
        and angle[2] > 0.2
    )


def test_only_safe_positive_foot_clearance_is_relaxed():
    def cost(**kw):
        return _step(_progress(), **kw)[3]["sdf_barrier"].item()

    raw = cost(sdf_f=0.03, ctx=0)
    assert cost(sdf_f=0.03) < 0.4 * raw
    assert cost(sdf_f=0.03, sdf_h=0.03) == pytest.approx(raw)
    assert cost(sdf_f=0.03, roof=True) == pytest.approx(raw)
    assert cost(sdf_f=0.03, safe=False) == pytest.approx(raw)
    assert cost(sdf_f=0.03, contact=(False, False)) == pytest.approx(raw)
    for h in (-0.01, 0, 0.005):
        assert cost(sdf_f=h) == pytest.approx(cost(sdf_f=h, ctx=0))


def test_foot_costs_preserve_rollover_and_low_roofs():
    p = _progress()
    assert _step(p, speed=0.8)[2]["foot_slip_cost"].item() == 0
    assert _step(p, speed=0.8)[2]["foot_slip_cost"].item() == pytest.approx(0.05)
    assert _step(p, speed=0.8, ctx=1)[2]["foot_slip_cost"].item() == 0
    assert _step(p, speed=0.15)[2]["foot_slip_cost"].item() == 0
    args = dict(speed=0.8, h=0.01, contact=(False, True))
    assert _step(p, ctx=0, **args)[2]["foot_drag_cost"].item() == 0
    assert _step(p, ctx=0, **args)[2]["foot_drag_cost"].item() == 0
    assert _step(p, ctx=0, **args)[2]["foot_drag_cost"].item() > 0
    for ctx in (1, 2, 3):
        assert _step(p, ctx=ctx, **args)[2]["foot_drag_cost"].item() == 0


def test_independent_bar_budgets_and_slot_resets():
    h = TransferHistory(2, 2, CPU)
    active = torch.tensor([[True, False], [True, False]])
    for _ in range(20):
        h.prepare(
            active, torch.ones(2, dtype=torch.bool), torch.zeros(2, 3), torch.ones(2)
        )
    h.reset(torch.tensor([1]))
    assert h.prep.tolist() == [[20, 0], [0, 0]]
    active[0] = torch.tensor([False, True])
    assert h.prepare(
        active, torch.ones(2, dtype=torch.bool), torch.zeros(2, 3), torch.ones(2)
    ).all()


def test_hurdle_window_weight_softens_and_narrows_low_bar_context():
    # Bar occupies x in [0.0, 0.16], z in [0.0, 0.10].
    left = torch.zeros(7)
    right = torch.full((7,), 0.16)
    bottom = torch.tensor([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.20])
    front = torch.tensor([-0.55, -0.30, -0.22, -0.14, 0.10, 0.30, 0.0])
    rear = torch.tensor([-0.75, -0.50, -0.42, -0.34, 0.28, 0.40, -0.20])
    w = hurdle_window_weight(rear, front, left, right, bottom)
    torch.testing.assert_close(
        w,
        torch.tensor([0.0, 0.0, 0.5, 1.0, 1.0, 0.0, 0.0]),
        atol=1e-6,
        rtol=1e-6,
    )
    # Midpoint of exit ramp (rear = right + 0.18 = 0.34) yields 0.5.
    w_exit = hurdle_window_weight(
        torch.tensor([0.34]),
        torch.tensor([0.54]),
        torch.tensor([0.0]),
        torch.tensor([0.16]),
        torch.tensor([0.0]),
    )
    assert w_exit.item() == pytest.approx(0.5)

    # Smooth open_space weighting fades posture cost across the ramp only.
    events = dict(
        amp_context=torch.tensor([0, 0, 2, 1, 3]),
        amp_hurdle_blend=torch.tensor([0.0, 0.25, 0.75, 0.0, 0.0]),
        cleared_count=torch.zeros(5),
        entered_roof=torch.zeros(5),
        under_roof=torch.tensor([False, False, False, True, False]),
        safe_progress=torch.ones(5),
    )
    r = traversal_reward(
        events,
        head_sdf=torch.ones(5),
        pelvis_z=torch.full((5,), 0.60),
        waist_pitch=torch.zeros(5),
        progress=torch.zeros(5),
        target_progress=torch.ones(5),
    )
    torch.testing.assert_close(
        r, torch.tensor([-0.20, -0.15, -0.05, 0.0, -0.20]), atol=1e-6, rtol=1e-6
    )


def test_narrow_hurdle_keeps_flat_drive_blocks_backpay_and_caps_swing_per_foot():
    # Preserves Group A flat drive (0.55 * ratio.clamp_max(1.5)) outside -0.24 m.
    p = _progress()
    rew, _, _, terms = _step(
        p, shaped=False, narrow=True, x=-0.30, distance=2 - 0.009
    )
    assert rew == pytest.approx(0.55, abs=1e-5)
    assert terms["field_vel_track"].item() == pytest.approx(1.0)

    # Lifting early outside -0.20 m receives zero backpay upon entering -0.20 m.
    p = _progress()
    args = dict(shaped=False, narrow=True, contact=(False, True))
    assert _step(p, x=-0.25, h=0.08, **args)[0] == 0.0
    # Entering at -0.10 with h=0.08 pays only the 0.30 swing bonus (no lift backpay).
    r_enter, gate_enter, _, _ = _step(p, x=-0.10, h=0.08, **args)
    assert r_enter == pytest.approx(0.30) and gate_enter == 1.0
    # Subsequent in-window climb 0.08 -> 0.11 pays 2.0 * (0.03 / 0.12) = 0.50 + 0.30.
    assert _step(p, x=-0.10, h=0.11, **args)[0] == pytest.approx(0.80)

    # Per-foot swing bonus caps at 28 steps (~0.56 s) without starving trail foot.
    p = _progress()
    for step_idx in range(28):
        r, gate, _, _ = _step(
            p, shaped=False, narrow=True, x=-0.10, h=0.05, contact=(False, True)
        )
        assert gate == 1.0
        if step_idx == 0:
            assert r == pytest.approx(0.30)
        else:
            assert r == pytest.approx(0.30)
    r_cap, gate_cap, _, _ = _step(
        p, shaped=False, narrow=True, x=-0.10, h=0.05, contact=(False, True)
    )
    assert r_cap == pytest.approx(0.0) and gate_cap == 0.0

    # Trail foot (right foot swinging) has its own independent 28-step budget.
    boxes = torch.tensor([[[0.05, 0, 0.03, 0.05, 1.0, 0.03]]])
    aux = dict(
        root_xy=torch.tensor([[-0.15, 0.0]]),
        foot_bounds=torch.tensor([[[-0.10, 0.15, 0.0], [-0.30, -0.10, 0.05]]]),
        pelvis_z=torch.tensor([0.78]),
        goal_dist=torch.tensor([2.0]),
        target_speed=torch.tensor([0.45]),
        sdf=torch.ones(1, 11),
    )
    events = dict(safe_progress=torch.tensor([True]), cleared_count=torch.zeros(1))
    terms = {
        k: torch.ones(1) for k in ("field_vel_track", "heading_align", "sdf_barrier")
    }
    motion = p.motion(
        aux["goal_dist"], events["safe_progress"], braking=0.45, target_step=0.009
    )
    r_trail, gate_trail, _ = p.guided(
        boxes,
        aux,
        events,
        torch.zeros(1, 1, dtype=torch.bool),
        torch.zeros(1),
        torch.zeros(1, 3),
        torch.zeros(1, 3),
        torch.tensor([[True, False]]),
        terms,
        *motion,
        narrow_hurdle=True,
    )
    assert r_trail.item() == pytest.approx(0.30) and gate_trail.item() == 1.0

    with pytest.raises(ValueError, match="narrow_hurdle"):
        _step(_progress(), shaped=True, narrow=True)
