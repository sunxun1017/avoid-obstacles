"""Paired reward, PPO and simulator checks for the optional v6 comparison."""

from dataclasses import replace

import pytest
import torch

from embodied_learning.algorithms.amp_ppo import AmpActorCritic, exploration_schedule
from embodied_learning.tasks.amp_progress import ProgressReward


def test_schedule_and_shuffled_likelihoods():
    assert exploration_schedule(0) == pytest.approx((0.7, 0.8))
    assert exploration_schedule(125)[0] == pytest.approx(0.55)
    assert exploration_schedule(250)[0] == pytest.approx(0.4)
    assert exploration_schedule(1500) == pytest.approx((0.4, 0.25))
    model = AmpActorCritic(5, 3, (12,))
    scale = torch.ones(8, 1)
    scale[::4] = exploration_schedule(250)[0]
    obs = torch.randn(24, 5)
    actions, logp, _, mean, sd = model.act(obs, scale.repeat(3, 1))
    idx = torch.randperm(24)
    new_logp, entropy, _, new_mean, new_sd = model.evaluate(
        obs[idx], actions[idx], scale[idx % 8]
    )
    torch.testing.assert_close(new_logp, logp[idx])
    torch.testing.assert_close(new_mean, model.act_deterministic(obs[idx]))
    torch.testing.assert_close(new_sd, sd[idx])
    torch.testing.assert_close(sd[0], 0.4 * sd[1])
    torch.testing.assert_close(mean, model.act_deterministic(obs))
    assert torch.isfinite(entropy).all()
    (-new_logp.mean()).backward()
    assert torch.isfinite(model.log_std.grad).all()


def test_stall_progress_braking_and_no_repeat_credit():
    p = ProgressReward(4, 1, torch.device("cpu"))
    p.reset(torch.arange(4), torch.tensor([4.0, 4.0, 0.3, 4.0]))
    safe = torch.tensor([True, True, True, False])
    for t in range(1, 81):
        r, gate, stall = p.motion(
            torch.tensor([4.0 - 0.009 * t, 4.0, 0.3, 4.0 - 0.009 * t]),
            safe,
            braking=0.45,
            target_step=0.009,
        )
        assert bool(stall[1]) == (t >= 35)
        assert r[2] == r[3] == 0
    assert r[0] > 0 and gate[0] > 0.9 and gate[1] == gate[3] == 0
    assert r[1] < 0 and stall.tolist() == [False, True, False, False]
    for d in (3.6, 3.29):
        r, _, _ = p.motion(
            torch.tensor([d, 4.0, 0.3, 4.0]), safe, braking=0.45, target_step=0.009
        )
        assert r[0] == 0
    p.reset(torch.tensor([1]), torch.tensor([5.0]))
    assert p.best[0] < 3.3 and p.best[1] == 5 and p.slow[1] == 0 and p.pace[0] > 0


def test_safe_swing_lead_trail_and_recovery_are_one_shot():
    p = ProgressReward(3, 2, torch.device("cpu"))
    boxes = torch.tensor(
        [[[0.0, 0.0, 0.05, 0.08, 1.0, 0.05], [0.8, 0.0, 0.05, 0.08, 1.0, 0.05]]] * 3
    )
    boxes[2, 0] = torch.tensor([0.0, 0.0, 1.3, 0.6, 1.0, 0.1])
    boxes[2, 1] = 0
    aux = dict(
        foot_bounds=torch.tensor([[[-0.10, 0.1, 0.12], [-0.4, -0.2, 0.0]]] * 3),
        root_xy=torch.ones(3, 2),
        head_sdf=torch.full((3,), 0.1),
        pelvis_z=torch.full((3,), 0.76),
    )
    events = dict(
        safe_progress=torch.tensor([True, False, True]),
        under_roof=torch.zeros(3, dtype=torch.bool),
        cleared_count=torch.zeros(3),
    )
    cleared = torch.zeros(3, 2, dtype=torch.bool)
    waist = torch.zeros(3)

    def sample():
        return p.passage(boxes, aux, events, cleared, waist)[0].tolist()

    assert sample() == [0.5, 0.0, 0.0]
    assert sample() == [0.0, 0.0, 0.0]
    aux["foot_bounds"][:, 0] = torch.tensor([0.10, 0.30, 0.0])
    cleared[2, 0] = True
    waist[2] = 0.45
    assert sample() == [1.0, 0.0, 0.0]
    waist.zero_()
    aux["foot_bounds"][:, 1] = torch.tensor([-0.1, 0.1, 0.15])
    assert sample() == [0.5, 0.0, 1.5]
    assert sample() == [0.0, 0.0, 0.0]
    aux["foot_bounds"][:, 0] = torch.tensor([0.72, 0.92, 0.15])
    assert sample() == [0.5, 0.0, 0.0]
    p.reset(torch.tensor([2]), torch.tensor([3.0]))
    assert sample() == [0.0, 0.0, 1.5]


def test_native_progress_preserves_io_and_resets_only_done_slots():
    from embodied_learning.data.field_scenes import (
        FieldScene,
        SceneManifest,
        voxelize_scene,
    )
    from embodied_learning.perception.voxel_field import build_voxel_field
    from embodied_learning.simulators.mjlab.cat_amp_env import (
        CatAmpEnv,
        CatAmpEnvOptions,
    )
    from embodied_learning.tasks.field_assets import FieldBank

    scene = FieldScene(
        "flat",
        (-2.0, -1.0, 0.0),
        (41, 21, 21),
        0.1,
        (),
        ((-1.3, 0.0, 0.8),),
        ((1.3, 0.0, 0.8),),
    )
    manifest = SceneManifest((scene,))
    field = build_voxel_field(
        voxelize_scene(scene),
        origin=scene.origin,
        goal=scene.goals[0],
        voxel_size=scene.voxel_size,
    )
    bank = FieldBank(((field,),), manifest.identity, (scene.id,))
    opts = CatAmpEnvOptions(
        v6=True, num_envs=2, episode_length_s=0.04, stand_hold_steps=150
    )
    baseline = CatAmpEnv(manifest, bank, device="cpu", options=opts)
    try:
        first = baseline.reset()
        after = baseline.step(torch.zeros(2, 29))[0]
    finally:
        baseline.close()
    env = CatAmpEnv(
        manifest, bank, device="cpu", options=replace(opts, progress_control=True)
    )
    try:
        torch.testing.assert_close(env.reset(), first, rtol=0, atol=0)
        state = env.state.progress
        assert state is not None
        state.lead[:] = True
        env.step_count[1] = 1
        obs, rew, done, info = env.step(torch.zeros(2, 29))
        assert done.tolist() == [False, True]
        assert state.lead[:, 0].tolist() == [True, False]
        torch.testing.assert_close(obs[0], after[0], rtol=0, atol=0)
        torch.testing.assert_close(obs[1], first[1], rtol=0, atol=0)
        assert torch.isfinite(rew).all() and not info["stalled"].any()
    finally:
        env.close()
