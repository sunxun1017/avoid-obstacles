"""Verify phase sampling, trajectory symmetry and complete reset history."""

from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from embodied_learning.data.amp_guidance import GuidedBank
from embodied_learning.data.amp_stages import PhaseTrainingGroups, _WalkCache
from embodied_learning.data.amp_symmetry import mirror_joints
from embodied_learning.data.field_scenes import load_scene_manifest

N = 4096
ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def banks(tmp_path_factory):
    pytest.importorskip("mjlab")
    from tools.data.merge_guided_amp import merge_guided_banks
    from tools.experiments.train_amp_traversal import build_phase2_manifest

    path = tmp_path_factory.mktemp("training_data")
    merge_guided_banks(ROOT / "data/amp/g1_guided_v6", path)
    full = load_scene_manifest(
        build_phase2_manifest(path / "grouped.json", "train", v6=True, grouped=True)
    )
    bank = GuidedBank(
        path / "all.npz", load_scene_manifest(path / "all.json"), "cpu"
    )
    bank.build_stand_pools()
    bank.build_recovery_pools()
    return full, bank


@pytest.fixture
def grouped(banks):
    full, bank = banks
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(123)
        yield PhaseTrainingGroups(full, bank, N, torch.device("cpu")), bank


def _env(scene):
    n = len(scene)
    actions = torch.zeros(n, 29)
    ctrl = SimpleNamespace(
        actions=actions.clone(),
        last_actions=actions.clone(),
        last_last_actions=actions.clone(),
        targets=actions.clone(),
        default=0.0,
        action_scale=1.0,
        lower=-5.0,
        upper=5.0,
        indices=torch.arange(29),
    )
    state = SimpleNamespace(
        scene_ids=scene.clone(),
        goal_ids=torch.zeros(n, dtype=torch.long),
        goals=torch.zeros(n, 3),
        prev_goal_dist=torch.zeros(n),
    )
    return SimpleNamespace(
        ctrl=ctrl,
        state=state,
        robot=Mock(),
        native=SimpleNamespace(
            scene=SimpleNamespace(env_origins=torch.zeros(n, 3)), sim=Mock()
        ),
        _prev_joint_vel=actions.clone(),
        step_count=torch.full_like(scene, 50),
    )


def test_weighted_sources_preserve_layouts_and_deadlines(grouped):
    g, bank = grouped
    ids = torch.arange(N)
    scene = g.draw(ids)
    stages = bank.bc_stage()
    assert ((stages == 1) == ((bank.phase >= 1) & (bank.phase <= 3))).all()
    assert (
        bank.goals[bank.scene, bank.goal, 0][stages == 2]
        - bank.frames[stages == 2, 0]
        <= 0.45
    ).all()
    assert (torch.bincount(stages) > 0).all()
    phase = torch.zeros_like(ids)
    slots, idx, offsets = g.samples(bank, scene, ids, 0.5, phase)
    assert torch.equal(bank.scene[idx], scene[slots])
    assert torch.equal(g.source != 0, phase > 0)
    assert (
        torch.bincount(g.source).float() / N - torch.tensor([0.25, 0.30, 0.30, 0.15])
    ).abs().max() < 0.03
    assert ((phase == 4) == (g.source == 1)).all()
    assert ((phase >= 5) == (g.source == 3)).all()
    assert not g.policy_walk.any()
    assert 0.45 < g.mirrored[slots].float().mean() < 0.55
    assert (bank.phase[idx[g.source[slots] == 1]] == 0).all()
    skill = g.source == 2
    assert 0.45 < (g.group[skill] == 0).float().mean() < 0.55
    assert 0.45 < (phase[skill] == 1).float().mean() < 0.55
    prep = idx[(phase[slots] == 1) & (g.group[slots] == 0)]
    assert set(bank.goal[prep].tolist()) == {0, 1}
    seq = (bank.step == 0).long().cumsum(0)
    for sid in (7, 12, 19, 24):
        pool = 2 * sid + 1
        start = g._offset[pool]
        chosen = g._start_pool[start : start + g._length[pool]]
        assert len(torch.unique(seq[chosen])) == 4
        assert (bank.scene[chosen] == sid).all()
        assert len(chosen) == 4 * 26 * (3 if sid in (12, 24) else 1)
    assert set(scene[g.group == 2].tolist()) == set(range(25, 29))
    assert not offsets[g.source[slots] != 3].any()
    all_clear = torch.ones(N, dtype=torch.bool)
    for _ in range(100):
        assert not g.deadline(all_clear, ids * 0).any()
    assert torch.equal(g.deadline(all_clear, ids * 0), skill | (g.source == 1))
    assert torch.equal(g.deadline(all_clear, ids * 0 + 300), g.source != 0)
    snapshot = torch.stack(
        (g.source, g.group, g.standing, g.dynamic, g.landing_steps)
    ).clone()
    g.draw(ids[::2])
    current = torch.stack(
        (g.source, g.group, g.standing, g.dynamic, g.landing_steps)
    )
    assert torch.equal(snapshot[:, 1::2], current[:, 1::2])
    assert not g.landing_steps[::2].any()
    assert not torch.equal(snapshot[0, ::2], current[0, ::2])
    g.stage = 1
    scene = g.draw(ids)
    assert set(scene[g.group == 2].tolist()) == set(range(25, 33))


def test_reflection_restores_history_without_mutation(grouped):
    g, bank = grouped
    ids = torch.arange(N)
    scene = g.draw(ids)
    slots, idx, offsets = g.samples(bank, scene, ids, 0.5, torch.zeros_like(ids))
    env = _env(scene)
    original = bank.frames.clone()
    g.write(bank, env, slots, idx, offsets)
    assert torch.equal(original, bank.frames)
    assert torch.equal(scene, env.state.scene_ids)
    for lag, actual in enumerate(
        [env.ctrl.actions, env.ctrl.last_actions, env.ctrl.last_last_actions], 1
    ):
        expected = bank.history(idx, lag)
        expected = torch.where(
            g.mirrored[slots, None], mirror_joints(expected), expected
        )
        torch.testing.assert_close(actual[slots], expected)
    body = env.robot.write_root_state_to_sim.call_args.args[0]
    selected = g.mirrored[slots] & (g.source[slots] == 2)
    assert selected.any()
    raw = bank.frames[idx[selected], :13].clone()
    raw[:, [1, 4, 6, 8, 10, 12]] *= -1
    torch.testing.assert_close(body[selected], raw)
    torch.testing.assert_close(
        env._prev_joint_vel[slots[selected]],
        mirror_joints(bank.frames[idx[selected] - 1, 42:71]),
    )


def test_cached_walk_uses_real_pose_and_goal_but_not_failed_states(grouped):
    g, bank = grouped
    ids = torch.arange(N)
    scene = torch.full_like(ids, 7)
    env = _env(scene)
    row = bank.frames[torch.where(bank.scene == 7)[0][100]]
    d = env.robot.data
    d.root_link_pos_w = torch.tensor([-1.45, 0.03, 0.75]).repeat(N, 1)
    d.root_link_quat_w = row[3:7].repeat(N, 1)
    d.root_link_lin_vel_w = torch.tensor([0.43, 0.02, 0.04]).repeat(N, 1)
    d.root_link_ang_vel_w = row[10:13].repeat(N, 1)
    d.projected_gravity_b = torch.tensor([0, 0, -1.0]).repeat(N, 1)
    d.joint_pos = row[13:42].repeat(N, 1)
    d.joint_vel = row[42:71].repeat(N, 1)
    env.state.goal_ids[0] = 1
    env._prev_joint_vel[0] = 0.11
    env.ctrl.actions[0] = 0.22
    env.ctrl.last_actions[0] = 0.33
    env.ctrl.last_last_actions[0] = 0.44
    events = dict(amp_context=ids * 0, safe_progress=ids >= 0)
    contact = torch.ones(N, 2, dtype=torch.bool)
    contact[1] = False
    events["safe_progress"][2] = False
    for _ in range(8):
        g.observe(env, events, contact, ids >= 3)
    assert g._cache.size == 1
    scene = g.draw(ids)
    assert (scene[g.policy_walk] == 7).all()
    assert 0.45 < g.policy_walk[g.source == 1].float().mean() < 0.55
    slots, idx, offsets = g.samples(bank, scene, ids, 0.5, torch.zeros_like(ids))
    g.write(bank, env, slots, idx, offsets)
    use = g.policy_walk & ~g.mirrored
    assert use.any() and (env.state.goal_ids[use] == 1).all()
    for a, v in [
        (env.ctrl.actions, 0.22),
        (env.ctrl.last_actions, 0.33),
        (env.ctrl.last_last_actions, 0.44),
        (env._prev_joint_vel, 0.11),
    ]:
        assert (a[use] == v).all()
    s = env.robot.write_root_state_to_sim.call_args.args[0]
    torch.testing.assert_close(s[use[slots], :3], d.root_link_pos_w[use])
    assert (s[(g.policy_walk & g.mirrored)[slots], 1] == -0.03).all()


def test_cache_wrap_keeps_states_aligned():
    cache = _WalkCache(32, torch.device("cpu"))
    for i in range(10):
        x = torch.arange(32) + 32 * i
        cache.add(x.float()[:, None].expand(-1, 187), x, x + 1)
    assert cache.size == 256
    assert torch.equal(cache.scene.sort().values, torch.arange(64, 320))
    assert torch.equal(cache.scene + 1, cache.goal)
    assert torch.equal(cache.state[:, 2].long(), cache.scene)


def test_entrance_arrival_hold_caps_dwell_and_resets_on_draw(grouped):
    g, _ = grouped
    ids = torch.arange(N)
    g.draw(ids)
    entry = g.source == 0
    assert entry.any()
    not_cleared = torch.zeros(N, dtype=torch.bool)
    arrived = entry.clone()
    for _ in range(299):
        assert not g.deadline(not_cleared, ids * 0, arrived=arrived)[entry].any()
    assert g.deadline(not_cleared, ids * 0, arrived=arrived)[entry].all()
    g.draw(ids[entry])
    assert not g.arrival_hold[entry].any()
