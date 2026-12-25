"""CPU contracts for shared-policy traversal and the compact AMP observation."""

from dataclasses import replace
from unittest.mock import Mock

import pytest
import torch

from embodied_learning.data.field_scenes import (
    FieldScene,
    SceneBox,
    SceneManifest,
    voxelize_scene,
)
from embodied_learning.perception.voxel_field import build_voxel_field
from embodied_learning.simulators.mjlab.cat_amp_env import (
    CatAmpEnv,
    CatAmpEnvOptions,
)
from embodied_learning.tasks.field_assets import FieldBank


@pytest.fixture(scope="module")
def mixed_scenes():
    flat = FieldScene(
        "flat",
        (-2.0, -1.0, 0.0),
        (41, 21, 21),
        0.10,
        (),
        ((-0.7, 0.0, 0.8),),
        ((1.3, 0.0, 0.8),),
    )
    bar = SceneBox((0.0, 0.0, 0.07), (0.08, 1.0, 0.07))
    roof = SceneBox((0.4, 0.0, 1.27), (0.5, 1.0, 0.10))
    scenes = (
        flat,
        replace(flat, id="bar", boxes=(bar,)),
        replace(flat, id="roof", boxes=(roof,)),
    )
    fields = tuple(
        (
            build_voxel_field(
                voxelize_scene(s),
                origin=s.origin,
                goal=s.goals[0],
                voxel_size=s.voxel_size,
            ),
        )
        for s in scenes
    )
    manifest = SceneManifest(scenes)
    return manifest, FieldBank(
        fields, manifest.identity, tuple(s.id for s in scenes)
    )


def _mixed_reset(env: CatAmpEnv) -> None:
    env.reset()
    for i in range(3):
        env.state.allowed = (i,)
        env.native.reset(env_ids=torch.tensor([i]))
    env.state.allowed = (0, 1, 2)
    # Exercise the parking latch without changing the obstacle encounters.
    env.state.goals[0, 0] = -0.67


@pytest.mark.parametrize("batched_fields", [False, True])
def test_compact_replay_preserves_inputs_and_rewards(
    mixed_scenes, monkeypatch, batched_fields
) -> None:
    opts = CatAmpEnvOptions(
        num_envs=3, v6=True, progress_control=True, terminal_balance=True
    )
    assert opts.obs_dim == 262
    full = CatAmpEnv(*mixed_scenes, device="cpu", options=opts)
    try:
        _mixed_reset(full)
        bc, aux = full._query_field_and_obs(update_latch=False, expert=True)
        assert bc.shape == (3, 262) and bc[0, 175] == 1
        assert bc[1, 176:241].max() > 0 and bc[2, 241:].min() < 2
        baseline = full.step(torch.zeros(3, 29))
    finally:
        full.close()

    compact = CatAmpEnv(
        *mixed_scenes,
        device="cpu",
        options=replace(opts, compact_obs=True, batched_fields=batched_fields),
    )
    try:
        assert compact.obs_dim == 175
        maps = Mock(side_effect=AssertionError("Unexpected local map sampling."))
        monkeypatch.setattr(compact.heightmap_bank, "sample_local_maps", maps)
        _mixed_reset(compact)
        labels, reward_inputs = compact._query_field_and_obs(
            update_latch=False, expert=True
        )
        assert torch.equal(labels, bc[:, :175])
        torch.testing.assert_close(reward_inputs, aux, rtol=0, atol=0)
        obs, *outputs = compact.step(torch.zeros(3, 29))
        assert torch.equal(obs, baseline[0][:, :175])
        torch.testing.assert_close(outputs, list(baseline[1:]), rtol=0, atol=0)
        maps.assert_not_called()
    finally:
        compact.close()


def test_mixed_batch_uses_scene_fall_height(mixed_scenes, monkeypatch) -> None:
    opts = CatAmpEnvOptions(
        num_envs=3, v6=True, compact_obs=True, hurdle_fall_pelvis_z_m=0.55
    )
    env = CatAmpEnv(*mixed_scenes, device="cpu", options=opts)
    try:
        _mixed_reset(env)
        query = env._query_field_and_obs

        def same_height(**kwargs):
            obs, aux = query(**kwargs)
            aux["pelvis_z"] = torch.full((3,), 0.52)
            return obs, aux

        monkeypatch.setattr(env, "_query_field_and_obs", same_height)
        obs, _, done, info = env.step(torch.zeros(3, 29))
        assert info["fall"].tolist() == [False, True, False]
        assert done.tolist() == [False, True, False]
        assert obs.shape == (3, 175)
    finally:
        env.close()


@pytest.mark.parametrize("batched", [False, True])
def test_grounded_gf_changes_only_the_foot_columns(
    mixed_scenes, batched, monkeypatch
) -> None:
    opts = CatAmpEnvOptions(
        v6=True, num_envs=3, compact_obs=True, batched_fields=batched
    )
    env = CatAmpEnv(*mixed_scenes, device="cpu", options=opts)
    try:
        _mixed_reset(env)
        data = env.robot.data
        slots = torch.arange(3)[:, None]
        feet = env.site_ids[3:5]
        z = torch.tensor([[-0.002, -0.006], [0.04, -0.02], [0.0, -0.003]])
        sites = data.site_pos_w.clone()
        sites[slots, feet, 2] = z + env.native.scene.env_origins[:, 2:]
        original = sites.clone()
        monkeypatch.setattr(type(data), "site_pos_w", property(lambda _: sites))
        obs, aux = env._query_field_and_obs(update_latch=False)
        labels, _ = env._query_field_and_obs(update_latch=False, expert=True)
        assert torch.equal(obs, labels)
        assert torch.equal(aux["feet_z"], z)
        reference = sites[:, feet] - env.native.scene.env_origins[:, None]
        reference[:, :, 2] = torch.where(z >= -0.01, z.clamp_min(0), z)
        expected = env.foot_bank.sample(
            reference, env.state.scene_ids, env.state.goal_ids
        ).guidance
        assert torch.equal(aux["guidance"][:, 3:5], expected)
        assert torch.all(expected[0].norm(dim=-1) > 0)
        assert not expected[1, 1].any()
        env.options = replace(opts, project_foot_guidance=False)
        old, prior = env._query_field_and_obs(update_latch=False)
        assert not old[0, 102:108].any()
        assert torch.equal(old[:, :102], obs[:, :102])
        assert torch.equal(old[:, 108:], obs[:, 108:])
        assert torch.equal(old[1], obs[1])
        assert not torch.equal(old[0], obs[0])
        for key in prior.keys() - {"guidance"}:
            assert torch.equal(aux[key], prior[key]), key
        assert torch.equal(data.site_pos_w, original)
    finally:
        env.close()
