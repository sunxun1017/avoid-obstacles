"""Paired scene, observation and evaluation contracts for G1 AMP."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from embodied_learning.data.amp_motion_bank import manifest_sha256
from embodied_learning.data.field_scenes import (
    FieldScene,
    SceneBox,
    load_scene_manifest,
    voxelize_scene,
)
from embodied_learning.perception.voxel_heightmap import VoxelHeightmapBank
from embodied_learning.tasks.amp_evaluation import TraversalEvents, checkpoint_v6


@pytest.fixture
def cli(monkeypatch):
    pytest.importorskip("mjlab")
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]))
    from tools.experiments import train_amp_traversal

    return train_amp_traversal


@pytest.mark.parametrize("specialist", ["roof", "hurdle_step", "all"])
def test_paired_scenes_and_disjoint_holdouts(cli, tmp_path, specialist):
    seen = set()
    for split in ("train", "dev", "blind"):
        path = cli.build_phase2_manifest(
            tmp_path / f"{split}.json", split, specialist, v6=True
        )
        scenes = load_scene_manifest(path).scenes
        flat = scenes[0]
        assert not flat.boxes
        assert len(flat.starts) > 1 and len(flat.goals) > 1
        if split != "train":
            assert len(set(flat.starts)) * len(set(flat.goals)) == 16
        assert all((s.starts, s.goals) == (flat.starts, flat.goals) for s in scenes)
        assert all("step" not in s.id for s in scenes)
        placements = {s.boxes for s in scenes[1:]}
        assert not seen.intersection(placements)
        seen.update(placements)
        for scene in scenes[1:]:
            front = scene.boxes[0].center[0] - scene.boxes[0].half_size[0]
            back = scene.boxes[-1].center[0] + scene.boxes[-1].half_size[0]
            assert front - max(p[0] for p in scene.starts) >= 0.90
            assert min(p[0] for p in scene.goals) - back >= 0.90
        if specialist != "hurdle_step":
            roofs = [s.boxes[0] for s in scenes if "_roof_" in s.id]
            assert len({b.half_size[0] for b in roofs}) > 1
            assert len({b.center[0] for b in roofs}) > 1
        if specialist != "roof":
            bars = [s.boxes[0] for s in scenes if "_bar_" in s.id]
            assert len({b.center[0] for b in bars}) > 1
            assert all(b.half_size[0] == 0.08 for b in bars)
            assert any(len(s.boxes) == 3 for s in scenes)


def test_legacy_layout_and_opt_in_steps(cli, tmp_path):
    path = cli.build_phase2_manifest(tmp_path / "v5.json", "train", "hurdle_step")
    scenes = load_scene_manifest(path).scenes
    assert len(scenes) == 12 and scenes[0].id == "flat_anchor"
    assert sum("step" in s.id for s in scenes) == 4
    with pytest.raises(ValueError, match="layout"):
        cli.build_phase2_manifest(path, "train", "hurdle_step", v6=True)
    v6 = cli.build_phase2_manifest(
        tmp_path / "v6.json", "train", "hurdle_step", v6=True, include_steps=True
    )
    assert any("step" in s.id for s in load_scene_manifest(v6).scenes)


@pytest.mark.parametrize("compact, width", [(False, 262), (True, 175)])
def test_observation_contract_conserved_on_resume(cli, compact, width):
    opts = {"compact_obs": True} if compact else {}
    ckpt = {"extra_metadata": {"env_options": opts}, "obs_dim": width}
    assert cli._observation_mode(None, ckpt) is compact
    assert cli._observation_mode(compact, ckpt) is compact
    with pytest.raises(ValueError, match="observation layout"):
        cli._observation_mode(not compact, ckpt)
    with pytest.raises(ValueError, match="width"):
        cli._observation_mode(None, {**ckpt, "obs_dim": 176})


def test_v6_bank_and_resume_contracts(cli, tmp_path):
    bank = tmp_path / "manifest.json"
    bank.write_text(json.dumps({"clips": [{"source": "g1_scene_v6"}]}))
    assert cli._training_version(bank, None)
    assert not cli._training_version(bank, False)
    assert not checkpoint_v6({})
    with pytest.raises(ValueError, match="v5 and v6"):
        checkpoint_v6({}, expected=True)
    with pytest.raises(ValueError, match="disagree"):
        checkpoint_v6(
            {
                "extra_metadata": {"env_options": {"v6": True}},
                "config": {"amp": {"contextual": False}},
            }
        )
    ckpt = tmp_path / "snapshot.pt"
    meta = {"specialist": "roof", "env_options": {"v6": True}}
    torch.save(
        {"extra_metadata": meta, "manifest_digest": manifest_sha256(bank)}, ckpt
    )
    assert cli._check_resume(ckpt, True, bank, "roof", False) == meta
    with pytest.raises(ValueError, match="v5"):
        cli._check_resume(ckpt, False, bank, "roof", False)
    with pytest.raises(ValueError, match="specialist"):
        cli._check_resume(ckpt, True, bank, "hurdle_step", False)
    bank.write_text(json.dumps({"clips": [{"source": "g1_ik_v5"}]}))
    assert not cli._training_version(bank, None)
    with pytest.raises(ValueError, match="g1_scene_v6"):
        cli._training_version(bank, True)
    bank.write_text(
        json.dumps(
            {
                "clips": [
                    {"source": "g1_scene_v6"},
                    {"source": "g1_ik_v5"},
                ]
            }
        )
    )
    for requested in (None, True):
        with pytest.raises(ValueError, match="g1_scene_v6"):
            cli._training_version(bank, requested)
    with pytest.raises(ValueError, match="bank"):
        cli._check_resume(ckpt, True, bank, "roof", False)
    with pytest.raises(ValueError, match="contexts"):
        cli._check_v6_bank(
            SimpleNamespace(available_contexts=(0, 2, 3)), "roof", False
        )


def test_production_rollout_capacity_and_resume_defaults(cli):
    assert cli._rollout_and_capacity(True, 4096) == (64, 262_144)
    assert cli._rollout_and_capacity(True, 256) == (64, 200_000)
    assert cli._rollout_and_capacity(False, 8192) == (32, 200_000)
    assert cli._collision_termination(True, None, {})
    assert not cli._collision_termination(False, None, {})
    assert not cli._collision_termination(True, False, {})
    meta = {"env_options": {"terminate_on_collision": False}}
    assert not cli._collision_termination(True, None, meta)
    assert cli._collision_termination(True, True, meta)
    assert cli._collision_termination(False, None, {"terminate_on_collision": True})


def test_paired_native_evaluation(cli, tmp_path, monkeypatch):
    """Exercise CPU resets and first terminal steps without PPO."""
    records = []
    for name, boxes in (
        ("flat", []),
        ("roof", [cli._box(0.0, 0.0, 1.23, 0.8, 1.8, 0.2)]),
    ):
        record = cli._scene_record(name, boxes)
        record.update(
            shape=[37, 21, 21],
            origin=[-1.8, -1.0, 0.0],
            voxel_size=0.1,
            starts=[[-1.3, 0.0, 0.8], [-1.1, 0.0, 0.8]],
            goals=[[1.3, 0.0, 0.8], [1.1, 0.0, 0.8]],
        )
        records.append(record)
    path = tmp_path / "pair.json"
    path.write_text(json.dumps({"scenes": records}))
    actor = SimpleNamespace(
        act_deterministic=lambda obs: obs.new_zeros(len(obs), 29)
    )
    checkpoint = {
        "extra_metadata": {
            "env_options": {"v6": True, "terminate_on_collision": True}
        }
    }
    monkeypatch.setattr(cli, "load_amp_policy", lambda *a, **kw: (actor, checkpoint))
    make_env = cli.CatAmpEnv

    def short_episode(*args, **kwargs):
        env = make_env(*args, **kwargs)
        assert not env.options.terminate_on_collision
        assert env.max_steps == 1100
        assert len(env.state.manifest.scenes) == 1
        env.max_steps = 2
        return env

    monkeypatch.setattr(cli, "CatAmpEnv", short_episode)
    summary = cli.evaluate_policy(
        tmp_path / "unused.pt",
        path,
        tmp_path / "cache",
        device="cpu",
        num_episodes_per_scene=4,
    )
    assert summary["v6"] and summary["nominal_conditions"]["balanced_starts"]
    assert summary["nominal_conditions"]["target_speed_m_s"] == 0.45
    assert summary["nominal_conditions"]["episode_length_s"] == 22.0
    assert not summary["nominal_conditions"]["terminate_on_collision"]
    torch.testing.assert_close(
        torch.tensor(summary["paired_start_goal_x"]),
        torch.tensor([[-1.3, 1.3], [-1.1, 1.3], [-1.3, 1.1], [-1.1, 1.1]]),
    )
    for result in summary["scenes"].values():
        assert result["n"] == 4 and result["safe_success"] == 0
        assert result["fall"] == result["collision"] == 0


def test_physical_heightmaps_disambiguate_identical_voxels():
    def scene(bottom, height):
        return FieldScene(
            id="test",
            origin=(-1.0, -0.6, 0.0),
            shape=(41, 25, 35),
            voxel_size=0.05,
            boxes=(
                SceneBox((0.0, 0.0, bottom + height / 2), (0.08, 0.5, height / 2)),
            ),
            starts=((-0.8, 0.0, 0.8),),
            goals=((0.8, 0.0, 0.8),),
        )

    scenes = (
        scene(0, 0.10),
        scene(0, 0.13),
        scene(0, 0.06),
        scene(0, 0.09),
        scene(1.18, 0.20),
        scene(1.19, 0.20),
    )
    fields = tuple(
        SimpleNamespace(
            origin=s.origin,
            voxel_size=s.voxel_size,
            occupied=torch.tensor(voxelize_scene(s)),
        )
        for s in scenes
    )
    for i in (0, 2, 4):
        assert torch.equal(fields[i].occupied, fields[i + 1].occupied)
    bank = VoxelHeightmapBank(fields, scenes=scenes)
    ids = torch.arange(6)
    heading = torch.tensor([[1.0, 0.0]]).expand(6, 2)
    ground, ceiling = bank.sample_local_maps(torch.zeros(6, 2), heading, ids)
    torch.testing.assert_close(
        ground.amax(-1), torch.tensor([0.10, 0.13, 0.06, 0.09, 0, 0])
    )
    torch.testing.assert_close(
        ceiling.amin(-1), torch.tensor([2, 2, 2, 2, 1.18, 1.19])
    )
    packed = VoxelHeightmapBank(fields, scenes=scenes, batched=True)
    order = torch.tensor([1, 2, 0, 3, 5, 1, 4, 3, 4, 0])
    generator = torch.Generator().manual_seed(42)
    xy = torch.randn(len(order), 2, generator=generator)
    facing = torch.randn(len(order), 2, generator=generator)
    for method, points in [
        ("sample_local_maps", xy),
        ("sample_foot_obstacle_height", torch.stack([xy, -xy], dim=1)),
    ]:
        ref = getattr(bank, method)(points, facing, order)
        actual = getattr(packed, method)(points, facing, order)
        for a, b in zip(ref, actual, strict=True):
            assert torch.equal(a, b)
    under, _ = bank.sample_foot_obstacle_height(torch.zeros(6, 2, 2), heading, ids)
    torch.testing.assert_close(under[:, 0], ground.amax(-1))


def _signals(n: int) -> dict[str, torch.Tensor]:
    return {
        k: torch.zeros(n, dtype=torch.bool)
        for k in (
            "strict_settled_now",
            "reached_goal",
            "obstacle_collision",
            "fall",
            "entered_roof",
            "under_roof",
            "cleared_first_obstacle",
            "cleared_obstacle",
        )
    } | {
        "head_top_z": torch.full((n,), 1.10),
        "pelvis_z": torch.full((n,), 0.65),
        "waist_pitch": torch.full((n,), 0.35),
    }


def test_evaluation_preserves_terminal_events_and_rejects_bypass():
    events = TraversalEvents(torch.zeros(4), flat=False)
    for i in range(105):
        info = _signals(4)
        info["under_roof"][0] = i < 2
        info["entered_roof"][0] = i == 0
        info["cleared_obstacle"][:3] = i == 2
        info["reached_goal"][:] = i == 3
        info["strict_settled_now"][:] = i >= 4
        info["fall"][1] = i == 5
        info["obstacle_collision"][2] = i == 104
        events.update(info, info["fall"] | (i == 104))
    summary = events.summary()
    assert summary["cleared_obstacle"] == 3 and summary["entered_roof"] == 1
    assert summary["fall_after_reach"] == 1 and summary["settled_stand"] == 3
    assert summary["collision"] == 1 and summary["flat_false_crouch"] == 0
    assert summary["safe_success"] == 1
    assert summary["first_event_step"]["collision"] == [0, 0, 105, 0]
    assert events.summary(require_clear=False)["safe_success"] == 2


def test_false_crouch_and_standing_require_consecutive_frames():
    events = TraversalEvents(torch.zeros(2), flat=True)
    for i in range(110):
        info = _signals(2)
        info["strict_settled_now"][:] = True
        info["reached_goal"][:] = i == 0
        info["strict_settled_now"][1] = i != 30
        if i % 15 == 14:
            info["pelvis_z"][1] = 0.75
        events.update(info, torch.zeros(2, dtype=torch.bool))
    summary = events.summary()
    assert summary["flat_false_crouch"] == 1
    assert summary["first_event_step"]["flat_false_crouch"] == [15, 0]
    assert summary["first_event_step"]["settled_stand"] == [100, 0]
    assert summary["safe_success"] == 1
