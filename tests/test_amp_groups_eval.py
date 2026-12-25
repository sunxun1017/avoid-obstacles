"""Test the checkpoint watcher, paired dev contract and TensorBoard scalars."""

import json
from concurrent.futures import Future
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch


@pytest.fixture
def evaluator(monkeypatch):
    pytest.importorskip("mjlab")
    pytest.importorskip("tensorboard")
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]))
    from tools.experiments import evaluate_amp_groups

    return evaluate_amp_groups


def _reset(scene, group, cache):
    return dict(
        initial_state_sha256="state",
        initial_observation_sha256=scene.id,
        initial_full_262_sha256="legacy-" + scene.id,
        paired_start_goal_x=[
            [s[0], g[0]] for g in scene.goals for s in scene.starts
        ],
    )


@pytest.fixture
def context(evaluator, tmp_path, monkeypatch):
    args = SimpleNamespace(
        cache=tmp_path / "cache",
        output=tmp_path / "eval",
        reference=tmp_path / "old",
        run=tmp_path,
        start=50,
        end=150,
        every=50,
        once=True,
        workers=18,
        poll=0.01,
    )
    for suite in evaluator.joint.SCENES:
        path = evaluator.joint.build_phase2_manifest(
            tmp_path / f"{suite}.json", "dev", specialist=suite, v6=True
        )
        manifest = evaluator.joint.load_scene_manifest(path)
        evaluator.joint._write(
            args.reference / suite / "summary.json",
            dict(
                scene_identity=manifest.identity,
                split="dev",
                nominal_conditions=dict(seed=20261217),
                exact_initial_state_matched=True,
                scenes={s.id: _reset(s, None, None) for s in manifest.scenes},
            ),
        )

    def submit(function, *xs):
        f = Future()
        f.set_result(function(*xs))
        return f

    pool = SimpleNamespace(submit=submit)
    monkeypatch.setattr(evaluator, "_reset", _reset)
    monkeypatch.setattr(evaluator.joint, "_git_head", lambda: "revision")
    scenes, plan = evaluator._prepare(args, pool)
    return args, pool, scenes, plan


def test_reference_and_frozen_nominal_options(evaluator, context):
    args, pool, scenes, plan = context
    assert len(scenes) == 9
    for group in evaluator.GROUPS:
        opts = evaluator._conditions(group, 0.4)
        assert opts["num_envs"] == 16 and opts["seed"] == 20261217
        assert opts["episode_length_s"] == 22 and opts["parking_strength"] == 0.4
        assert opts["fall_pelvis_z_m"] == (0.5 if group == "roof" else 0.55)
        assert not any(
            opts[k]
            for k in (
                "random_pd",
                "random_rfi",
                "noise_level",
                "external_pushes",
                "rsi_prob",
            )
        )
    assert evaluator._prepare(args, pool)[1] == plan
    path = args.reference / "roof" / "summary.json"
    metadata = json.loads(path.read_text())
    metadata["scenes"]["dev_1_roof_117_110"]["initial_observation_sha256"] = (
        "changed"
    )
    path.write_text(json.dumps(metadata))
    with pytest.raises(ValueError, match="Unpaired"):
        evaluator._prepare(args, pool)


def _save(path, n):
    from embodied_learning.algorithms.amp_ppo import AmpActorCritic

    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        dict(
            completed_iterations=n,
            environment_steps=n * 64 * 4096,
            git_head="revision",
            obs_dim=175,
            action_dim=29,
            hidden_dims=[16, 16],
            actor_critic=AmpActorCritic(175, 29, (16, 16)).state_dict(),
            config={"amp": {"contextual": True}, "seed": 42},
            manifest_digest="motion",
            extra_metadata=dict(
                specialist="all",
                control_digest="bank",
                scene_identity="training",
                env_options=dict(
                    v6=True,
                    compact_obs=True,
                    terminal_balance=True,
                    grouped=True,
                    project_foot_guidance=True,
                    parking_strength=0.2,
                ),
            ),
        ),
        path,
    )


def test_checkpoint_resume_and_group_counts(evaluator, context, monkeypatch):
    from tensorboard.backend.event_processing.event_accumulator import (
        EventAccumulator,
    )

    args, pool, scenes, plan = context
    calls = []

    def replay(scene, actor, opts, cache, ref):
        assert not actor.training and opts.parking_strength == 0.2
        assert ref["initial_observation_sha256"] == "legacy-" + scene.id
        calls.append(scene.id)
        row = {name: 0 for name in evaluator.joint.COUNTS}
        row.update(
            **_reset(scene, ref["kind"], cache),
            n=16,
            safe_success=13,
            balanced_finish=10,
            first_event_step=dict(
                cleared_obstacle=[1] * 16,
                fall=[2, 2, 2] + [0] * 13,
                collision=[0, 1] + [0] * 14,
                reached_goal_once=[0, 0, 1] + [2] * 13,
            ),
        )
        return row

    monkeypatch.setattr(evaluator.joint, "_run_scene", replay)
    for n in (50, 100):
        _save(args.run / "train" / f"model_{n}.pt", n)
    log = args.output / "tensorboard"
    with evaluator.SummaryWriter(str(log)) as writer:
        evaluator._watch(args, pool, scenes, plan, writer)
    assert len(calls) == 18
    saved = json.loads((args.output / "100" / "summary.json").read_text())
    assert saved["groups"]["mixed"]["n"] == 32
    assert saved["groups"]["roof"]["balanced_finish"] == 30
    assert saved["groups"]["hurdle"]["fall_after_clear_before_goal"] == 3
    assert saved["groups"]["stand"]["n"] == 16
    assert not (args.output / "150" / "summary.json").exists()
    _save(args.run / "train" / "model_150.pt", 150)
    with evaluator.SummaryWriter(str(log), purge_step=50) as writer:
        evaluator._watch(args, pool, scenes, plan, writer)
    assert len(calls) == 27
    tb = EventAccumulator(str(log)).Reload()
    assert [(x.step, x.value) for x in tb.Scalars("dev/hurdle/safe_success")] == [
        (50, 39),
        (100, 39),
        (150, 39),
    ]
    assert tb.Scalars("dev/0_bar_06/safe_success_pct")[-1].value == 81.25
    (args.run / "train" / "model_50.pt").write_bytes(b"unexpected")
    with pytest.raises(ValueError, match="Stale"):
        evaluator._watch(args, pool, scenes, plan, None)


def test_exit_marker_prevents_hanging_after_failure(evaluator, context):
    args, pool, scenes, plan = context
    args.once = False
    (args.run / "training.exit.status").write_text("1")
    with pytest.raises(FileNotFoundError, match="model_50.pt"):
        evaluator._watch(args, pool, scenes, plan, None)


def test_wrong_checkpoint_is_rejected(evaluator, context):
    args, _, _, plan = context
    path = args.run / "model_50.pt"
    _save(path, 100)
    with pytest.raises(ValueError, match="Wrong checkpoint"):
        evaluator._checkpoint(path, 50, plan)
