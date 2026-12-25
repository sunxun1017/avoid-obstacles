"""Check dev pairing and count every trial in joint AMP comparisons."""

from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch


@pytest.fixture
def evaluator(monkeypatch):
    pytest.importorskip("mjlab")
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]))
    from tools.experiments import evaluate_amp_joint

    return evaluate_amp_joint


@dataclass(frozen=True)
class _Options:
    compact_obs: bool
    project_foot_guidance: bool = False


def test_first_frame_pair_reconstructs_legacy_input_without_changing_env(evaluator):
    full = torch.arange(16 * 262, dtype=torch.float32).reshape(16, 262)
    opts = _Options(compact_obs=True)

    def observe(*, update_latch):
        assert not update_latch and not env.options.compact_obs
        return full, {}

    env = SimpleNamespace(options=opts, _query_field_and_obs=observe)
    compact = full[:, :175].clone()
    legacy = evaluator._hash_tensor(full)
    checks = evaluator._observation_hashes(env, compact, legacy)
    assert env.options is opts
    assert checks["initial_common_175_sha256"] == evaluator._hash_tensor(compact)
    assert checks["initial_full_262_sha256"] == legacy
    assert checks["initial_observation_sha256"] != legacy
    with pytest.raises(ValueError, match="common"):
        evaluator._observation_hashes(env, compact + 1, legacy)
    assert env.options is opts
    with pytest.raises(ValueError, match="baseline"):
        evaluator._observation_hashes(env, compact, "different")
    env.options = _Options(compact_obs=False)
    assert (
        evaluator._observation_hashes(env, full, legacy)["initial_common_175_sha256"]
        == checks["initial_common_175_sha256"]
    )


@pytest.mark.parametrize("compact", [True, False])
def test_projected_reset_pairs_only_foot_guidance(evaluator, compact):
    original = _Options(compact_obs=compact, project_foot_guidance=True)
    legacy = torch.zeros((16, 262))
    projected = legacy.clone()
    projected[0, 102:108] = 0.25
    obs = projected[:, :175] if compact else projected
    expected = evaluator._hash_tensor(legacy)

    def observe(*, update_latch):
        assert not update_latch and not env.options.compact_obs
        return (projected if env.options.project_foot_guidance else legacy), {}

    env = SimpleNamespace(options=original, _query_field_and_obs=observe)
    checks = evaluator._observation_hashes(env, obs, expected)
    assert checks["initial_full_262_sha256"] == expected
    assert checks["initial_policy_full_262_sha256"] == evaluator._hash_tensor(
        projected
    )
    assert checks["initial_foot_guidance_changed_rows"] == 1
    assert checks["initial_foot_guidance_max_abs_delta"] == 0.25
    assert env.options is original
    if compact:
        with pytest.raises(ValueError, match="common"):
            evaluator._observation_hashes(env, legacy[:, :175], expected)
    for index in (101, 108, 261):
        projected[1, index] = 1
        with pytest.raises(ValueError, match="outside"):
            evaluator._observation_hashes(env, obs, expected)
        projected[1, index] = 0
        assert env.options is original
    with pytest.raises(ValueError, match="baseline"):
        evaluator._observation_hashes(env, obs, evaluator._hash_tensor(projected))


def test_dev_conditions_and_fall_thresholds(evaluator):
    saved = dict(
        terminal_balance=True,
        parking_strength=0.2,
        compact_obs=True,
        project_foot_guidance=True,
    )
    for suite, threshold in (("hurdle_step", 0.55), ("roof", 0.50)):
        opts = evaluator._options(suite, saved)
        assert opts.num_envs == 16 and opts.seed == 20261217
        assert opts.episode_length_s == 22 and opts.fall_pelvis_z_m == threshold
        assert opts.terminal_balance and opts.parking_strength == 0.2
        assert (
            opts.compact_obs and opts.balanced_starts and opts.project_foot_guidance
        )
        assert not opts.rsi_prob and not opts.random_pd and not opts.noise_level
        assert not opts.random_rfi and not opts.terminate_on_collision
    # Before balance practice, use the same zero-ramp diagnostic as the baseline.
    pre = evaluator._options(
        "roof", dict(terminal_balance=False, parking_strength=1)
    )
    assert pre.parking_strength == 0 and not pre.compact_obs
    assert not pre.project_foot_guidance


def test_summary_keeps_flat_separate_and_all_failures_in_denominators(evaluator):
    scenes = {}
    for name in evaluator.SCENES["roof"]:
        row = dict.fromkeys(evaluator.COUNTS, 0)
        flat = name == "dev_flat_anchor"
        row.update(
            kind="flat" if flat else "roof",
            n=16,
            safe_success=16 if flat else 8,
            balanced_finish=14 if flat else 5,
            collision=0 if flat else 7,
            fall=0 if flat else 1,
        )
        scenes[name] = row
    totals = evaluator._totals(scenes)
    assert totals["flat"]["n"] == 16
    assert totals["obstacles"]["n"] == 48
    assert totals["obstacles"]["safe_success"] == 24
    assert totals["all"]["balanced_finish"] == 29
    assert totals["all"]["n"] == 64
    assert totals["all"]["collision"] == 21 and totals["all"]["fall"] == 3


def test_pairing_rejects_changed_seed_with_legacy_report(evaluator, tmp_path):
    import json
    from dataclasses import asdict

    nominal = dict(
        asdict(
            evaluator._options(
                "roof", dict(compact_obs=True, project_foot_guidance=True)
            )
        ),
        kp_scale=1.0,
        kd_scale=1.0,
        external_pushes=False,
    )
    saved = dict(nominal, parking_strength=0.2)
    for name in (
        "compact_obs",
        "hurdle_fall_pelvis_z_m",
        "batched_fields",
        "project_foot_guidance",
    ):
        saved.pop(name, None)
    ref = dict(
        specialist="roof",
        split="dev",
        device="cpu",
        manifest_digest="bank",
        scene_identity="scenes",
        nominal_conditions=saved,
        scenes={s: {"n": 16} for s in evaluator.SCENES["roof"]},
        exact_initial_state_matched=True,
    )
    path = tmp_path / "summary.json"
    path.write_text(json.dumps(ref))
    args = (path, "roof", SimpleNamespace(identity="scenes"))
    assert evaluator._baseline(*args, nominal, "bank") == ref
    with pytest.raises(ValueError, match="Unpaired"):
        evaluator._baseline(*args, dict(nominal, seed=7), "bank")
