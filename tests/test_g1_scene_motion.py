"""Physical and data regressions for the validated G1 scene bank."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from embodied_learning.data.amp_motion_bank import AmpMotionBank

ROOT = Path(__file__).resolve().parents[1]
BANK = ROOT / "data/amp/g1_scene_v6"


def test_checked_in_experts_have_clean_contexts_and_passages() -> None:
    reports = json.loads((BANK / "validation.json").read_text())["clips"]
    bank = AmpMotionBank.from_manifest(BANK / "manifest.json")
    assert {clip.clip_id for clip in bank.clips} == set(reports)
    assert set(bank.available_contexts) == {0, 1, 2, 3}
    assert bank.num_valid_rsi > 0
    for name, result in reports.items():
        if result["kind"] == "bar" and name.endswith("_l"):
            partner = reports[name[:-1] + "r"]
            first = np.argmin(result["both_feet_clear_s"], axis=1)
            second = np.argmin(partner["both_feet_clear_s"], axis=1)
            assert (first != second).all(), (
                "Require both leading feet over each bar."
            )
    for clip in bank.clips:
        result = reports[clip.clip_id]
        assert result["accepted"] and result["first_hit"] is None
        assert result["sha256"] == clip.sha256
        assert result["joint_limit_margin_rad"] >= 0
        assert result["final_stand_s"] >= 3
        if result["boxes"]:
            assert result["min_gap_m"] >= 0.01
        if result["kind"] == "bar":
            cleared = np.array(result["both_feet_clear_s"])
            assert cleared.shape == (len(result["boxes"]), 2)
            assert (cleared > 0).all()
        if result["kind"] == "roof":
            assert result["full_head_entered"]
            assert result["head_travel_m"] > result["length"]
            assert result["head_top_max_m"] < result["heights"][0]
        with np.load(BANK / clip.path) as data:
            ctx = data["frame_context"]
            ordinary = ctx == 0
            assert (data["root_pos_w"][ordinary, 2] >= 0.70).all()
            assert (data["joint_pos"][ordinary, 14] <= 0.25).all()
            assert not data["rsi_valid"][~ordinary].any()
            if result["kind"] != "flat":
                assert not data["rsi_valid"].any()
            if result["kind"] == "roof" and result["heights"][0] == 1.35:
                assert not (ctx == 1).any()


@pytest.mark.parametrize("clip", ["bar_16_l", "roof_115_130_l"])
def test_dynamic_expert_matches_bank_and_rejects_collisions(
    clip, monkeypatch, tmp_path
) -> None:
    mj = pytest.importorskip("mujoco")
    pytest.importorskip("mjlab")
    monkeypatch.syspath_prepend(str(ROOT))
    from embodied_learning.data.g1_scene_motion import make_model
    from tools.data.build_scene_amp import Audit, generate, scenarios

    demo = next(s for s in scenarios() if s.name == clip)
    report, meta = generate(demo, tmp_path)
    assert report["accepted"] and meta is not None
    assert report["samples"] == (meta.num_frames + 50) * 10
    with (
        np.load(tmp_path / meta.path) as actual,
        np.load(BANK / meta.path) as expected,
    ):
        assert actual["frame_context"].tolist() == expected["frame_context"].tolist()
        np.testing.assert_allclose(
            actual["root_pos_w"], expected["root_pos_w"], atol=0.002
        )
        # Put a standing pose in the middle of the obstacle. The physical audit
        # must reject both a foot through the bar and a head through the roof.
        model = make_model(demo)
        data = mj.MjData(model)
        data.qpos[:3] = actual["root_pos_w"][-1]
        data.qpos[0] = demo.center
        data.qpos[3:7] = actual["root_quat_wxyz"][-1]
        data.qpos[7:] = actual["joint_pos"][-1]
        mj.mj_forward(model, data)
        audit = Audit(model, demo)
        audit.observe(data)
        bad = audit.summary()
        assert not bad["accepted"]
        assert bad["min_gap_m"] < 0
        assert "box0" in bad["first_hit"]["geoms"]
