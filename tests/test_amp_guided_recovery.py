"""Check the scene-preserving moving resets and G1 hip-axis perturbation."""

import json
import math
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest
import torch

from embodied_learning.data.amp_guidance import GuidedBank, _pitch_recovery
from embodied_learning.data.field_scenes import load_scene_manifest

ROOT = Path(__file__).resolve().parents[1] / "data/amp/g1_guided_v6"


def _bank(task):
    manifest = load_scene_manifest(ROOT / f"{task}.json")
    bank = GuidedBank(ROOT / f"{task}.npz", manifest, "cpu")
    bank.build_recovery_pools()
    return bank


@pytest.mark.parametrize(("task", "kind"), [("hurdle_step", 1), ("roof", 2)])
def test_recovery_stays_in_scene_and_beyond_the_last_obstacle(task, kind):
    torch.manual_seed(37)
    bank = _bank(task)
    scenes = torch.arange(len(bank.goals)).repeat(128)
    idx, source, offsets = bank.sample_recovery(scenes)
    assert torch.equal(bank.scene[idx], scenes)
    assert torch.equal(source, (scenes != 0).long() * kind)
    assert offsets.shape == (len(idx), 7)
    assert (offsets[:, :2] == 0).all()
    assert (offsets[:, 2:6].abs() <= torch.tensor([0.24, 0.12, 0.30, 0.45])).all()
    assert (offsets[source == 2, 6] == 0).all()
    assert offsets[source != 2, 6].min() < math.radians(-10)
    assert offsets[source != 2, 6].max() > math.radians(4)
    assert torch.deg2rad(torch.tensor(-12.0)) <= offsets[:, 6].min()
    assert offsets[:, 6].max() <= math.radians(6)
    all_ids = bank.recovery_pool
    assert (bank.step[all_ids] >= 3).all()
    gap = (
        bank.goals[bank.scene[all_ids], bank.goal[all_ids], 0]
        - bank.frames[all_ids, 0]
    )
    assert (gap > 0.65).all()
    assert (bank.phase[all_ids[bank.scene[all_ids] == 0]] == 4).all()
    records = json.loads((ROOT / f"{task}_audit.json").read_text())["audit"]
    starts = torch.where(bank.step == 0)[0]
    onset = torch.tensor(
        [
            math.ceil(
                50
                * (
                    np.max(row["both_feet_clear_s"])
                    if row["kind"] == "bar"
                    else row.get("head_clear_s", 0)
                )
            )
            for row in records
        ]
    )
    inside = all_ids[bank.scene[all_ids] != 0]
    elapsed = (
        bank.step[inside] - onset[torch.searchsorted(starts, inside, right=True) - 1]
    )
    assert elapsed.min() == 0 and elapsed.max() == 89
    assert (elapsed < 20).any() and (elapsed > 45).any()


def test_recovery_write_keeps_original_history_and_unperturbed_rows():
    torch.manual_seed(42)
    bank = _bank("hurdle_step")
    bank.build_stand_pools()
    ids = torch.tensor([1, 0, 2])
    idx, _, offsets = bank.sample_recovery(ids)
    stand, _, delta = bank.sample_stand(torch.tensor([0]))
    idx[1] = stand[0]
    offsets[1].zero_()
    offsets[1, :4] = delta[0]
    offsets[2].zero_()
    offsets[0, 6] = math.radians(-12)
    raw = bank.frames[idx].clone()
    count = len(ids)
    actions = torch.zeros(count, 29)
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
        scene_ids=ids.clone(),
        goal_ids=ids.clone(),
        goals=torch.zeros(count, 3),
        prev_goal_dist=torch.zeros(count),
    )
    env = SimpleNamespace(
        ctrl=ctrl,
        state=state,
        robot=Mock(),
        native=SimpleNamespace(
            scene=SimpleNamespace(env_origins=torch.zeros(count, 3)), sim=Mock()
        ),
        _prev_joint_vel=actions.clone(),
    )
    with pytest.raises(ValueError, match="offsets"):
        bank.write(env, ids, idx, offsets=offsets[:, :5])
    bank.write(env, ids, idx, offsets=offsets)
    root = env.robot.write_root_state_to_sim.call_args.args[0]
    joints = env.robot.write_joint_state_to_sim.call_args.args[0]
    assert torch.equal(bank.frames[idx], raw)
    assert torch.equal(joints[1:], raw[1:, 13:42])
    assert torch.equal(root[2], raw[2, :13])
    torch.testing.assert_close(root[1, :2], raw[1, :2] + delta[0, :2])
    torch.testing.assert_close(root[1, 7:9], raw[1, 7:9] + delta[0, 2:])
    torch.testing.assert_close(root[:, 10:12], raw[:, 10:12] + offsets[:, 4:6])
    torch.testing.assert_close(joints[0, [0, 6]], raw[0, [13, 19]] - offsets[0, 6])
    w, x, y, z = root[0, 3:7]
    assert 2 * (w * y - x * z) < 0
    for lag, values in enumerate(
        (ctrl.actions, ctrl.last_actions, ctrl.last_last_actions), 1
    ):
        assert torch.equal(values[ids], bank.frames[idx - lag, 71:])
    bank.write(env, ids[1:2], stand, offsets=delta)
    assert torch.equal(
        env.robot.write_root_state_to_sim.call_args.args[0], root[1:2]
    )


def test_back_lean_preserves_g1_foot_poses_and_valid_contacts():
    mj = pytest.importorskip("mujoco")
    pytest.importorskip("mjlab")
    from embodied_learning.data.g1_scene_motion import Demo, make_model

    bank = _bank("hurdle_step")
    records = json.loads((ROOT / "hurdle_step_audit.json").read_text())["audit"]
    for sid in (0, 5, 6):
        row = records[sid * 4]
        demo = Demo(row["name"], row["kind"], row["heights"], center=row["center"])
        model = make_model(demo)
        data = mj.MjData(model)
        feet = [
            model.geom(f"{s}_foot{i}_collision").id
            for s in ("left", "right")
            for i in range(1, 8)
        ]
        floor = model.geom("floor").id
        pool = bank.recovery_pool
        sample = pool[bank.scene[pool] == sid].unique()[::19]
        for angle in (0.0, -12.0, 6.0):
            batch = bank.frames[sample]
            if angle:
                _pitch_recovery(
                    batch, torch.full((len(sample),), math.radians(angle))
                )
            poses = []
            for frame in batch.numpy():
                data.qpos[:7], data.qpos[7:] = frame[:7], frame[13:42]
                assert (data.qpos[7:] >= model.jnt_range[1:, 0]).all()
                assert (data.qpos[7:] <= model.jnt_range[1:, 1]).all()
                mj.mj_fwdPosition(model, data)
                poses.append(np.c_[data.geom_xpos[feet], data.geom_xmat[feet]])
                for a, b in data.contact.geom:
                    assert (a == floor and b in feet) or (b == floor and a in feet)
            if not angle:
                reference = poses
            else:
                np.testing.assert_allclose(poses, reference, rtol=0, atol=1e-6)
