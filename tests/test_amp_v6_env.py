"""CPU regressions for AMP physical contacts, reference resets and milestones."""

from dataclasses import replace
from types import SimpleNamespace

import pytest
import torch

from embodied_learning.data.field_scenes import (
    FieldScene,
    SceneBox,
    SceneManifest,
    voxelize_scene,
)
from embodied_learning.perception.voxel_field import build_voxel_field
from embodied_learning.robots.g1 import CAT_TORQUE_LIMIT
from embodied_learning.simulators.mjlab.amp_control import (
    AMP_DEFAULT_ACTION_SCALE,
    AMP_V6_ACTION_SCALE,
)
from embodied_learning.simulators.mjlab.amp_geometry import (
    AmpGeometry,
    _box_clearance,
)
from embodied_learning.simulators.mjlab.cat_amp_env import (
    CatAmpEnv,
    CatAmpEnvOptions,
    _advance_stand,
)
from embodied_learning.tasks.cat_amp_reward import traversal_reward
from embodied_learning.tasks.field_assets import FieldBank


@pytest.fixture(scope="module")
def step_env():
    scene = FieldScene(
        "step_06",
        (-2.0, -1.0, 0.0),
        (41, 21, 21),
        0.1,
        (SceneBox((0.0, 0.0, 0.03), (0.5, 1.0, 0.03)),),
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
    env = CatAmpEnv(
        manifest,
        bank,
        device="cpu",
        options=CatAmpEnvOptions(v6=True, num_envs=2, episode_length_s=0.02),
    )
    try:
        yield env
    finally:
        env.close()


def test_balanced_start_pairs_survive_partial_resets(step_env, monkeypatch) -> None:
    env = step_env
    scene = replace(
        env.state.manifest.scenes[0], starts=((-1.30, 0.0, 0.8), (-1.10, 0.0, 0.8))
    )
    monkeypatch.setattr(env.state, "manifest", SceneManifest((scene,)))
    monkeypatch.setattr(env.state, "balanced_starts", True)
    obs = env.reset()
    _, aux = env._query_field_and_obs(update_latch=False)
    torch.testing.assert_close(aux["goal_dist"], torch.tensor([2.6, 2.4]))
    torch.testing.assert_close(obs[:, 174], torch.full((2,), 0.45))
    env.native.reset(env_ids=torch.tensor([1]))
    again, _ = env._query_field_and_obs()
    torch.testing.assert_close(obs, again)


def test_action_scales_preserve_soft_and_torque_limits(step_env) -> None:
    assert not CatAmpEnvOptions().v6
    assert AMP_DEFAULT_ACTION_SCALE[3] == 0.25
    assert AMP_V6_ACTION_SCALE[:6] == (0.47, 0.25, 0.25, 0.49, 0.24, 0.20)
    ctrl = step_env.ctrl
    ctrl.process_action(torch.full((2, 29), 5.0))
    assert ctrl.targets[0, 3].item() == pytest.approx(2.75)
    assert (ctrl.targets <= ctrl.upper).all()
    zeros = torch.zeros(2, 29)
    tau = ctrl.compute_torques(zeros, zeros, rfi=zeros)
    assert (tau.abs() <= torch.tensor(CAT_TORQUE_LIMIT)).all()


def test_native_substep_contact_and_reset(step_env) -> None:
    env = step_env
    native = env.native
    geo = native.amp_geometry
    start = env.reset()
    roots = env.robot.data.default_root_state.clone()
    roots[:, :3] += native.scene.env_origins
    roots[:, 2] += torch.tensor([0.058, 0.020]) - geo.lowest_sole(native)
    # Place one foot pair on the top and the other against the riser, retreating.
    front = geo.measure(native, env.state.scene_ids)["foot_max"][1, 0]
    roots[1, 0] += -0.495 - (front + 1.3)
    roots[1, 7] = -1.0
    env.robot.write_root_state_to_sim(roots)
    native.sim.forward()
    obs, _, done, info = env.step(torch.zeros(2, 29))
    assert done.all()
    assert info["obstacle_collision"].tolist() == [False, True]
    assert info["amp_context"].tolist() == [4, 4]
    assert info["root_xy"][1, 0] > -1.0
    assert info["feet_clearance"][1].min() > 0.0
    # The impact has ended at 20ms. The returned policy input is a fresh frame.
    _, aux = env._query_field_and_obs(update_latch=False)
    torch.testing.assert_close(aux["goal_dist"], torch.full((2,), 2.6))
    torch.testing.assert_close(obs, start)
    assert not geo.hit.any()


def test_partial_reset_keeps_other_slot_and_terminal_frame(
    step_env, monkeypatch
) -> None:
    env = step_env
    start = env.reset()
    monkeypatch.setattr(env, "max_steps", 2)
    env.step_count[1] = 1
    roots = env.robot.data.default_root_state.clone()
    roots[:, :3] += env.native.scene.env_origins
    roots[:, 0] += torch.tensor([-1.0, -0.9])
    roots[:, 2] += 0.08
    env.robot.write_root_state_to_sim(roots)
    env.native.sim.forward()
    obs, _, done, info = env.step(torch.zeros(2, 29))
    assert done.tolist() == [False, True]
    torch.testing.assert_close(obs[1], start[1])
    _, aux = env._query_field_and_obs(update_latch=False)
    torch.testing.assert_close(aux["goal_dist"][0], torch.tensor(2.3))
    assert info["amp_s_next"][1, 58] > 0.85
    torch.testing.assert_close(env._last_amp_obs[1, 58], torch.tensor(0.8))
    assert env.step_count.tolist() == [1, 0]


def test_distant_range_does_not_trigger_crouch(step_env) -> None:
    env = step_env
    env.reset()
    roots = env.robot.data.default_root_state.clone()
    roots[:, :3] += env.native.scene.env_origins
    roots[:, 0] -= 1.3
    roots[:, 2] -= 0.05
    env.robot.write_root_state_to_sim(roots)
    env.native.sim.forward()
    # Different remaining distances along the same ray must give the same
    # goal channels outside the ramp, even at a lower root height.
    env.state.goals[:, 0] = torch.tensor([-0.3, 0.7])
    obs, aux = env._query_field_and_obs(update_latch=False)
    torch.testing.assert_close(obs[0, 170:176], obs[1, 170:176])
    torch.testing.assert_close(aux["goal_dist"], torch.tensor([1.0, 2.0]))
    env.state.goals[0, 0] = -1.1
    close, _ = env._query_field_and_obs(update_latch=False)
    torch.testing.assert_close(close[0, 174], torch.tensor(0.2))
    assert close[0, 173] < obs[0, 173]


def test_first_arrival_and_hold_are_separate(step_env) -> None:
    env = step_env
    env.reset()
    roots = env.robot.data.default_root_state.clone()
    roots[:, :3] += env.native.scene.env_origins
    roots[:, 0] += 1.3
    env.robot.write_root_state_to_sim(roots)
    env.native.sim.forward()
    _, _, _, info = env.step(torch.zeros(2, 29))
    assert info["reached_goal"].all()
    assert not info["settled_stand"].any()
    state = SimpleNamespace(
        settled_steps=torch.zeros(1, dtype=torch.long),
        stood_once=torch.zeros(1, dtype=torch.bool),
    )
    seq = [True, False, True, True, False, True, True]
    got = [bool(_advance_stand(state, torch.tensor([v]), 2)) for v in seq]
    assert got == [False, False, False, True, False, False, False]


def test_rsi_keeps_pose_and_velocities_and_places_soles(
    step_env, monkeypatch
) -> None:
    env = step_env
    quat = torch.tensor([[0.994987437, 0.0, 0.10, 0.0]]).expand(2, -1)
    vel = torch.tensor([[0.6, 0.0, 0.03]]).expand(2, -1)
    ang = torch.tensor([[0.1, 0.05, 0.0]]).expand(2, -1)

    def sample(n, *, category_weights, only_valid_rsi):
        assert n == 2 and category_weights == {"locomotion": 1.0} and only_valid_rsi
        return dict(
            joint_pos=env.ctrl.default.expand(n, -1),
            joint_vel=torch.full((n, 29), 0.2),
            root_pos_w=torch.tensor([[5.0, 0.0, 0.7]]).expand(n, -1),
            root_quat_wxyz=quat,
            root_lin_vel_w=vel,
            root_ang_vel_w=ang,
        )

    monkeypatch.setattr(
        env.state, "motion_bank", SimpleNamespace(sample_reference_states=sample)
    )
    monkeypatch.setattr(env.state, "rsi_prob", 1.0)
    env.reset()
    data = env.robot.data
    torch.testing.assert_close(data.root_link_quat_w, quat)
    torch.testing.assert_close(data.root_link_lin_vel_w, vel)
    torch.testing.assert_close(data.root_link_ang_vel_w, ang)
    torch.testing.assert_close(
        env.native.amp_geometry.lowest_sole(env.native), torch.zeros(2)
    )


def test_head_sphere_clearance_and_local_context(step_env) -> None:
    roof = SceneBox((0.0, 0.0, 1.3), (0.65, 1.0, 0.10))
    scene = replace(step_env.state.manifest.scenes[0], id="roof", boxes=(roof,))
    bar = SceneBox((0.0, 0.0, 0.05), (0.08, 1.0, 0.05))
    manifest = SceneManifest((scene, replace(scene, id="bar", boxes=(bar,))))
    ids = torch.arange(2)
    no = torch.zeros(2, dtype=torch.bool)
    geo = AmpGeometry(step_env.native, manifest, no)
    sdf, grad = _box_clearance(
        torch.tensor([[[0.0, 0.0, 1.15]]]), torch.tensor([0.06]), geo.boxes[:1]
    )
    assert sdf.item() == pytest.approx(-0.01, abs=1e-6)
    assert grad[0, 0, 2] == -1

    def advance(x, hit=no):
        center = torch.tensor([[x, 0.0], [x, 0.0]])
        aux = dict(
            heads=center,
            root_xy=center,
            head_top_z=torch.full((2,), 1.15),
            foot_min=center - 0.1,
            foot_max=center + 0.1,
            move_weight=torch.ones(2),
        )
        return geo.advance(aux, ids, hit, no, no)

    assert advance(-1.5)["amp_context"].tolist() == [0, 0]
    assert advance(-1.4)["amp_context"].tolist() == [1, 0]
    event = advance(-0.6)
    assert event["amp_context"].tolist() == [1, 2]
    assert not event["entered_roof"].any()
    assert advance(-0.4)["entered_roof"].tolist() == [True, False]
    assert not advance(0.15)["cleared_obstacle"].any()
    assert advance(0.20)["cleared_obstacle"].tolist() == [False, True]
    assert not advance(0.7)["cleared_obstacle"].any()
    assert advance(0.75)["cleared_obstacle"].tolist() == [True, False]
    assert not advance(1.0)["cleared_obstacle"].any()
    geo.reset(ids)
    advance(0.0, hit=~no)
    assert not advance(1.0)["cleared_obstacle"].any()


def test_v6_rewards_safe_motion_and_discourages_flat_crouching() -> None:
    events = dict(
        amp_context=torch.tensor([0, 1, 1, 1, 2]),
        entered_roof=torch.zeros(5),
        cleared_count=torch.tensor([0, 0, 0, 0, 1]),
        under_roof=torch.tensor([False, True, True, True, False]),
        safe_progress=torch.tensor([True, True, True, False, True]),
    )
    reward = traversal_reward(
        events,
        torch.tensor([2.0, 0.05, 0.01, 0.05, 2.0]),
        torch.full((5,), 0.60),
        torch.full((5,), 0.45),
        torch.full((5,), 0.009),
        target_progress=torch.full((5,), 0.45 * 0.02),
    )
    assert reward[0] < 0 and reward[1] > reward[2] > 0
    assert reward[1] == pytest.approx(0.25)
    assert reward[3] == 0 and reward[4] > 0
