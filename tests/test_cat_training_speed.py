import torch

from embodied_learning.tasks.cat_training_speed import CatTrainingSpeed


def test_speed_targets_are_seeded_independent_and_slew_limited():
    profile = CatTrainingSpeed(8, "cpu", seed=42, dt=0.02)
    replay = CatTrainingSpeed(8, "cpu", seed=42, dt=0.02)
    command = torch.tensor([[1.0, 0.3, 0.4, 0.1]]).repeat(8, 1)
    initial = torch.ones(8, dtype=torch.bool)
    invalid = torch.zeros_like(initial)
    previous = command[:, 1:3].norm(dim=1)
    speeds = []
    for tick in range(200):
        result = profile.apply(command, initial & (tick == 0), invalid, advance=True)
        expected = replay.apply(
            command, initial & (tick == 0), invalid, advance=True
        )
        torch.testing.assert_close(result, expected)
        torch.testing.assert_close(result[:, [0, 3]], command[:, [0, 3]])
        speed = result[:, 1:3].norm(dim=1)
        torch.testing.assert_close(
            result[:, 1:3], command[:, 1:3] * (speed / 0.5)[:, None]
        )
        assert ((speed - previous).abs() <= 0.004001).all()
        speeds.append(speed)
        previous = speed
    speeds = torch.stack(speeds)
    assert speeds.min() >= 0.275 - 1e-6
    assert speeds.max() <= 0.575 + 1e-6
    assert speeds.min() < 0.36
    assert speeds[-1].std() > 0.02


def test_same_tick_partial_reset_and_stop_preserve_other_slots():
    profile = CatTrainingSpeed(3, "cpu", seed=123, dt=0.02)
    command = torch.tensor([[1.0, 0.5, 0.0, 0.0]]).repeat(3, 1)
    idle = torch.zeros(3, dtype=torch.bool)
    profile.apply(command, ~idle, idle, advance=True)
    for _ in range(60):
        previous = profile.apply(command, idle, idle, advance=True)
    reset = torch.tensor([True, False, False])
    refreshed = profile.apply(command, reset, idle, advance=False)
    torch.testing.assert_close(refreshed[0], command[0])
    torch.testing.assert_close(refreshed[1:], previous[1:])
    command[0, 1:3] = 0.0
    invalid = torch.tensor([False, True, False])
    result = profile.apply(command, idle, invalid, advance=True)
    assert not result[:2, 1:3].any()
    command[0, 1] = 0.5
    result = profile.apply(command, idle, idle, advance=True)
    torch.testing.assert_close(result[0, 1], torch.tensor(0.004))


def test_reward_and_both_policy_observations_use_the_same_varied_command():
    from test_cat_review_regressions import task_case

    state, controller, payload, _ = task_case()
    state.training_speed = CatTrainingSpeed(16, "cpu", seed=123, dt=state.gait.dt)
    for tick in range(10):
        state.refresh(payload, controller, torch.full((16,), tick), tick)
        obs = state.observations()
        command = payload["reward_inputs"].cmd_vel
        torch.testing.assert_close(obs["actor"][:, 77:79], command[:, :2])
        torch.testing.assert_close(obs["critic"][:, 77:80], command)
    assert (command[:, :2].norm(dim=-1) > 0).any()
