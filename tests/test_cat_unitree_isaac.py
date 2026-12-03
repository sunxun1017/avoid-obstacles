"""Verify the Unitree Isaac Lab deployment history and motor mapping."""

from types import SimpleNamespace

import torch

from embodied_learning.policies.cat_unitree_isaac import (
    IsaacLabG1Stand,
    IsaacLabVelocityHistory,
    native_joint_values,
)


def test_history_is_term_major_and_resets_each_slot_independently():
    history = IsaacLabVelocityHistory(2, "cpu")
    reset = torch.tensor([True, True])
    first = torch.arange(96, dtype=torch.float32)[None].expand(2, -1)
    widths = (3, 3, 3, 29, 29, 29)

    def expected(frames):
        return torch.cat(
            [part.flatten(1) for part in frames.split(widths, dim=-1)], dim=-1
        )

    torch.testing.assert_close(
        history.push(first, reset), expected(first[:, None].expand(-1, 5, -1))
    )
    second = first + 100
    actual = history.push(second, torch.tensor([False, True]))
    chronological = torch.stack((first, first, first, first, second), dim=1)
    chronological[1] = second[1]
    torch.testing.assert_close(actual, expected(chronological))


def test_policy_to_native_motor_mapping_round_trips_last_applied_action():
    indexes = torch.arange(28, -1, -1)
    values = torch.arange(58, dtype=torch.float32).reshape(2, 29)
    native = native_joint_values(values, indexes)
    torch.testing.assert_close(native[:, indexes], values)


def test_velocity_commands_reach_official_history_at_reset_and_afterward():
    actor = IsaacLabG1Stand.__new__(IsaacLabG1Stand)
    actor.native = SimpleNamespace(
        episode_length_buf=torch.zeros(1, dtype=torch.long)
    )
    actor.control = SimpleNamespace(indices=torch.arange(29))
    actor.robot = SimpleNamespace(
        data=SimpleNamespace(
            joint_pos=torch.zeros(1, 29),
            joint_vel=torch.zeros(1, 29),
            root_link_ang_vel_b=torch.zeros(1, 3),
            projected_gravity_b=torch.tensor([[0.0, 0.0, -1.0]]),
        )
    )
    actor.default = actor.offset = torch.zeros(29)
    actor.scale = torch.full((29,), 0.25)
    actor.indexes = torch.arange(29)
    actor.history = IsaacLabVelocityHistory(1, "cpu")
    actor.observation_scale = torch.ones(96)
    actor.last_action = torch.ones(1, 29)
    actor.pending_target = torch.zeros(1, 29)
    actor.input_name = "obs"
    inputs = []

    def infer(_outputs, feed):
        inputs.append(torch.from_numpy(feed["obs"].copy()))
        return [torch.full((1, 29), 0.5).numpy()]

    actor.session = SimpleNamespace(run=infer)
    command = torch.tensor([[0.45, -0.18, 0.1]])
    actor.predict_velocity(command)
    actor.native.episode_length_buf.fill_(1)
    zero = torch.zeros_like(command)
    actor.predict_velocity(zero)
    torch.testing.assert_close(inputs[0][:, 30:45], command.repeat(1, 5))
    torch.testing.assert_close(
        inputs[1][:, 30:45], torch.cat((command.repeat(1, 4), zero), 1)
    )
    torch.testing.assert_close(actor.pending_target, torch.full((1, 29), 0.125))
