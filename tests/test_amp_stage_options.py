"""Stage training entry and sole kinematics checks."""

import argparse

import pytest
import torch

from embodied_learning.simulators.mjlab.amp_geometry import sole_tangent_speed
from tools.experiments.train_amp_traversal import _stage_settings


def _settings(
    staged=None,
    refined=None,
    weight=None,
    *,
    narrow=None,
    anti_drag=None,
    augment=None,
    resume=False,
    grouped=True,
):
    args = argparse.Namespace(
        stage_sampling=staged,
        refined_rewards=refined,
        narrow_hurdle=narrow,
        anti_drag=anti_drag,
        mirror_augment=augment,
        mirror_weight=weight,
        resume=resume,
    )
    meta = (
        dict(
            env_options=dict(
                stage_sampling=True,
                refined_rewards=False,
                narrow_hurdle=True,
                anti_drag=True,
            ),
            saved_mirror_weight=0.20,
            saved_mirror_augment=True,
        )
        if resume
        else {}
    )
    return _stage_settings(args, meta, grouped, argparse.ArgumentParser())


def test_stage_options_are_opt_in_and_recovered() -> None:
    assert _settings() == (False, False, False, False, False, 0.0)
    assert _settings(True) == (True, False, False, False, False, 0.05)
    assert _settings(True, True) == (True, True, False, False, False, 0.05)
    assert _settings(True, narrow=True, anti_drag=True, augment=True) == (
        True,
        False,
        True,
        True,
        True,
        0.20,
    )
    assert _settings(True, augment=True, weight=0.0) == (
        True,
        False,
        False,
        False,
        True,
        0.0,
    )
    assert _settings(resume=True) == (True, False, True, True, True, 0.20)


@pytest.mark.parametrize(
    "kwargs",
    [
        dict(staged=True, grouped=False),
        dict(refined=True),
        dict(narrow=True),
        dict(anti_drag=True),
        dict(augment=True),
        dict(weight=0.05),
        dict(staged=True, weight=float("nan")),
        dict(staged=True, weight=-0.1),
        dict(staged=True, weight=0.0),
        dict(staged=True, refined=True, narrow=True),
        dict(staged=True, refined=True, anti_drag=True),
        dict(resume=True, refined=True),
        dict(resume=True, narrow=False),
        dict(resume=True, anti_drag=False),
        dict(resume=True, augment=False),
        dict(resume=True, staged=False),
        dict(resume=True, weight=0.1),
    ],
)
def test_invalid_training_mode(kwargs: dict) -> None:
    with pytest.raises(SystemExit):
        _settings(**kwargs)


def test_lowest_material_point_rolls_without_slipping() -> None:
    # Two feet with different directions of their lowest capsule endpoints.
    centers = torch.zeros((2, 14, 3))
    centers[..., 2] = 0.05
    offsets = torch.zeros_like(centers)
    offsets[:, 2, 2] = 0.03
    offsets[:, 12, 2] = -0.03
    radius = torch.full((14,), 0.02)
    pos = torch.zeros((2, 2, 3))
    pos[..., 2] = 0.1
    vel = torch.zeros((2, 2, 6))
    vel[:, :, 4] = 2.0
    vel[:, :, 0] = 0.2
    vel[1, 1, 1] = 0.35
    speed = sole_tangent_speed(centers, offsets, radius, pos, vel)
    torch.testing.assert_close(speed, torch.tensor([[0.0, 0.0], [0.0, 0.35]]))
