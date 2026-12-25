"""Compare joint AMP field lookup to individual voxel queries without tolerances."""

from dataclasses import replace

import pytest
import torch

from embodied_learning.perception.voxel_field import VoxelPotentialField
from embodied_learning.simulators.mjlab.amp_fields import BatchedAmpFields
from embodied_learning.tasks.field_assets import FieldBank


def _banks(dtype):
    rng = torch.Generator().manual_seed(44)
    shape = (5, 7, 9)

    def field():
        sdf = torch.randn(shape, dtype=dtype, generator=rng)
        sdf[0, 0, 0] = torch.inf
        known = torch.ones(shape, dtype=torch.bool)
        known[2, 3, 4] = False
        occupied = torch.zeros_like(known)
        occupied[0, 0, 0] = True
        reachable = known & ~occupied
        reachable[3, 1, 2] = False
        gradient = torch.randn((*shape, 3), dtype=dtype, generator=rng)
        return VoxelPotentialField(
            sdf,
            torch.zeros_like(sdf),
            gradient,
            gradient,
            gradient * 0.2,
            known,
            reachable,
            occupied,
            (-1.0, -0.25, 0.0),
            0.05,
        )

    fields = tuple(tuple(field() for _ in range(2)) for _ in range(3))
    bank = FieldBank(fields, "joint", ("flat", "roof", "hurdle"))
    feet = tuple(
        tuple(replace(f, guidance=-f.guidance) for f in goals) for goals in fields
    )
    return bank, replace(bank, fields=feet)


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_joint_amp_fields_match_reference(dtype):
    bank, feet = _banks(dtype)
    fast = BatchedAmpFields(bank, feet)
    rng = torch.Generator().manual_seed(42)
    scenes = torch.randint(3, (97,), generator=rng)
    goals = torch.randint(2, (97,), generator=rng)
    coords = torch.rand((97, 11, 3), dtype=dtype, generator=rng) * fast.maximum
    coords[0] = torch.tensor(
        [
            [0, 0, 0],
            [4, 6, 8],
            [2, 3, 4],
            [0.25, 0.25, 0.25],
            [1, 1, 1],
            [3, 1, 2],
            [-0.25, 2, 1],
            [4.1, 1, 2],
            [float("nan"), 1, 1],
            [torch.inf, 0, 1],
            [1, -torch.inf, 2],
        ],
        dtype=dtype,
    )
    positions = coords * fast.spacing + fast.origin
    positions[1, 0] = fast.origin
    positions[1, 0, 0] -= torch.finfo(dtype).eps
    positions[1, 1] = fast.origin + fast.spacing * fast.maximum
    positions[1, 1, 0] += torch.finfo(dtype).eps
    sample = bank.sample(positions, scenes, goals)
    guide = sample.guidance.clone()
    guide[:, 3:5] = feet.sample(positions[:, 3:5], scenes, goals).guidance
    sdf, grad, gf = fast.sample(positions, scenes, goals)
    assert torch.equal(sdf, sample.sdf)
    assert torch.equal(grad, sample.sdf_gradient)
    assert torch.equal(gf, guide)
    assert torch.isposinf(sdf[0, 0]) and torch.isposinf(sdf[0, 3])
    assert torch.count_nonzero(sdf[0, 6:]) == 0


def test_joint_amp_fields_reject_mismatches():
    bank, feet = _banks(torch.float32)
    with pytest.raises(ValueError, match="aligned"):
        BatchedAmpFields(bank, replace(feet, identity="wrong"))
    with pytest.raises(ValueError, match="common voxel"):
        changed = replace(feet.fields[0][0], voxel_size=1)
        BatchedAmpFields(
            bank, replace(feet, fields=((changed, changed), *feet.fields[1:]))
        )
    fast = BatchedAmpFields(bank, feet)
    with pytest.raises(ValueError, match="outside"):
        fast.sample(torch.zeros(1, 11, 3), torch.tensor([0]), torch.tensor([2]))


def test_only_near_ground_feet_are_projected_on_ground_grids() -> None:
    from embodied_learning.simulators.mjlab.amp_fields import project_foot_sites

    p = torch.full((5, 11, 3), -0.002)
    p[:, 3:5, 2] = torch.tensor(
        [
            [-0.01, -0.0001],
            [-0.002, -0.002],
            [-0.011, float("-inf")],
            [float("nan"), 0.0],
            [0.1, float("inf")],
        ]
    )
    old = p.clone()
    expected = p.clone()
    expected[0, 3:5, 2] = 0.0
    actual = project_foot_sites(p, torch.tensor([True, False, True, True, True]))
    torch.testing.assert_close(actual, expected, equal_nan=True, rtol=0, atol=0)
    torch.testing.assert_close(p, old, equal_nan=True, rtol=0, atol=0)
