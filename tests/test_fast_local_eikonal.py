import torch

from embodied_learning.perception.fast_local_eikonal import (
    FastLocalEikonalConfig,
    FastLocalEikonalField,
    SlamDriftConfig,
    SlamDriftInjector,
    project_goal_into_local_grid,
)
from embodied_learning.perception.occupancy import OccupancyMapper
from embodied_learning.perception.rays import RayMeasurements


def test_project_goal_into_local_grid_modes() -> None:
    occ = torch.zeros(15, 15, 25, dtype=torch.bool)
    origin = (-0.28, -0.28, 0.0)
    vs = 0.04
    robot = (0.0, 0.0, 0.4)

    inside = project_goal_into_local_grid(
        occ,
        origin=origin,
        voxel_size=vs,
        robot_xyz=robot,
        goal_xyz=(0.12, 0.04, 0.5),
        margin_cells=3,
    )
    assert inside == (0.12, 0.04, 0.5)

    far = project_goal_into_local_grid(
        occ,
        origin=origin,
        voxel_size=vs,
        robot_xyz=robot,
        goal_xyz=(2.0, 0.0, 0.5),
        margin_cells=3,
    )
    max_x = origin[0] + (15 - 1 - 3) * vs
    assert abs(far[0] - max_x) < 1e-6 and abs(far[1]) < 1e-6

    occ[11, 7, 10:15] = True
    snapped = project_goal_into_local_grid(
        occ,
        origin=origin,
        voxel_size=vs,
        robot_xyz=robot,
        goal_xyz=(2.0, 0.0, 0.48),
        margin_cells=3,
    )
    ix = round((snapped[0] - origin[0]) / vs)
    iy = round((snapped[1] - origin[1]) / vs)
    iz = round((snapped[2] - origin[2]) / vs)
    assert not occ[ix, iy, iz]


def test_fast_local_eikonal_rolling_window_cadence_and_reset() -> None:
    mapper = OccupancyMapper(
        num_envs=2,
        shape=(35, 35, 25),
        voxel_size=0.04,
        origin=(-0.4, -0.4, 0.0),
    )
    field = FastLocalEikonalField(
        mapper,
        config=FastLocalEikonalConfig(
            local_xy_cells=15,
            update_period=0.1,
            max_age=0.3,
            field_backend="source",
            preprocess=True,
            foot_radius_m=0.30,
        ),
    )
    origins = torch.tensor([[[0.12, 0.12, 0.40]], [[0.12, 0.12, 0.40]]])
    ends = origins.clone()
    ends[..., 0] = 0.48
    mask = torch.ones(2, 1, dtype=torch.bool)
    rays = RayMeasurements(origins, ends, mask, mask)
    goals = torch.tensor([[1.5, 0.12, 0.5], [1.5, 0.12, 0.5]])
    robot_pos = torch.tensor([[0.12, 0.12, 0.40], [0.12, 0.12, 0.40]])

    due0 = field.update(rays, goals, robot_pos, timestamp=0.0)
    assert due0.all() and field.versions.tolist() == [1, 1]
    assert field._fields[0] is not None
    assert field._fields[0].sdf.shape == (15, 15, 25)
    assert field._fields[0].origin[2] == 0.0

    due_skip = field.update(rays, goals, robot_pos, timestamp=0.02)
    assert not due_skip.any() and field.versions.tolist() == [1, 1]

    due_next = field.update(
        rays, goals, robot_pos + torch.tensor([[0.20, 0.0, 0.0]]), timestamp=0.1
    )
    assert due_next.all() and field.versions.tolist() == [2, 2]

    query_pts = torch.tensor([[[0.30, 0.12, 0.40]], [[0.30, 0.12, 0.40]]])
    res = field.query(query_pts, timestamp=0.12)
    assert res.sample.guidance_valid.all()
    assert torch.isfinite(res.sample.sdf).all()
    assert torch.isfinite(res.sample.guidance).all()

    field.reset(torch.tensor([0], dtype=torch.long))
    assert field.versions.tolist() == [0, 2]
    assert field._fields[0] is None and field._fields[1] is not None


def test_slam_drift_injector_consistency_and_reset() -> None:
    rays = RayMeasurements(
        origins=torch.zeros(2, 4, 3),
        endpoints=torch.ones(2, 4, 3),
        valid_mask=torch.ones(2, 4, dtype=torch.bool),
        hit_mask=torch.ones(2, 4, dtype=torch.bool),
    )
    robot_xy = torch.tensor([[0.5, 0.5], [0.5, 0.5]])
    true_delta = torch.tensor([[0.02, 0.0, 0.0, 1.0], [0.02, 0.0, 0.0, 1.0]])

    zero_inj = SlamDriftInjector(2, "cpu", SlamDriftConfig(0.0, 0.0, seed=1))
    zero_inj.step(robot_xy)
    zero_inj.step(robot_xy + 0.5)
    assert zero_inj.corrupt_rays(rays, robot_pos_xy=robot_xy) is rays
    assert zero_inj.corrupt_step_delta(true_delta) is true_delta

    drift_inj = SlamDriftInjector(2, "cpu", SlamDriftConfig(0.06, 2.0, seed=42))
    drift_inj.step(robot_xy)
    pos_off, yaw_off = drift_inj.step(robot_xy + 1.0)
    assert pos_off.norm(dim=-1).gt(0).all()
    assert yaw_off.abs().gt(0).all()

    corrupted_rays = drift_inj.corrupt_rays(rays, robot_pos_xy=robot_xy)
    assert not torch.allclose(corrupted_rays.endpoints, rays.endpoints)
    assert torch.allclose(corrupted_rays.endpoints[..., 2], rays.endpoints[..., 2])

    corrupted_delta = drift_inj.corrupt_step_delta(true_delta)
    assert not torch.allclose(corrupted_delta, true_delta)

    slot1_off = drift_inj.pos_offset_xy[1].clone()
    drift_inj.reset(torch.tensor([0], dtype=torch.long))
    assert (drift_inj.pos_offset_xy[0] == 0.0).all()
    assert torch.allclose(drift_inj.pos_offset_xy[1], slot1_off)
