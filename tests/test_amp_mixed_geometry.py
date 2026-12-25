"""Verify local entry, clearance and support for mixed traversal routes."""

from types import SimpleNamespace

import numpy as np
import torch

from embodied_learning.data.field_scenes import FieldScene, SceneBox, SceneManifest
from embodied_learning.simulators.mjlab.amp_geometry import AmpGeometry
from embodied_learning.tasks.amp_guided_reward import GuidedProgress


def _roof(x: float) -> SceneBox:
    return SceneBox((x, 0.0, 1.30), (0.30, 1.0, 0.10))


def _bar(x: float) -> SceneBox:
    return SceneBox((x, 0.0, 0.05), (0.08, 1.0, 0.05))


def _geometry(*routes: tuple[SceneBox, ...]) -> AmpGeometry:
    # Inputs to advance() below are exact extents, so only the head radius matters.
    model = SimpleNamespace(
        geom=lambda name: SimpleNamespace(id=0),
        geom_size=np.array([[0.06, 0.0]]),
    )
    env = SimpleNamespace(num_envs=len(routes), sim=SimpleNamespace(mj_model=model))
    manifest = SceneManifest(
        tuple(
            FieldScene(
                f"route_{i}",
                (-3.0, -1.5, 0.0),
                (61, 31, 21),
                0.1,
                boxes,
                ((-2.5, 0.0, 0.8),),
                ((2.5, 0.0, 0.8),),
            )
            for i, boxes in enumerate(routes)
        )
    )
    return AmpGeometry(env, manifest, torch.zeros(len(routes), dtype=torch.bool))


def _advance(geo: AmpGeometry, *positions: float) -> dict[str, torch.Tensor]:
    x = torch.tensor(positions)
    xy = torch.stack((x, torch.zeros_like(x)), dim=1)
    no = torch.zeros_like(x, dtype=torch.bool)
    aux = dict(
        heads=xy,
        head_top_z=torch.full_like(x, 1.15),
        root_xy=xy,
        foot_min=xy - 0.10,
        foot_max=xy + 0.10,
        move_weight=torch.ones_like(x),
    )
    return geo.advance(aux, torch.arange(len(x)), no, no, no)


def _guided(
    geo: AmpGeometry,
    p: GuidedProgress,
    x: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    n = len(geo.boxes)
    aux = dict(
        foot_bounds=torch.tensor([[[x - 0.1, x + 0.1, 0.0]] * 2] * n),
        root_xy=torch.tensor([[x, 0.0]] * n),
        pelvis_z=torch.full((n,), 0.8),
        goal_dist=torch.ones(n),
        target_speed=torch.ones(n),
    )
    terms = {
        key: torch.ones(n)
        for key in ("field_vel_track", "heading_align", "sdf_barrier")
    }
    reward, _, events = p.guided(
        geo.boxes,
        aux,
        _advance(geo, *([x] * n)),
        geo.cleared,
        torch.zeros(n),
        torch.zeros(n, 3),
        torch.zeros(n, 3),
        torch.ones(n, 2, dtype=torch.bool),
        terms,
        torch.zeros(n),
        torch.zeros(n),
        torch.zeros(n, dtype=torch.bool),
    )
    return reward, events["roof_recovery"]


def test_each_roof_requires_its_own_entry_and_selective_reset() -> None:
    route = (_roof(-1.5), _bar(0.0), _roof(1.5))
    geo = _geometry(route, route)
    assert _advance(geo, -1.5, -1.5)["entered_roof"].all()
    assert not _advance(geo, -1.5, -1.5)["entered_roof"].any()
    assert _advance(geo, -1.1, -1.1)["cleared_first_obstacle"].all()
    assert _advance(geo, 0.2, 0.2)["cleared_count"].tolist() == [1, 1]
    # The first slot skips the entire second roof without ever going under it.
    step = _advance(geo, 1.95, 1.5)
    assert step["entered_roof"].tolist() == [False, True]
    assert not step["cleared_obstacle"].any()
    assert geo.cleared.tolist() == [[True, True, False]] * 2
    geo.reset(torch.tensor([0]))
    step = _advance(geo, -1.5, 1.95)
    assert step["entered_roof"].tolist() == [True, False]
    assert step["cleared_obstacle"].tolist() == [False, True]
    assert not _advance(geo, -1.5, 1.95)["cleared_count"].any()


def test_only_a_roof_clearance_gets_the_reduced_exit_bonus() -> None:
    geo = _geometry((_bar(-1.5), _roof(0.0)), (_roof(-1.5), _bar(0.0)))
    p = GuidedProgress(2, 2, torch.device("cpu"))
    _advance(geo, -1.5, -1.5)
    reward, _ = _guided(geo, p, -1.1)
    # Bar: leading foot, two supported landings and full clearance.
    # Roof: reduced head-only credit, followed by a separate recovery.
    torch.testing.assert_close(reward, torch.tensor([0.8 + 2 * 1.2 + 1.5, -1.25]))
    assert not _guided(geo, p, -1.1)[0].any()


def test_each_stable_exit_pays_once_without_banking_missed_recoveries() -> None:
    geo = _geometry(
        (_roof(-1.5), _roof(0.0)),
    )
    p = GuidedProgress(1, 2, torch.device("cpu"))
    for frames in (14, 15):
        geo.reset(torch.tensor([0]))
        p.reset(torch.tensor([0]), torch.tensor([4.0]))
        _advance(geo, -1.5)
        first = sum(_guided(geo, p, -1.0)[1].item() for _ in range(frames))
        assert first == int(frames == 15)
        assert not _guided(geo, p, 0.0)[1].item()
        second = sum(_guided(geo, p, 0.5)[1].item() for _ in range(20))
        assert second == 1


def test_reference_after_first_roof_does_not_seed_the_next_roof() -> None:
    geo = _geometry(
        (_roof(-1.5), _bar(0.0), _roof(1.5)),
    )
    p = GuidedProgress(1, 3, torch.device("cpu"))
    p.seed(
        torch.tensor([0]),
        geo.boxes,
        torch.tensor([[[0.2, 0.4, 0.0]] * 2]),
        torch.tensor([0.24]),
        geo.entered,
        geo.cleared,
    )
    assert geo.cleared.tolist() == [[True, True, False]]
    assert not _guided(geo, p, 0.3)[0].any()
    assert _advance(geo, 1.5)["entered_roof"].item()
    assert _advance(geo, 1.95)["cleared_obstacle"].item()
