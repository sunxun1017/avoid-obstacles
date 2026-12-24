"""Checks for AMP live metrics and playback controls."""

from pathlib import Path

import pytest

from embodied_learning.algorithms.amp_metrics import read_metrics, write_scalars


def test_partial_line_and_tensorboard_steps(tmp_path: Path) -> None:
    pytest.importorskip("tensorboard")
    from tensorboard.backend.event_processing.event_accumulator import (
        EventAccumulator,
    )
    from torch.utils.tensorboard import SummaryWriter

    log = tmp_path / "metrics.jsonl"
    log.write_text('{"iter":4,"ppo/kl":0.5}\n{"iter":5,')
    with log.open() as stream, SummaryWriter(str(tmp_path)) as writer:
        rows = list(read_metrics(stream))
        assert len(rows) == 1
        with log.open("a") as f:
            f.write('"ppo/kl":0.25}\n')
        rows.extend(read_metrics(stream))
        assert not list(read_metrics(stream))
        for row in rows:
            write_scalars(writer, row)
    data = EventAccumulator(str(tmp_path)).Reload()
    assert [(s.step, s.value) for s in data.Scalars("ppo/kl")] == [
        (4, 0.5),
        (5, 0.25),
    ]


def test_checkpoint_order_and_live_updates(tmp_path: Path, monkeypatch) -> None:
    pytest.importorskip("mjlab")
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]))
    from tools.experiments.play_amp_viser import checkpoints

    (tmp_path / "model_1500.tmp").touch()
    with pytest.raises(FileNotFoundError):
        checkpoints(tmp_path)
    for name in ("model_950.pt", "model_1000.pt", "latest.pt"):
        (tmp_path / name).touch()
    assert checkpoints(tmp_path) == ["model_950.pt", "model_1000.pt", "latest.pt"]


def test_playback_uses_amp_observations(monkeypatch) -> None:
    pytest.importorskip("mjlab")
    from unittest.mock import Mock

    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]))
    from tools.experiments.play_amp_viser import AmpPlayback

    env = Mock()
    env.reset.return_value = "start"
    env.step.return_value = ("next", 0, False, {})
    playback = AmpPlayback(env)
    assert playback.unwrapped is env.native
    assert playback.get_observations() == "start"
    playback.step("action")
    assert playback.get_observations() == "next"
    playback.reset()
    assert playback.get_observations() == "start"
