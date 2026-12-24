"""TensorBoard scalar logging shared by live AMP training and JSONL replay."""

from __future__ import annotations

import json
from collections.abc import Iterator
from typing import TYPE_CHECKING, TextIO

if TYPE_CHECKING:
    from torch.utils.tensorboard import SummaryWriter


def write_scalars(
    writer: SummaryWriter,
    metrics: dict[str, float],
    *,
    walltime: float | None = None,
) -> None:
    """Use the original training iteration as the step, including on resume."""
    for tag, value in metrics.items():
        if tag != "iter":
            writer.add_scalar(
                tag, value, global_step=int(metrics["iter"]), walltime=walltime
            )


def read_metrics(stream: TextIO) -> Iterator[dict[str, float]]:
    """Read complete log records, leaving a partial last line for the next poll."""
    while True:
        offset = stream.tell()
        line = stream.readline()
        if not line.endswith("\n"):
            stream.seek(offset)
            return
        if line.strip():
            yield json.loads(line)


def replay_history(writer: SummaryWriter, stream: TextIO, modified: float) -> None:
    """Approximate timestamps from the last write and each segment's elapsed time."""
    history = list(read_metrics(stream))
    times = []
    elapsed = previous = 0.0
    for row in history:
        current = row["elapsed_s"]
        # A resume resets the elapsed timer but retains iteration numbers.
        elapsed += current - previous if current >= previous else current
        previous = current
        times.append(elapsed)
    for row, offset in zip(history, times, strict=True):
        write_scalars(writer, row, walltime=modified - elapsed + offset)
    writer.flush()
