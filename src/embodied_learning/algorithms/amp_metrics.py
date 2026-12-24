"""TensorBoard scalar logging shared by live AMP training and JSONL replay."""

from __future__ import annotations

import json
from collections.abc import Iterator
from typing import TYPE_CHECKING, TextIO

if TYPE_CHECKING:
    from torch.utils.tensorboard import SummaryWriter


def write_scalars(writer: SummaryWriter, metrics: dict[str, float]) -> None:
    """Use the original training iteration as the step, including on resume."""
    for tag, value in metrics.items():
        if tag != "iter":
            writer.add_scalar(tag, value, global_step=int(metrics["iter"]))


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
