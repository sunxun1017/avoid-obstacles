"""Serve existing and growing AMP metrics logs without restarting training."""

from __future__ import annotations

import argparse
import signal
import sys
import tempfile
import time
from contextlib import ExitStack
from pathlib import Path

from tensorboard import program
from torch.utils.tensorboard import SummaryWriter

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

from embodied_learning.algorithms.amp_metrics import (  # noqa: E402
    read_metrics,
    replay_history,
    write_scalars,
)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", type=Path, nargs="+")
    parser.add_argument("--port", type=int, default=16066)
    args = parser.parse_args()
    signal.signal(signal.SIGHUP, signal.default_int_handler)
    signal.signal(signal.SIGTERM, signal.default_int_handler)
    with ExitStack() as stack:
        # Rebuild from the canonical JSONL on each start, without duplicate events.
        logdir = stack.enter_context(tempfile.TemporaryDirectory(prefix="amp-tb-"))
        sources = []
        for i, run in enumerate(args.runs):
            metrics = run / "train" / "metrics.jsonl"
            stream = stack.enter_context(metrics.open(encoding="utf-8"))
            writer = stack.enter_context(
                SummaryWriter(f"{logdir}/{i + 1}-{run.name}", flush_secs=5)
            )
            replay_history(writer, stream, metrics.stat().st_mtime)
            sources.append((stream, writer))

        board = program.TensorBoard()
        board.configure(
            argv=[
                "tensorboard",
                "--host",
                "127.0.0.1",
                "--port",
                str(args.port),
                "--logdir",
                logdir,
                "--reload_interval",
                "5",
                "--load_fast=false",
            ]
        )
        print(board.launch(), flush=True)
        while True:
            for stream, writer in sources:
                for row in read_metrics(stream):
                    write_scalars(writer, row)
                writer.flush()
            time.sleep(3)


if __name__ == "__main__":
    main()
