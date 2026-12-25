"""Merge the two audited v6 train banks into a single scene-aligned bank."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from embodied_learning.data.amp_guidance import GuidedBank
from embodied_learning.data.field_scenes import load_scene_manifest
from tools.experiments.train_amp_traversal import build_phase2_manifest


def merge_guided_banks(source: Path, output: Path) -> dict:
    """Keep one copy per training scene and preserve full episode histories."""
    path = output / "all.npz"
    audit = output / "all_audit.json"
    if path.exists() or audit.exists():
        raise FileExistsError(f"Use a fresh output directory: {output}")
    manifest = load_scene_manifest(
        build_phase2_manifest(output / "all.json", "train", "all", v6=True)
    )
    blocks = {}
    records = {}
    sources = {}
    settings = None
    for key in ("hurdle_step", "roof"):
        layout = load_scene_manifest(source / f"{key}.json")
        bank = GuidedBank(source / f"{key}.npz", layout, "cpu")
        report = json.loads((source / f"{key}_audit.json").read_text())
        if settings is None:
            settings = report["settings"]
        if report["specialist"] != key or report["settings"] != settings:
            raise ValueError("Incompatible control bank settings or task.")
        sources[key] = {"identity": layout.identity, "sha256": bank.digest}
        # The collector writes four accepted variants per training layout.
        names = [f"{s.id}_{v}" for s in layout.scenes for v in range(4)]
        if (
            report["accepted"] != len(names)
            or [row["name"] for row in report["audit"]] != names
            or not all(row["accepted"] for row in report["audit"])
        ):
            raise ValueError("Expected four audited routes per training scene.")
        for sid, scene in enumerate(layout.scenes):
            mask = bank.scene.numpy() == sid
            block = {
                k: getattr(bank, k).numpy()[mask]
                for k in ("frames", "step", "goal", "phase")
            }
            starts = block["step"] == 0
            if not np.array_equal(block["goal"][starts], [0, 0, 1, 1]):
                raise ValueError(f"Missing or reordered routes for {scene.id}.")
            rows = report["audit"][4 * sid : 4 * sid + 4]
            if scene in blocks:
                if (
                    scene.boxes
                    or records[scene] != rows
                    or any(
                        not np.array_equal(x, blocks[scene][k])
                        for k, x in block.items()
                    )
                ):
                    raise ValueError(f"Inconsistent duplicate scene: {scene.id}")
                continue
            blocks[scene], records[scene] = block, rows

    # FieldScene equality includes geometry, starts and goals, not just the ID.
    if set(blocks) != set(manifest.scenes):
        raise ValueError("Source scenes do not match the joint training layout.")
    ordered = [blocks[s] for s in manifest.scenes]
    data = {k: np.concatenate([b[k] for b in ordered]) for k in ordered[0]}
    data["scene"] = np.repeat(
        np.arange(len(ordered)), [len(b["step"]) for b in ordered]
    )
    routes = [r for s in manifest.scenes for r in records[s]]
    with path.open("xb") as stream:
        np.savez_compressed(stream, identity=manifest.identity, **data)
    info = dict(
        settings=settings,
        specialist="all",
        identity=manifest.identity,
        split="train",
        sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
        count=len(data["step"]),
        accepted=len(routes),
        sources=sources,
        audit=routes,
    )
    audit.write_text(json.dumps(info, indent=2) + "\n")
    GuidedBank(path, manifest, "cpu").build_stand_pools()
    return info


def main() -> None:
    """Build a combined v6 bank without running new demonstrations."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=Path("data/amp/g1_guided_v6"))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    info = merge_guided_banks(args.source, args.output)
    print(json.dumps({k: v for k, v in info.items() if k != "audit"}, indent=2))


if __name__ == "__main__":
    main()
