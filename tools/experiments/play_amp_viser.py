"""Run a deterministic AMP policy in MJLab's interactive Viser viewer."""

from __future__ import annotations

import argparse
import json
import re
import sys
import time
from dataclasses import asdict
from pathlib import Path

import torch
import viser
from mjlab.viewer.viser.viewer import CheckpointManager, ViserPlayViewer

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

from embodied_learning.algorithms.amp_ppo import load_amp_policy  # noqa: E402
from embodied_learning.data.field_scenes import load_scene_manifest  # noqa: E402
from embodied_learning.simulators.mjlab.cat_amp_env import (  # noqa: E402
    CatAmpEnv,
    CatAmpEnvOptions,
)
from embodied_learning.tasks.amp_evaluation import (  # noqa: E402
    checkpoint_v6,
    traversal_timing,
)
from embodied_learning.tasks.field_assets import load_field_cache  # noqa: E402


def checkpoints(folder: Path) -> list[str]:
    """Return completed snapshots, with the newest usable file last."""
    steps = sorted(
        (int(m[1]), p.name)
        for p in folder.glob("model_*.pt")
        if (m := re.fullmatch(r"model_(\d+)\.pt", p.name))
    )
    names = [name for _, name in steps]
    final = folder / "latest.pt"
    if final.is_file() and (
        not names
        or final.stat().st_mtime_ns >= (folder / names[-1]).stat().st_mtime_ns
    ):
        names.append(final.name)
    if not names:
        raise FileNotFoundError(f"No completed AMP checkpoint in {folder}")
    return names


class AmpPlayback:
    """Expose the AMP observation stream and the underlying MJLab simulator."""

    def __init__(self, env: CatAmpEnv) -> None:
        self.env = env
        self.unwrapped = env.native
        self.cfg = env.native.cfg
        self.device = env.device
        self.num_envs = env.num_envs
        self.reset()

    def reset(self) -> torch.Tensor:
        self.obs = self.env.reset()
        return self.obs

    def get_observations(self) -> torch.Tensor:
        return self.obs

    def step(self, actions: torch.Tensor) -> tuple:
        result = self.env.step(actions)
        self.obs = result[0]
        return result

    def close(self) -> None:
        self.env.close()


class AmpViewer(ViserPlayViewer):
    """Apply scene changes on the simulation thread and idle without clients."""

    def setup(self) -> None:
        state = self.env.env.state
        self.names = [s.id for s in state.manifest.scenes]
        self.selector = self._server.gui.add_dropdown(
            "AMP scene",
            options=self.names,
            initial_value=self.names[state.allowed[0]],
        )
        super().setup()
        print("AMP viewer ready", flush=True)

    def tick(self) -> bool:
        if not self._server.get_clients():
            time.sleep(0.1)
            self._last_tick_time = time.perf_counter()
            return False
        state = self.env.env.state
        selected = self.names.index(self.selector.value)
        if state.allowed != (selected,):
            state.allowed = (selected,)
            self.request_reset()
            print(f"Scene: {self.names[selected]}", flush=True)
        return super().tick()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "run", type=Path, help="Directory containing train_scenes.json"
    )
    parser.add_argument("--scene", help="Initial scene ID in the training manifest")
    parser.add_argument("--checkpoint", help="Snapshot basename, e.g. model_500.pt")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--port", type=int, default=8091)
    parser.add_argument("--seed", type=int, default=20261217)
    args = parser.parse_args()
    run = args.run.resolve()
    folder = run / "train"
    manifest = load_scene_manifest(run / "train_scenes.json")
    names = [s.id for s in manifest.scenes]
    scene = args.scene or next((s.id for s in manifest.scenes if s.boxes), names[0])
    if scene not in names:
        parser.error(f"Choose --scene from {names}")
    available = checkpoints(folder)
    current = args.checkpoint or available[-1]
    opts: CatAmpEnvOptions | None = None
    config = folder / "config.json"
    expected = (
        checkpoint_v6(json.loads(config.read_text(encoding="utf-8")))
        if config.exists()
        else None
    )

    def load(name: str):
        nonlocal opts
        if name not in checkpoints(folder):
            raise ValueError(f"Unknown checkpoint: {name}")
        actor, meta = load_amp_policy(folder / name, device=args.device)
        v6 = checkpoint_v6(meta, expected=expected)
        metadata = meta.get("extra_metadata", {})
        if metadata.get("scene_identity", manifest.identity) != manifest.identity:
            raise ValueError("Checkpoint and playback scene manifests differ.")
        saved_env = metadata.get("env_options", {})
        new_opts = CatAmpEnvOptions(
            num_envs=1,
            seed=args.seed,
            v6=v6,
            compact_obs=saved_env.get("compact_obs", False),
            project_foot_guidance=saved_env.get("project_foot_guidance", False),
            hurdle_fall_pelvis_z_m=saved_env.get("hurdle_fall_pelvis_z_m"),
            terminal_balance=saved_env.get("terminal_balance", False),
            parking_strength=saved_env.get("parking_strength", 1.0),
            fall_pelvis_z_m=saved_env.get("fall_pelvis_z_m", 0.50) if v6 else 0.50,
            **traversal_timing(v6),
        )
        if actor.obs_dim != new_opts.obs_dim:
            raise ValueError("Checkpoint width and observation settings disagree.")
        if opts is not None and new_opts != opts:
            raise ValueError(
                "Cannot hot-swap checkpoints with different environments."
            )
        opts = new_opts
        print(
            f"{name}: iteration {meta['completed_iterations']}, "
            f"training commit {meta.get('git_head')}",
            flush=True,
        )
        return actor.act_deterministic

    policy = load(current)
    manager = CheckpointManager(
        current_name=current,
        fetch_available=lambda: [(name, "") for name in checkpoints(folder)],
        load_checkpoint=load,
    )
    bank = load_field_cache(
        run / "train_field_cache/manifest.json", manifest, device=args.device
    )
    assert opts is not None
    print(run, scene, asdict(opts), "kp_scale=kd_scale=1, no pushes", flush=True)
    env = CatAmpEnv(
        manifest,
        bank,
        allowed_scenes=(names.index(scene),),
        options=opts,
        device=args.device,
    )
    try:
        playback = AmpPlayback(env)
        camera = playback.cfg.viewer
        camera.distance, camera.azimuth, camera.elevation = 3.4, 100, 10
        server = viser.ViserServer(host="127.0.0.1", port=args.port, label=run.name)
        try:
            if server.get_port() != args.port:
                raise RuntimeError(f"Port {args.port} is in use")
            AmpViewer(
                playback,
                policy,
                frame_rate=30,
                viser_server=server,
                checkpoint_manager=manager,
            ).run()
        finally:
            server.stop()
    finally:
        env.close()


if __name__ == "__main__":
    main()
