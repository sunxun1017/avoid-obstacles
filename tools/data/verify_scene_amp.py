"""Check a privileged PD expert through the actual CPU AMP training environment."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from embodied_learning.data.field_scenes import (
    FieldScene,
    SceneBox,
    SceneManifest,
    voxelize_scene,
)
from embodied_learning.data.g1_scene_motion import Demo, Tracker, make_model
from embodied_learning.perception.voxel_field import build_voxel_field
from embodied_learning.simulators.mjlab.cat_amp_env import (
    CatAmpEnv,
    CatAmpEnvOptions,
)
from embodied_learning.tasks.amp_evaluation import TraversalEvents, traversal_timing
from embodied_learning.tasks.field_assets import FieldBank
from tools.data.build_scene_amp import NOMINAL, scenarios


def verify(demo: Demo) -> dict:
    """Feed real state back to the tracker while the environment integrates."""
    scene = FieldScene(
        demo.name,
        (-3.0, -1.6, 0.0),
        (121, 65, 45),
        0.05,
        tuple(
            SceneBox(tuple(b["center"]), tuple(b["half_size"])) for b in demo.boxes
        ),
        ((demo.start, 0.0, 0.8),),
        ((demo.goal, 0.0, 0.8),),
    )
    manifest = SceneManifest((scene,))
    field = build_voxel_field(
        voxelize_scene(scene),
        origin=scene.origin,
        goal=scene.goals[0],
        voxel_size=scene.voxel_size,
    )
    bank = FieldBank(((field,),), manifest.identity, (scene.id,))
    opts = CatAmpEnvOptions(v6=True, num_envs=1, **traversal_timing(True))
    env = CatAmpEnv(manifest, bank, device="cpu", options=opts)
    try:
        env.reset()
        robot, ctrl = env.robot, env.ctrl
        tracker = Tracker(make_model(demo), demo)
        state = tracker.initial_state()
        roots = robot.data.default_root_state.clone()
        roots[0, :7] = torch.from_numpy(state.qpos[:7])
        roots[:, :3] += env.native.scene.env_origins
        joints = robot.data.default_joint_pos.clone()
        joints[0, ctrl.indices] = torch.from_numpy(state.qpos[7:]).float()
        robot.write_root_state_to_sim(roots)
        robot.write_joint_state_to_sim(joints, torch.zeros_like(joints))
        env.native.sim.forward()
        events = TraversalEvents(roots[:, 0], flat=not demo.boxes)
        min_z = 1.0
        for j in range(len(tracker.ref) - 1):
            data = robot.data
            state.qpos[:3] = (data.root_link_pos_w - env.native.scene.env_origins)[
                0
            ].numpy()
            state.qpos[3:7] = data.root_link_quat_w[0].numpy()
            state.qpos[7:] = data.joint_pos[0, ctrl.indices].numpy()
            state.qvel[:3] = data.root_link_lin_vel_w[0].numpy()
            state.qvel[3:6] = data.root_link_ang_vel_b[0].numpy()
            state.qvel[6:] = data.joint_vel[0, ctrl.indices].numpy()
            target = torch.from_numpy(tracker.target(state, j)).float()
            action = (target - ctrl.default) / ctrl.action_scale
            _, _, done, info = env.step(action.reshape(1, -1))
            events.update(info, done)
            min_z = min(min_z, info["pelvis_z"].item())
            if done.any():
                break
        return dict(
            name=demo.name,
            settings=NOMINAL,
            control_steps=j + 1,
            min_pelvis_m=min_z,
            terminal_x=info["root_xy"][0, 0].item(),
            settled_3s=bool(env.state.stood_once[0]),
            **events.summary(),
        )
    finally:
        env.close()


def main() -> None:
    """Run a single named expert without a checkpoint or optimizer."""
    demos = {demo.name: demo for demo in scenarios() if demo.kind != "stand"}
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--clip", choices=demos, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    print("Settings", NOMINAL, flush=True)
    report = verify(demos[args.clip])
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    print(report, flush=True)
    if not (report["safe_success"] and report["settled_3s"]):
        raise SystemExit("Did not complete the native route cleanly.")


if __name__ == "__main__":
    main()
