"""Scene-aligned v6 action supervision and reference reset sampling."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
import torch
from torch import Tensor

from embodied_learning.data.field_scenes import SceneManifest

if TYPE_CHECKING:
    from embodied_learning.simulators.mjlab.cat_amp_env import CatAmpEnv


class GuidedBank:
    """Store complete pre-action dynamics, including goal and control history."""

    def __init__(
        self, path: Path, manifest: SceneManifest, device: torch.device | str
    ):
        report = json.loads(path.with_name(path.stem + "_audit.json").read_text())
        self.digest = hashlib.sha256(path.read_bytes()).hexdigest()
        if (
            report["split"] != "train"
            or report["sha256"] != self.digest
            or report["identity"] != manifest.identity
            or any(not s.id.startswith("train_") for s in manifest.scenes)
        ):
            raise ValueError("Expected an audited bank for this training layout.")
        with np.load(path, allow_pickle=False) as data:
            if str(data["identity"]) != manifest.identity:
                raise ValueError("Control bank scene mismatch.")
            frames = data["frames"]
            sid, goal, step, phase = (
                data[k] for k in ("scene", "goal", "step", "phase")
            )
        n = len(frames)
        if (
            n != report["count"]
            or frames.shape != (n, 100)
            or not np.isfinite(frames).all()
            or np.abs(frames[:, 71:]).max() > 5.00001
            or any(x.shape != (n,) for x in (sid, goal, step, phase))
        ):
            raise ValueError("Bad guided frames or action scaling.")
        self.identity = manifest.identity
        self.frames = torch.as_tensor(frames, device=device)
        self.scene = torch.as_tensor(sid, device=device)
        self.goal = torch.as_tensor(goal, device=device)
        self.phase = torch.as_tensor(phase, device=device)
        self.goals = torch.tensor(
            [s.goals for s in manifest.scenes], dtype=torch.float32, device=device
        )
        if (
            step[0]
            or np.any(
                (step[1:] != 0)
                & ((np.diff(step) != 1) | (np.diff(sid) != 0) | (np.diff(goal) != 0))
            )
            or sid.min() < 0
            or sid.max() >= len(manifest.scenes)
            or goal.min() < 0
            or goal.max() >= self.goals.shape[1]
        ):
            raise ValueError("Broken episode or goal indices.")
        self.step = torch.as_tensor(step, device=device)
        # Equal mass on preparation, traversal and exit, independent of duration.
        pools = []
        for i, scene in enumerate(manifest.scenes):
            groups = (1, 2, 3) if scene.boxes else (4, 4, 4)
            for group in groups:
                pool = np.flatnonzero((sid == i) & (phase == group) & (step >= 2))
                if not len(pool):
                    raise ValueError(
                        f"No reset frames for {scene.id}, phase {group}."
                    )
                pools.append(pool)
        self.length = torch.tensor([len(v) for v in pools], device=device)
        self.offset = self.length.cumsum(0) - self.length
        self.pool = torch.as_tensor(np.concatenate(pools), device=device)

    def build_stand_pools(self) -> None:
        """Separate approach, braking and quiet support within each train scene."""
        gap = self.goals[self.scene, self.goal, 0] - self.frames[:, 0]
        masks = [
            (gap > 0.22) & (gap < 0.40),
            (gap > 0.07) & (gap < 0.20),
            (gap < 0.055) & (self.frames[:, 7].abs() < 0.02),
        ]
        groups = [
            torch.where((self.scene == scene) & (self.step >= 3) & mask)[0]
            for scene in range(len(self.goals))
            for mask in masks
        ]
        if not all(len(group) for group in groups):
            raise ValueError("Missing arrival samples in the training bank.")
        self.stand_pool = torch.cat(groups)
        self.stand_length = self.scene.new_tensor([len(group) for group in groups])
        self.stand_offset = self.stand_length.cumsum(0) - self.stand_length

    def sample_stand(self, scenes: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        """Draw states with small translation and velocity errors."""
        stage = torch.randint(3, scenes.shape, device=scenes.device)
        bucket = scenes * 3 + stage
        noise = torch.rand((len(scenes), 5), device=scenes.device)
        idx = self.stand_pool[
            self.stand_offset[bucket]
            + (noise[:, 0] * self.stand_length[bucket]).long()
        ]
        delta = noise[:, 1:] - 0.5
        # A rigid horizontal translation preserves the feet and control history.
        # Resting states include overshoots on both sides of the target center.
        delta[:, 0] *= torch.where(stage == 2, 0.22, 0.04)
        delta[:, 1] *= 0.06
        delta[:, 2] *= 0.18
        delta[:, 3] *= 0.06
        return idx, stage, delta

    def sample(self, scenes: Tensor) -> Tensor:
        """Draw a phase and then a frame without changing the assigned scene."""
        bucket = scenes * 3 + torch.randint(3, scenes.shape, device=scenes.device)
        pos = (
            torch.rand(scenes.shape, device=scenes.device) * self.length[bucket]
        ).long()
        return self.pool[self.offset[bucket] + pos]

    def history(self, idx: Tensor, lag: int) -> Tensor:
        """Never take actions from the end of the preceding episode."""
        return torch.where(
            (self.step[idx] >= lag)[:, None],
            self.frames[(idx - lag).clamp_min(0), 71:],
            0.0,
        )

    def write(
        self,
        env: CatAmpEnv,
        ids: Tensor,
        idx: Tensor,
        *,
        offsets: Tensor | None = None,
    ) -> None:
        """Restore the frame after the native action manager has reset its slots."""
        c = env.ctrl
        state = env.state
        frame = self.frames[idx]
        roots = frame[:, :13].clone()
        if offsets is not None:
            roots[:, :2] += offsets[:, :2]
            roots[:, 7:9] += offsets[:, 2:]
        local_xy = roots[:, :2].clone()
        roots[:, :3] += env.native.scene.env_origins[ids]
        env.robot.write_root_state_to_sim(roots, env_ids=ids)
        env.robot.write_joint_state_to_sim(
            frame[:, 13:42], frame[:, 42:71], joint_ids=c.indices, env_ids=ids
        )
        state.scene_ids[ids] = self.scene[idx]
        state.goal_ids[ids] = self.goal[idx]
        state.goals[ids] = self.goals[self.scene[idx], self.goal[idx]]
        state.prev_goal_dist[ids] = (state.goals[ids, :2] - local_xy).norm(dim=-1)
        c.actions[ids] = self.history(idx, 1)
        c.last_actions[ids] = self.history(idx, 2)
        c.last_last_actions[ids] = self.history(idx, 3)
        c.targets[ids] = (c.default + c.action_scale * c.actions[ids]).clamp(
            c.lower, c.upper
        )
        env._prev_joint_vel[ids] = self.frames[(idx - 1).clamp_min(0), 42:71]
        env.native.sim.forward()

    @torch.no_grad()
    def observations(self, env: CatAmpEnv) -> Tensor:
        """Use native FK and exactly the policy's terrain and goal observation."""
        rows = []
        ids = torch.arange(env.num_envs, device=env.device)
        for start in range(0, len(self.frames), env.num_envs):
            idx = (ids + start).clamp_max(len(self.frames) - 1)
            self.write(env, ids, idx)
            obs, _ = env._query_field_and_obs(update_latch=False, expert=True)
            rows.append(obs[: len(self.frames) - start].clone())
        # The caller must reset before collecting any physics transitions.
        result = torch.cat(rows)
        if not torch.isfinite(result).all() or not torch.equal(
            result[:, 64:93],
            self.history(torch.arange(len(self.frames), device=env.device), 1),
        ):
            raise ValueError("Expert observation alignment failed.")
        return result
