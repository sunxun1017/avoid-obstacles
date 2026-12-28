"""Scene-aligned v6 action supervision and reference reset sampling."""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
import torch
from torch import Tensor

from embodied_learning.data.amp_features import quat_rotate_wxyz
from embodied_learning.data.field_scenes import SceneManifest

if TYPE_CHECKING:
    from embodied_learning.simulators.mjlab.cat_amp_env import CatAmpEnv


def _pitch_recovery(frame: Tensor, angle: Tensor) -> None:
    """Pitch the upper body around the G1 hip axis, keeping both legs in place."""
    # Both pitch joints lie on the local y axis 0.1027 m below the root.
    # Right-multiply by a local y rotation and undo it at each hip.
    quat = frame[:, 3:7]
    w, x, y, z = quat.unbind(1)
    half = angle * 0.5
    c, s = half.cos(), half.sin()
    shift = torch.stack((2 * s * c, torch.zeros_like(s), -2 * s.square()), 1)
    delta = quat_rotate_wxyz(quat, shift * 0.1027)
    frame[:, :3] += delta
    frame[:, 7:10] += torch.linalg.cross(frame[:, 10:13], delta)
    quat.copy_(quat * c[:, None] + torch.stack((-y, -z, w, x), 1) * s[:, None])
    frame[:, 13] -= angle
    frame[:, 19] -= angle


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
        self._scene_names = [s.id for s in manifest.scenes]
        self._routes = [r for r in report.get("audit", ()) if r.get("accepted")]
        self._control_hz = report.get("settings", {}).get("control_hz")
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

    def bc_stage(self) -> Tensor:
        """Classify control rows by traversal, terminal braking or ordinary gait."""
        gap = self.goals[self.scene, self.goal, 0] - self.frames[:, 0]
        skill = (self.phase >= 1) & (self.phase <= 3)
        return torch.where(skill, 1, (gap <= 0.45).long() * 2)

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

    def build_recovery_pools(self) -> None:
        """Index moving states at landing, after exit, and during flat walking."""
        # Phase 3 begins before both feet or the full head have cleared. Use
        # audited collision-geometry times from the original 50 Hz controls.
        starts = (self.step == 0).nonzero().flatten()
        if self._control_hz != 50 or len(starts) != len(self._routes):
            raise ValueError("Recovery resets require a 50 Hz audit per trajectory.")
        onset = []
        source = []
        for sid, route in zip(
            self.scene[starts].tolist(), self._routes, strict=True
        ):
            if route["name"].rsplit("_", 1)[0] != self._scene_names[sid]:
                raise ValueError("Recovery audit and trajectory order differ.")
            kind = route["kind"]
            if kind == "bar":
                clear = np.max(route["both_feet_clear_s"])
            elif kind == "roof":
                clear = route["head_clear_s"]
            else:
                clear = 0
            onset.append(math.ceil(50 * clear))
            source.append(("flat", "bar", "roof").index(kind))
        route_ids = (self.step == 0).long().cumsum(0) - 1
        self.recovery_source = self.scene.new_tensor(source)[route_ids]
        elapsed = self.step - self.step.new_tensor(onset)[route_ids]
        gap = self.goals[self.scene, self.goal, 0] - self.frames[:, 0]
        moving = (self.step >= 3) & (gap > 0.65)
        # Split the first 0.4 s evenly with the subsequent 1.4 s so that
        # later gait samples cannot dominate the short landing transition.
        windows = [
            moving & torch.where(self.recovery_source == 0, self.phase == 4, mask)
            for mask in (
                (elapsed >= 0) & (elapsed < 20),
                (elapsed >= 20) & (elapsed < 90),
            )
        ]
        groups = [
            torch.where((self.scene == scene) & mask)[0]
            for scene in range(len(self.goals))
            for mask in windows
        ]
        if not all(len(group) for group in groups):
            raise ValueError("Missing motion recovery samples in the training bank.")
        self.recovery_pool = torch.cat(groups)
        self.recovery_length = self.scene.new_tensor([len(g) for g in groups])
        self.recovery_offset = self.recovery_length.cumsum(0) - self.recovery_length
        self._kick_limits = self.frames.new_tensor([0.24, 0.12, 0.30, 0.45])

    def sample_recovery(self, scenes: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        """Return frame ids, sources (walk 0, bar 1, roof 2), and perturbations.

        Offsets are world xy displacement, planar velocity, world angular
        velocity about x and y, and local pelvis pitch in radians.
        """
        bucket = scenes * 2 + torch.randint(2, scenes.shape, device=scenes.device)
        noise = torch.rand((len(scenes), 6), device=scenes.device)
        idx = self.recovery_pool[
            self.recovery_offset[bucket]
            + (noise[:, 0] * self.recovery_length[bucket]).long()
        ]
        source = self.recovery_source[idx]
        offsets = noise.new_zeros((len(scenes), 7))
        offsets[:, 2:6] = (2 * noise[:, 1:5] - 1) * self._kick_limits
        # Include backward imbalance. Keep the audited roof-exit pose intact.
        angle = (noise[:, 5] * 18 - 12) * (math.pi / 180)
        offsets[:, 6] = angle.masked_fill(source == 2, 0)
        return idx, source, offsets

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

    def reset_rows(
        self, idx: Tensor, offsets: Tensor | None
    ) -> tuple[Tensor, list[Tensor], Tensor]:
        """Gather independent copies of pre-action states and control history."""
        frame = self.frames[idx]
        if offsets is not None:
            if offsets.shape == (len(idx), 7):
                _pitch_recovery(frame, offsets[:, 6])
                frame[:, 10:12] += offsets[:, 4:6]
            elif offsets.shape != (len(idx), 4):
                raise ValueError("Expected four arrival or seven recovery offsets.")
            frame[:, :2] += offsets[:, :2]
            frame[:, 7:9] += offsets[:, 2:4]
        histories = [self.history(idx, lag) for lag in (1, 2, 3)]
        prev_dq = self.frames[(idx - 1).clamp_min(0), 42:71]
        return frame, histories, prev_dq

    def write(
        self,
        env: CatAmpEnv,
        ids: Tensor,
        idx: Tensor,
        *,
        offsets: Tensor | None = None,
    ) -> None:
        """Restore the frame after the native action manager has reset its slots."""
        frame, histories, prev_dq = self.reset_rows(idx, offsets)
        self.restore(
            env, ids, self.scene[idx], self.goal[idx], frame, histories, prev_dq
        )

    def restore(
        self,
        env: CatAmpEnv,
        ids: Tensor,
        scene: Tensor,
        goal: Tensor,
        frame: Tensor,
        histories: list[Tensor],
        prev_dq: Tensor,
    ) -> None:
        """Restore local root, joints and causal action history."""
        c = env.ctrl
        state = env.state
        roots = frame[:, :13].clone()
        local_xy = roots[:, :2].clone()
        roots[:, :3] += env.native.scene.env_origins[ids]
        env.robot.write_root_state_to_sim(roots, env_ids=ids)
        env.robot.write_joint_state_to_sim(
            frame[:, 13:42], frame[:, 42:71], joint_ids=c.indices, env_ids=ids
        )
        state.scene_ids[ids] = scene
        state.goal_ids[ids] = goal
        state.goals[ids] = self.goals[scene, goal]
        state.prev_goal_dist[ids] = (state.goals[ids, :2] - local_xy).norm(dim=-1)
        c.actions[ids], c.last_actions[ids], c.last_last_actions[ids] = histories
        c.targets[ids] = (c.default + c.action_scale * c.actions[ids]).clamp(
            c.lower, c.upper
        )
        env._prev_joint_vel[ids] = prev_dq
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
