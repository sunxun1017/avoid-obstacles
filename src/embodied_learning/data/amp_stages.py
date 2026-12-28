"""Phase-weighted starts for a single guided G1 traversal policy."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch
from torch import Tensor

from embodied_learning.data.amp_groups import TrainingGroups
from embodied_learning.data.amp_guidance import GuidedBank
from embodied_learning.data.amp_symmetry import mirror_joints
from embodied_learning.data.field_scenes import SceneManifest

if TYPE_CHECKING:
    from embodied_learning.simulators.mjlab.cat_amp_env import CatAmpEnv


class PhaseTrainingGroups(TrainingGroups):
    """Redraw the source and terrain of each finished episode independently.

    Group IDs still describe the terrain or recovery exercise. The separate
    source ID records entrance, walk, skill or recovery, respectively.
    """

    def __init__(
        self,
        manifest: SceneManifest,
        bank: GuidedBank,
        n: int,
        device: torch.device,
    ) -> None:
        super().__init__(manifest, len(bank.goals), n, device)
        scenes = manifest.scenes
        expert_scenes = scenes[: self.expert_count]
        if any(
            s.allow_bypass
            or any(abs(p[1]) > 1e-6 for p in (*s.starts, *s.goals))
            or any(
                abs(b.center[1]) > 1e-6 or b.yaw != 0.0 or b.roll != 0.0
                for b in s.boxes
            )
            for s in expert_scenes
        ):
            raise ValueError("Reflected resets require laterally symmetric lanes.")
        if scenes[0].boxes or any(not s.boxes for s in scenes[1:]):
            raise ValueError("Expected a single flat anchor at index zero.")
        self.source = torch.zeros_like(self.group)
        self.mirrored = torch.zeros_like(self.standing)
        self.policy_walk = torch.zeros_like(self.standing)
        self.arrival_hold = torch.zeros_like(self.landing_steps)
        self._thresholds = bank.frames.new_tensor([0.25, 0.55, 0.85, 0.925])
        self._entry = bank.frames.new_tensor(
            [
                min((b.center[0] - b.half_size[0] for b in s.boxes), default=0.0)
                for s in scenes
            ]
        )
        # A standing or flat recovery slot can use index zero. Its ordinary
        # walk/skill draw is always replaced by a recovery frame.
        self._roof = self.group.new_tensor(
            [
                bool(
                    s.boxes and s.boxes[0].center[2] - s.boxes[0].half_size[2] > 0.6
                )
                for s in scenes
            ]
        )
        self._terrains = [
            torch.where(self._roof[1 : self.expert_count] == kind)[0] + 1
            for kind in range(2)
        ]
        if any(len(ids) == 0 for ids in self._terrains):
            raise ValueError("Expected guided bar and ceiling scenes.")
        walk = (
            (bank.step >= 30)
            & (bank.frames[:, 7] > 0.08)
            & (bank.frames[:, 0] < self._entry[bank.scene] - 0.10)
            & ((bank.phase == 0) | (bank.phase == 4))
        )
        # Locate each transition separately, including all four starts and
        # all hurdles in multi-bar trajectories. Bar lift precedes phase 2 by
        # 4-5 frames, so the last 26 preparation frames include 0.1-0.4 s
        # before lift. Retain the entire preparation for roof approaches.
        start = torch.where((bank.phase == 2) & (bank.phase.roll(1) == 1))[0]
        ids = start[:, None] - torch.arange(1, 27, device=device)
        close = torch.zeros_like(walk)
        close[ids] = True
        prep = (bank.phase == 1) & (close | (self._roof[bank.scene] == 1))
        pools = []
        for i in range(self.expert_count):
            local = bank.scene == i
            for mask in (walk, prep if i else walk):
                pools.append(torch.where(mask & local)[0])
        if not all(len(p) for p in pools):
            raise ValueError("Missing walking or preparation states.")
        self._start_pool = torch.cat(pools)
        self._length = self.group.new_tensor([len(p) for p in pools])
        self._offset = self._length.cumsum(0) - self._length
        self._cache = _WalkCache(n, device)
        self._cached_slot = torch.zeros_like(self.group)
        self._root_sign = bank.frames.new_tensor(
            [1, -1, 1, 1, -1, 1, -1, 1, -1, 1, -1, 1, -1]
        )

    def describe(self) -> dict:
        """Return stable training metadata independent of current slot draws."""
        return dict(
            routing="phase",
            source_probabilities=dict(
                entrance=0.25, walk=0.30, skill=0.30, recovery=0.15
            ),
            entrance_mixed_fraction=0.5,
            policy_walk_fraction=0.5,
            recovery_arrival_fraction=0.5,
            skill_bar_fraction=0.5,
            skill_phase_weights=[0.5, 0.25, 0.25],
            mirror_probability=0.5,
            expert_scenes=self.expert_count,
            harder_layouts_after=1000,
            post_clear_steps=100,
            recovery_steps=150,
            arrival_steps=300,
            entrance_hold_steps=300,
        )

    def deadline(
        self,
        cleared: Tensor,
        steps: Tensor,
        *,
        arrived: Tensor | None = None,
    ) -> Tensor:
        """Truncate practice windows and cap post-arrival entrance dwell."""
        done = super().deadline(cleared, steps)
        if arrived is not None:
            self.arrival_hold.add_(((self.source == 0) & arrived).long())
            done = done | (self.arrival_hold >= 300)
        return done

    def draw(self, ids: Tensor) -> Tensor:
        """Select actual scene IDs before the simulator places the obstacles."""
        u = torch.rand((len(ids), 6), device=ids.device)
        bucket = (u[:, :1] >= self._thresholds).sum(1)
        source = bucket.clamp_max(3)
        self.source[ids] = source
        self.dynamic[ids] = bucket == 3
        self.standing[ids] = bucket == 4
        self.single[ids] = (source == 1) | (source == 2)
        self.mirrored[ids] = (source != 0) & (u[:, 1] < 0.5)
        self.landing_steps[ids] = 0
        self.arrival_hold[ids] = 0
        # Full routes retain all layouts and the original mixed curriculum.
        kind = (u[:, 2] < 0.5).long()
        terrain = torch.where((source == 0) & (u[:, 3] < 0.5), 2, kind)
        terrain = torch.where(source == 3, 3, terrain)
        pool, lengths = self.pools[self.stage]
        start = lengths.cumsum(0) - lengths
        scene = pool[start[terrain] + (u[:, 4] * lengths[terrain]).long()]
        bars, roofs = self._terrains
        expert = torch.where(
            kind == 0,
            bars[(u[:, 4] * len(bars)).long()],
            roofs[(u[:, 4] * len(roofs)).long()],
        )
        scene = torch.where(self.single[ids], expert, scene)
        # Before the cache warms up, keep the requested walking distribution
        # by falling back to audited walking poses, never to a static entrance.
        use = (source == 1) & (u[:, 5] < 0.5) & (self._cache.size > 0)
        cached = (u[:, 4] * self._cache.size).long()
        self._cached_slot[ids] = cached
        self.policy_walk[ids] = use
        scene = torch.where(use, self._cache.scene[cached], scene)
        self.group[ids] = torch.where(use, self._roof[scene], terrain)
        return scene

    def samples(
        self,
        bank: GuidedBank,
        scene_ids: Tensor,
        ids: Tensor,
        prob: float,
        phase: Tensor,
    ) -> tuple[Tensor, Tensor, Tensor]:
        """Sample matching expert or cached walking states and perturbations."""
        # The phase mixture supersedes the static group's Bernoulli RSI rate.
        del prob
        slots = ids[self.source[ids] != 0]
        scenes = scene_ids[slots]
        u = torch.rand((len(slots), 2), device=ids.device)
        part = (u[:, 0] >= 0.5).long() + (u[:, 0] >= 0.75).long()
        bucket = 3 * scenes + part
        take = (u[:, 1] * bank.length[bucket]).long()
        skill = bank.pool[bank.offset[bucket] + take]
        walking = self.source[slots] == 1
        approach = scenes * 2 + (~walking).long()
        pos = self._offset[approach] + (u[:, 1] * self._length[approach]).long()
        ref = torch.where(walking | (part == 0), self._start_pool[pos], skill)
        # Keep these vectorized for short, frequent GPU resets.
        stand, stage, delta = bank.sample_stand(scenes)
        recovery, origin, kick = bank.sample_recovery(scenes)
        arrival = self.standing[slots]
        dynamic = self.dynamic[slots]
        idx = torch.where(arrival, stand, torch.where(dynamic, recovery, ref))
        p = torch.where(self.source[slots] == 1, 4, bank.phase[ref])
        phase[slots] = torch.where(
            arrival, stage + 5, torch.where(dynamic, origin + 8, p)
        )
        offsets = torch.where(
            arrival[:, None],
            torch.nn.functional.pad(delta, (0, 3)),
            kick * dynamic[:, None],
        )
        return slots, idx, offsets

    def write(
        self,
        bank: GuidedBank,
        env: CatAmpEnv,
        slots: Tensor,
        idx: Tensor,
        offsets: Tensor,
    ) -> None:
        """Restore state, including mirrored velocities and action histories."""
        frame, histories, previous = bank.reset_rows(idx, offsets)
        packed = torch.cat((frame[:, :71], *histories, previous), dim=1)
        loc = self._cached_slot[slots]
        use = self.policy_walk[slots]
        packed = torch.where(use[:, None], self._cache.state[loc], packed)
        goal = torch.where(use, self._cache.goal[loc], bank.goal[idx])
        mirrored = self.mirrored[slots, None]
        root = packed[:, :13]
        # Linear velocities are polar vectors; angular velocities are axial.
        root = torch.where(mirrored, root * self._root_sign, root)
        joints = packed[:, 13:].reshape(-1, 6, 29)
        joints = torch.where(mirrored[:, :, None], mirror_joints(joints), joints)
        frame = torch.cat((root, joints[:, 0], joints[:, 1]), dim=1)
        bank.restore(
            env,
            slots,
            bank.scene[idx],
            goal,
            frame,
            list(joints[:, 2:5].unbind(1)),
            joints[:, 5],
        )

    @torch.no_grad()
    def observe(
        self,
        env: CatAmpEnv,
        events: dict[str, Tensor],
        contact: Tensor,
        dones: Tensor,
    ) -> None:
        """Keep recent, supported locomotion states before the first obstacle."""
        cache = self._cache
        cache.steps += 1
        if cache.steps % 8:
            return
        data = env.robot.data
        ctrl = env.ctrl
        scene = env.state.scene_ids
        pos = data.root_link_pos_w - env.native.scene.env_origins
        vel = data.root_link_lin_vel_w
        gap = self._entry[scene] - pos[:, 0]
        valid = (
            (scene > 0)
            & (scene < self.expert_count)
            & (self.source <= 1)
            & ~self.policy_walk
            & (events["amp_context"] == 0)
            & events["safe_progress"]
            & ~dones
            & (env.step_count >= 12)
            & contact.any(dim=1)
            & (gap > 0.40)
            & (gap < 1.8)
            & (pos[:, 1].abs() < 0.45)
            & (pos[:, 2] > 0.66)
            & (vel[:, 0] > 0.08)
            & (vel[:, 0] < 0.90)
            & (vel[:, 2].abs() < 0.35)
            & (data.projected_gravity_b[:, 2] < -0.96)
        )
        ids = torch.where(valid)[0]
        state = torch.cat(
            (
                pos[ids],
                data.root_link_quat_w[ids],
                vel[ids],
                data.root_link_ang_vel_w[ids],
                data.joint_pos[ids][:, ctrl.indices],
                data.joint_vel[ids][:, ctrl.indices],
                ctrl.actions[ids],
                ctrl.last_actions[ids],
                ctrl.last_last_actions[ids],
                env._prev_joint_vel[ids],
            ),
            dim=1,
        )
        cache.add(state, scene[ids], env.state.goal_ids[ids])


class _WalkCache:
    """Short FIFO of actual states, used only for resets, never for PPO updates."""

    def __init__(self, n: int, device: torch.device) -> None:
        capacity = max(n * 4, 256)
        self.state = torch.zeros(capacity, 13 + 6 * 29, device=device)
        self.scene = torch.zeros(capacity, dtype=torch.long, device=device)
        self.goal = torch.zeros_like(self.scene)
        self.steps = self.size = self.cursor = 0

    def add(self, state: Tensor, scene: Tensor, goal: Tensor) -> None:
        """Save a batch of safe states, retaining the original scene and goal."""
        slots = (self.cursor + torch.arange(len(scene), device=scene.device)) % len(
            self.scene
        )
        self.state[slots] = state
        self.scene[slots] = scene
        self.goal[slots] = goal
        self.cursor = (self.cursor + len(scene)) % len(self.scene)
        self.size = min(self.size + len(scene), len(self.scene))
