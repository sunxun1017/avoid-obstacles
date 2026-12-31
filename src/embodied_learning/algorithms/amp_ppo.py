"""Vectorized AMP-PPO trainer combining task rewards with AMP style prior."""

from __future__ import annotations

import json
import math
import time
from collections.abc import Callable
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Protocol

import torch
from torch import Tensor, nn
from torch.distributions import Normal

from embodied_learning.algorithms.amp import (
    AmpConfig,
    AmpDiscriminator,
    AmpReplayBuffer,
    RunningFeatureNormalizer,
)
from embodied_learning.algorithms.amp_cloning import ActionCloning
from embodied_learning.data.amp_groups import GROUP_NAMES
from embodied_learning.data.amp_motion_bank import AMP_CONTEXT_NAMES, AmpMotionBank
from embodied_learning.data.amp_symmetry import (
    mirror_amp_obs,
    mirror_joints,
    mirror_obs,
    symmetrize_joint_scale,
)
from embodied_learning.tasks.amp_balance import parking_schedule


class AmpVecEnv(Protocol):
    """Minimal simulator-agnostic protocol for vectorized AMP-PPO training."""

    num_envs: int
    obs_dim: int
    action_dim: int
    device: torch.device

    def reset(self) -> Tensor: ...

    def step(
        self, actions: Tensor
    ) -> tuple[Tensor, Tensor, Tensor, dict[str, Any]]: ...


@dataclass(frozen=True)
class AmpPpoConfig:
    """Hyperparameters for vectorized AMP-PPO training."""

    iterations: int = 400
    rollout_steps: int = 32
    epochs: int = 5
    mini_batches: int = 8
    learning_rate: float = 3e-4
    min_learning_rate: float = 5e-5
    max_learning_rate: float = 3e-3
    gamma: float = 0.99
    lam: float = 0.95
    clip_param: float = 0.2
    entropy_coef: float = 0.005
    value_loss_coef: float = 1.0
    max_grad_norm: float = 1.0
    desired_kl: float = 0.025
    hidden_dims: tuple[int, ...] = (512, 256, 128)
    init_noise_std: float = 0.8
    save_interval: int = 50
    seed: int = 42
    amp: AmpConfig = field(default_factory=AmpConfig)
    low_noise_cohort: bool = False
    bc_steps: int = 0
    mirror_weight: float = 0.0
    mirror_augment: bool = False
    dr_ramp_iters: int = 0
    init_load_critic: bool = False

    def __post_init__(self) -> None:
        if not math.isfinite(self.mirror_weight) or self.mirror_weight < 0:
            raise ValueError("Mirror weight must be finite and nonnegative.")
        if self.dr_ramp_iters < 0:
            raise ValueError("dr_ramp_iters must be nonnegative.")
        if self.iterations < 1 or self.rollout_steps < 2:
            raise ValueError("iterations >= 1 and rollout_steps >= 2 required.")
        if self.epochs < 1 or self.mini_batches < 1:
            raise ValueError("epochs and mini_batches must be >= 1.")
        if not math.isfinite(self.learning_rate) or self.learning_rate <= 0.0:
            raise ValueError("learning_rate must be positive.")


class _RolloutCounts:
    """Count pre-reset events and raw contexts before replay or step fallback."""

    _events = {
        "reached_goal": "goal_hits",
        "settled_stand": "settled_stands",
        "obstacle_collision": "collisions",
        "fall": "falls",
        "entered_roof": "entered_roof",
        "cleared_first_obstacle": "cleared_first_obstacle",
        "cleared_obstacle": "cleared_obstacle",
        "swing_clearance": "swing_clearance",
        "lead_foot_clear": "lead_foot_clear",
        "roof_recovery": "roof_recovery",
        "foot_landing": "foot_landing",
        **{f"reset_phase_{i}": f"reset_phase_{i}" for i in range(1, 8)},
        "stand_training": "stand_training_frames",
        "stand_training_balanced": "stand_training_balanced_frames",
        "stand_training_fall": "stand_training_falls",
        "parked": "parked_frames",
        "balanced_now": "balanced_frames",
        "stalled": "stalled_frames",
    }

    def __init__(self, device: torch.device) -> None:
        self.events = torch.zeros(len(self._events), dtype=torch.long, device=device)
        self.group_counts: Tensor | None = None
        self.phase_counts: Tensor | None = None
        self.signal_sums: dict[str, Tensor] = {}
        self.signal_sizes: dict[str, int] = {}
        self.frames = torch.zeros(
            len(AMP_CONTEXT_NAMES), dtype=torch.long, device=device
        )

    _group_tags = (
        "frames",
        "falls",
        "collisions",
        "clearances",
        "arrivals",
        "balanced_frames",
        "completed_windows",
        "hurdle_frames",
        "roof_frames",
        "stand_frames",
        "dynamic_frames",
        "flat_restarts",
        "bar_restarts",
        "roof_restarts",
    )

    _sources = ("entry", "walk", "skill", "recovery")
    _phase_flags = ("mirrored", "policy_walk")
    _signals = (
        "hurdle_posture_cost",
        "foot_slip_cost",
        "foot_drag_cost",
        "gait_limp_cost",
        "alt_step_bonus",
        "preparation_gate",
    )

    def _phase_update(self, infos: dict[str, Tensor], dones: Tensor) -> None:
        """Count the outgoing frame and the next episode separately."""
        if self.phase_counts is None:
            self.phase_counts = torch.zeros(
                (2, len(self._sources) + len(self._phase_flags)),
                device=dones.device,
                dtype=torch.long,
            )
        for i, prefix in enumerate(("phase", "reset")):
            source = infos[f"{prefix}_source"].long()
            mask = dones.bool() if i else torch.ones_like(dones, dtype=torch.bool)
            totals = self.phase_counts[i]
            totals[: len(self._sources)].scatter_add_(0, source, mask.long())
            for j, flag in enumerate(self._phase_flags, start=len(self._sources)):
                totals[j] += (infos[f"{prefix}_{flag}"] & mask).sum()

    def update(self, infos: dict[str, Tensor], dones: Tensor | None = None) -> None:
        """Accumulate on the simulation device until the rollout ends."""
        if "phase_source" in infos:
            if dones is None:
                raise ValueError("Phase counters require episode done masks.")
            self._phase_update(infos, dones)
        for signal in self._signals:
            if signal in infos:
                x = infos[signal]
                self.signal_sums[signal] = self.signal_sums.get(signal, 0.0) + x.sum(
                    dtype=torch.float32
                )
                self.signal_sizes[signal] = (
                    self.signal_sizes.get(signal, 0) + x.numel()
                )
        for index, key in enumerate(self._events):
            if key in infos:
                self.events[index] += infos[key].sum()
        if "amp_context" in infos:
            codes = infos["amp_context"]
            self.frames.scatter_add_(0, codes, torch.ones_like(codes))
        if "group_id" in infos:
            codes = infos["amp_context"]
            if self.group_counts is None:
                self.group_counts = codes.new_zeros(
                    (len(GROUP_NAMES), len(self._group_tags))
                )
            values = torch.stack(
                (
                    torch.ones_like(infos["fall"]),
                    infos["fall"],
                    infos["obstacle_collision"],
                    infos["cleared_obstacle"],
                    infos["reached_goal"],
                    infos["balanced_now"],
                    infos["practice_complete"],
                    codes == 2,
                    codes == 1,
                    codes == 3,
                    infos["recovery_dynamic"],
                    infos["reset_phase_8"],
                    infos["reset_phase_9"],
                    infos["reset_phase_10"],
                ),
                dim=1,
            )
            if "phase_source" in infos:
                # A completed episode can reset into a different group. Phases
                # 8-10 are dynamic recovery starts, never outgoing events.
                self.group_counts[:, :-3].index_add_(
                    0, infos["group_id"], values[:, :-3].long()
                )
                assert dones is not None
                recovery = dones.bool() & (infos["reset_source"] == 3)
                starts = (values[:, -3:] & recovery[:, None]).sum(0)
                self.group_counts[GROUP_NAMES.index("recovery"), -3:] += starts
            else:
                self.group_counts.index_add_(0, infos["group_id"], values.long())

    def metrics(self) -> dict[str, float]:
        """Report exposure separately from balanced discriminator samples."""
        grouped = {}
        if self.phase_counts is not None:
            keys = self._sources + self._phase_flags
            for tag, counts in zip(
                ("frames", "resets"), self.phase_counts.tolist(), strict=True
            ):
                for key, count in zip(keys, counts, strict=True):
                    grouped[f"phase/{key}_{tag}"] = float(count)
        for key, total in self.signal_sums.items():
            grouped[f"reward/{key}_mean"] = float(total) / self.signal_sizes[key]
        if self.group_counts is not None:
            for name, row in zip(
                GROUP_NAMES, self.group_counts.tolist(), strict=True
            ):
                for tag, value in zip(self._group_tags, row, strict=True):
                    grouped[f"groups/{name}/{tag}"] = float(value)
        return {
            **grouped,
            **{
                f"events/{name}": float(count)
                for name, count in zip(
                    self._events.values(), self.events.tolist(), strict=True
                )
            },
            **{
                f"amp/frames_{name}": float(count)
                for name, count in zip(
                    AMP_CONTEXT_NAMES, self.frames.tolist(), strict=True
                )
            },
        }


def _gaussian_kl(
    old_mu: Tensor, old_sd: Tensor, new_mu: Tensor, new_sd: Tensor
) -> Tensor:
    """Compute mean diagonal Gaussian KL(old || new) across a batch."""
    old_s = old_sd.clamp_min(1e-6)
    new_s = new_sd.clamp_min(1e-6)
    return (
        (
            torch.log(new_s / old_s)
            + (old_s.square() + (old_mu - new_mu).square()) / (2.0 * new_s.square())
            - 0.5
        )
        .sum(dim=-1)
        .mean()
    )


def _adjust_ppo_lr(
    optimizer: torch.optim.Optimizer, config: AmpPpoConfig, kl: float
) -> None:
    """Adapt the optimizer's current rate, including after checkpoint restore."""
    if config.desired_kl <= 0.0:
        return
    for group in optimizer.param_groups:
        if kl > config.desired_kl * 2.0:
            group["lr"] = max(config.min_learning_rate, group["lr"] / 1.5)
        elif kl < config.desired_kl * 0.5:
            group["lr"] = min(config.max_learning_rate, group["lr"] * 1.5)


def exploration_schedule(iteration: int) -> tuple[float, float]:
    """Return the quiet slots' relative sigma and the global sigma ceiling.

    Use completed iterations, including resumed training. Both cohorts retain
    proper Gaussian densities for the likelihood ratio, entropy and KL.
    """
    blend = min(iteration / 250, 1.0)
    anneal = min(iteration / 900, 1.0)
    return 0.70 - 0.30 * blend, 0.8 - 0.55 * anneal


def _build_mlp(
    in_dim: int, hidden_dims: tuple[int, ...], out_dim: int
) -> nn.Sequential:
    layers: list[nn.Module] = []
    cur = in_dim
    for h in hidden_dims:
        layers.append(nn.Linear(cur, h))
        layers.append(nn.ELU())
        cur = h
    layers.append(nn.Linear(cur, out_dim))
    return nn.Sequential(*layers)


class AmpActorCritic(nn.Module):
    """MLP Actor-Critic with running observation normalization."""

    def __init__(
        self,
        obs_dim: int,
        action_dim: int,
        hidden_dims: tuple[int, ...] = (512, 256, 128),
        init_noise_std: float = 0.8,
    ) -> None:
        super().__init__()
        self.obs_dim = obs_dim
        self.action_dim = action_dim
        self.obs_normalizer = RunningFeatureNormalizer(obs_dim)
        self.actor = _build_mlp(obs_dim, hidden_dims, action_dim)
        self.critic = _build_mlp(obs_dim, hidden_dims, 1)
        self.log_std = nn.Parameter(
            torch.full((action_dim,), math.log(init_noise_std), dtype=torch.float32)
        )

    def _dist(
        self, obs: Tensor, noise_scale: Tensor | None = None
    ) -> tuple[Normal, Tensor]:
        norm_obs = self.obs_normalizer.normalize(obs)
        mean = self.actor(norm_obs)
        std = self.log_std.clamp(-3.0, 1.0).exp().expand_as(mean)
        if noise_scale is not None:
            std = std * noise_scale
        return Normal(mean, std), self.critic(norm_obs).squeeze(-1)

    @torch.no_grad()
    def act(
        self, obs: Tensor, noise_scale: Tensor | None = None
    ) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor]:
        dist, value = self._dist(obs, noise_scale)
        action = dist.sample()
        log_prob = dist.log_prob(action).sum(dim=-1)
        return action, log_prob, value, dist.mean, dist.stddev

    @torch.no_grad()
    def act_deterministic(self, obs: Tensor) -> Tensor:
        norm_obs = self.obs_normalizer.normalize(obs)
        return self.actor(norm_obs)

    def evaluate(
        self, obs: Tensor, actions: Tensor, noise_scale: Tensor | None = None
    ) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor]:
        dist, value = self._dist(obs, noise_scale)
        log_prob = dist.log_prob(actions).sum(dim=-1)
        entropy = dist.entropy().sum(dim=-1)
        return log_prob, entropy, value, dist.mean, dist.stddev


def _save_amp_checkpoint(
    path: Path,
    *,
    ac: AmpActorCritic,
    ppo_opt: torch.optim.Optimizer,
    disc: AmpDiscriminator,
    disc_opt: torch.optim.Optimizer,
    config: AmpPpoConfig,
    completed_iterations: int,
    env_steps: int,
    git_head: str,
    manifest_digest: str,
    last_metrics: dict[str, float],
    extra_metadata: dict[str, Any] | None = None,
) -> None:
    payload: dict[str, Any] = {
        "schema": "amp_ppo_29dof_v1",
        "obs_dim": ac.obs_dim,
        "action_dim": ac.action_dim,
        "hidden_dims": list(config.hidden_dims),
        "actor_critic": ac.state_dict(),
        "ppo_optimizer": ppo_opt.state_dict(),
        "amp_discriminator": disc.state_dict(),
        "amp_optimizer": disc_opt.state_dict(),
        "config": asdict(config),
        "completed_iterations": completed_iterations,
        "environment_steps": env_steps,
        "git_head": git_head,
        "manifest_digest": manifest_digest,
        "last_metrics": last_metrics,
        "extra_metadata": extra_metadata or {},
        "torch_rng": torch.get_rng_state(),
        "cuda_rng": (
            torch.cuda.get_rng_state_all() if torch.cuda.is_available() else []
        ),
    }
    tmp = path.with_suffix(".tmp")
    torch.save(payload, tmp)
    tmp.replace(path)


def load_amp_policy(
    checkpoint_path: str | Path, *, device: str | torch.device
) -> tuple[AmpActorCritic, dict[str, Any]]:
    """Load a trained AmpActorCritic checkpoint for deterministic evaluation."""
    ckpt = torch.load(checkpoint_path, map_location=device, weights_only=False)
    ac = AmpActorCritic(
        obs_dim=int(ckpt["obs_dim"]),
        action_dim=int(ckpt["action_dim"]),
        hidden_dims=tuple(ckpt["hidden_dims"]),
    ).to(device)
    ac.load_state_dict(ckpt["actor_critic"], strict=True)
    ac.eval()
    return ac, ckpt


def _load_training_checkpoint(
    path: Path, device: torch.device, amp: AmpConfig
) -> dict[str, Any]:
    ckpt = torch.load(path, map_location=device, weights_only=True)
    if ckpt["config"]["amp"].get("contextual", False) != amp.contextual:
        raise ValueError(
            "AMP context mode mismatch. Resume and init_from require the same mode."
        )
    return ckpt


def train_amp_ppo(
    env: AmpVecEnv,
    motion_bank: AmpMotionBank,
    config: AmpPpoConfig,
    output_dir: Path,
    *,
    resume: Path | None = None,
    init_from: Path | None = None,
    git_head: str = "",
    extra_metadata: dict[str, Any] | None = None,
    on_metrics: Callable[[dict[str, float]], None] | None = None,
    cloning: ActionCloning | None = None,
) -> Path:
    """Run vectorized AMP-PPO training and persist checkpoints + metrics."""
    if resume is not None and init_from is not None:
        raise ValueError("Cannot specify both resume and init_from.")
    if (
        bool(config.bc_steps) != (cloning is not None)
        or config.bc_steps < 0
        or (cloning and init_from)
    ):
        raise ValueError("BC requires guided labels and fresh or resumed training.")
    mirror = config.mirror_weight > 0 or config.mirror_augment
    if mirror and (env.obs_dim, env.action_dim) != (175, 29):
        raise ValueError(
            "Mirror symmetry requires compact G1 observations and actions."
        )
    if config.mirror_augment and config.amp.frame_dim != 83:
        raise ValueError("Mirror augmentation requires 83-D G1 AMP frames.")
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(config.seed)
    device = env.device

    ac = AmpActorCritic(
        obs_dim=env.obs_dim,
        action_dim=env.action_dim,
        hidden_dims=config.hidden_dims,
        init_noise_std=config.init_noise_std,
    ).to(device)
    ppo_opt = torch.optim.Adam(ac.parameters(), lr=config.learning_rate)

    disc = AmpDiscriminator(config.amp).to(device)
    disc_opt = torch.optim.Adam(
        disc.parameters(),
        lr=config.amp.discriminator_lr,
        weight_decay=config.amp.weight_decay,
    )
    replay = AmpReplayBuffer(
        capacity=config.amp.replay_buffer_size,
        frame_dim=config.amp.frame_dim,
        device=device,
    )

    start_iter = 0
    env_steps = 0
    if resume is not None:
        ckpt = _load_training_checkpoint(resume, device, config.amp)
        if ckpt["config"].get("low_noise_cohort", False) != config.low_noise_cohort:
            raise ValueError("Cannot change the PPO exploration schedule on resume.")
        if ckpt["config"].get("mirror_weight", 0.0) != config.mirror_weight:
            raise ValueError("Cannot change mirror weight on resume.")
        if ckpt["config"].get("mirror_augment", False) != config.mirror_augment:
            raise ValueError("Cannot change mirror augmentation on resume.")
        if ckpt["config"].get("dr_ramp_iters", 0) != config.dr_ramp_iters:
            raise ValueError("Cannot change dr_ramp_iters on resume.")
        if ckpt["config"].get("entropy_coef", 0.005) != config.entropy_coef:
            raise ValueError("Cannot change entropy_coef on resume.")
        if ckpt["config"].get("bc_steps", 0) != config.bc_steps:
            raise ValueError("Cannot change BC settings on resume.")
        ac.load_state_dict(ckpt["actor_critic"], strict=True)
        ppo_opt.load_state_dict(ckpt["ppo_optimizer"])
        disc.load_state_dict(ckpt["amp_discriminator"], strict=True)
        disc_opt.load_state_dict(ckpt["amp_optimizer"])
        start_iter = int(ckpt["completed_iterations"])
        env_steps = int(ckpt["environment_steps"])
        torch.set_rng_state(ckpt["torch_rng"].cpu())
        if ckpt.get("cuda_rng"):
            torch.cuda.set_rng_state_all([r.cpu() for r in ckpt["cuda_rng"]])
        if extra_metadata is not None:
            src_meta = ckpt.get("extra_metadata") or {}
            if "stand_origin" in src_meta:
                extra_metadata.setdefault("stand_origin", src_meta["stand_origin"])
            if "stage_unlocked" in src_meta:
                extra_metadata.setdefault(
                    "stage_unlocked", bool(src_meta["stage_unlocked"])
                )
    elif init_from is not None:
        ckpt = _load_training_checkpoint(init_from, device, config.amp)
        if (
            int(ckpt["obs_dim"]) != env.obs_dim
            or int(ckpt["action_dim"]) != env.action_dim
        ):
            raise ValueError(
                f"init_from shape mismatch: ckpt=({ckpt['obs_dim']}, "
                f"{ckpt['action_dim']}) vs env=({env.obs_dim}, {env.action_dim})."
            )
        src_ac: dict[str, Tensor] = ckpt["actor_critic"]
        prefixes = (
            ("obs_normalizer.", "actor.", "critic.")
            if config.init_load_critic
            else ("obs_normalizer.", "actor.")
        )
        expected_keys = {k for k in ac.state_dict() if k.startswith(prefixes)}
        missing = expected_keys - set(src_ac)
        if missing:
            raise ValueError(
                f"init_from missing actor/normalizer keys: {sorted(missing)}"
            )
        transfer = {k: src_ac[k] for k in expected_keys}
        ac.load_state_dict(transfer, strict=False)
        if "log_std" in src_ac:
            lo, hi = (0.10, 0.22) if config.init_load_critic else (0.25, 0.55)
            with torch.no_grad():
                ac.log_std.copy_(
                    src_ac["log_std"]
                    .to(device=device, dtype=ac.log_std.dtype)
                    .clamp(math.log(lo), math.log(hi))
                )
        disc.load_state_dict(ckpt["amp_discriminator"], strict=True)
        if extra_metadata is not None:
            src_meta = ckpt.get("extra_metadata") or {}
            src_opts = src_meta.get("env_options") or {}
            if float(src_opts.get("parking_strength", 0.0)) >= 1.0:
                extra_metadata.setdefault("stand_origin", -250)
            extra_metadata.setdefault("stage_unlocked", True)

    if cloning is not None:
        start_report = cloning.prepare(
            ac, config.bc_steps if resume is None else 0, mirror=mirror
        )
        if resume is None:
            print("BC completed", start_report, flush=True)
            (output_dir / "bc.json").write_text(
                json.dumps(start_report, indent=2) + "\n"
            )
            _save_amp_checkpoint(
                output_dir / "model_0.pt",
                ac=ac,
                ppo_opt=ppo_opt,
                disc=disc,
                disc_opt=disc_opt,
                config=config,
                completed_iterations=0,
                env_steps=0,
                git_head=git_head,
                manifest_digest=motion_bank.manifest_digest,
                last_metrics=start_report,
                extra_metadata=extra_metadata,
            )

    (output_dir / "config.json").write_text(
        json.dumps(
            {
                "config": asdict(config),
                "git_head": git_head,
                "manifest_digest": motion_bank.manifest_digest,
                "extra_metadata": extra_metadata or {},
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )

    t_steps = config.rollout_steps
    n_envs = env.num_envs
    parking = getattr(env, "parking", None)
    if parking is not None:
        assert extra_metadata is not None
        origin = extra_metadata.setdefault("stand_origin", start_iter)
        parking.strength = parking_schedule(start_iter, origin)
    stage_unlocked = bool(
        extra_metadata is not None and extra_metadata.get("stage_unlocked", False)
    )
    groups = getattr(getattr(env, "state", None), "groups", None)
    if groups is not None:
        groups.stage = 1 if stage_unlocked else int(start_iter >= 1000)
    dr_cfg = getattr(env, "dr_cfg", None)
    dr_enabled = bool(dr_cfg is not None and getattr(dr_cfg, "enabled", False))
    set_dr_strength = getattr(env, "set_dr_strength", None)
    if dr_enabled and callable(set_dr_strength):
        init_dr = (
            min(1.0, start_iter / config.dr_ramp_iters)
            if config.dr_ramp_iters > 0
            else 1.0
        )
        set_dr_strength(init_dr)
    obs = env.reset()
    if parking is not None:
        print(
            "Initial reset phases",
            torch.bincount(env.reset_phase, minlength=8).tolist(),
            flush=True,
        )
    t0 = time.perf_counter()
    last_metrics: dict[str, float] = {}

    obs_buf = torch.zeros((t_steps, n_envs, env.obs_dim), device=device)
    act_buf = torch.zeros((t_steps, n_envs, env.action_dim), device=device)
    logp_buf = torch.zeros((t_steps, n_envs), device=device)
    val_buf = torch.zeros((t_steps, n_envs), device=device)
    mean_buf = torch.zeros((t_steps, n_envs, env.action_dim), device=device)
    std_buf = torch.zeros((t_steps, n_envs, env.action_dim), device=device)
    rew_buf = torch.zeros((t_steps, n_envs), device=device)
    done_buf = torch.zeros((t_steps, n_envs), device=device)

    scales = None
    if config.low_noise_cohort:
        scales = torch.ones(n_envs, 1, device=device)
    freeze_norm = cloning is not None or config.init_load_critic
    for it in range(start_iter, start_iter + config.iterations):
        if groups is not None:
            groups.stage = 1 if stage_unlocked else int(it >= 1000)
        dr_strength: float | None = None
        if dr_enabled and callable(set_dr_strength):
            dr_strength = (
                min(1.0, (it + 1) / config.dr_ramp_iters)
                if config.dr_ramp_iters > 0
                else 1.0
            )
            set_dr_strength(dr_strength)
        if scales is not None:
            quiet, cap = exploration_schedule(it)
            if cloning is not None or config.init_load_critic:
                cap = min(cap, 0.25)
            scales[::4] = quiet
            with torch.no_grad():
                ac.log_std.clamp_(-3.0, math.log(cap))
        task_rew_sum = 0.0
        style_rew_sum = 0.0
        counts = _RolloutCounts(device)
        amp_t_list: list[Tensor] = []
        amp_n_list: list[Tensor] = []
        amp_contexts: list[Tensor] = []

        for step_idx in range(t_steps):
            obs_buf[step_idx] = obs
            if not freeze_norm:
                ac.obs_normalizer.update(
                    torch.cat((obs, mirror_obs(obs))) if mirror else obs
                )
            action, logp, val, mu, sd = ac.act(obs, scales)
            next_obs, task_rew, dones, infos = env.step(action)
            env_steps += n_envs

            amp_s_t = infos["amp_s_t"]
            amp_s_next = infos["amp_s_next"]
            amp_valid = infos.get("amp_valid", ~dones.bool())
            amp_style_scale = infos.get("amp_style_scale")
            stand_style_sub = infos.get("stand_style_sub")
            context = (
                motion_bank.resolve_context(infos["amp_context"])
                if config.amp.contextual
                else None
            )
            hurdle_blend = infos.get("amp_hurdle_blend")
            style_rew = disc.predict_style_reward(
                amp_s_t, amp_s_next, context, hurdle_blend=hurdle_blend
            )
            if config.mirror_augment:
                style_mir = disc.predict_style_reward(
                    mirror_amp_obs(amp_s_t),
                    mirror_amp_obs(amp_s_next),
                    context,
                    hurdle_blend=hurdle_blend,
                )
                style_rew = 0.5 * (style_rew + style_mir)
            if amp_style_scale is not None:
                style_rew = style_rew * amp_style_scale
            if stand_style_sub is not None:
                style_rew = (style_rew + stand_style_sub).clamp(0.0, 1.0)
            total_rew = disc.combine_rewards(task_rew, style_rew)
            if "practice_timeout" in infos:
                # A short practice window is a truncation. Bootstrap before
                # resetting the slot, never from the next episode's observation.
                ids = infos["practice_timeout"]
                if ids.numel():
                    with torch.no_grad():
                        final_obs = infos["practice_final_obs"]
                        x = ac.obs_normalizer.normalize(final_obs)
                        v_final = ac.critic(x).squeeze(-1)
                        if config.mirror_augment:
                            xm = ac.obs_normalizer.normalize(mirror_obs(final_obs))
                            v_final = 0.5 * (v_final + ac.critic(xm).squeeze(-1))
                        total_rew[ids] += config.gamma * v_final

            act_buf[step_idx] = action
            logp_buf[step_idx] = logp
            val_buf[step_idx] = val
            mean_buf[step_idx] = mu
            std_buf[step_idx] = sd
            rew_buf[step_idx] = total_rew
            done_buf[step_idx] = dones.to(dtype=torch.float32)

            if amp_valid.any():
                amp_t_list.append(amp_s_t[amp_valid].detach())
                amp_n_list.append(amp_s_next[amp_valid].detach())
                if context is not None:
                    amp_contexts.append(context[amp_valid])

            task_rew_sum += float(task_rew.mean().item())
            style_rew_sum += float(style_rew.mean().item())
            counts.update(infos, dones)
            obs = next_obs

        with torch.no_grad():
            _, last_val = ac._dist(obs)
            if config.mirror_augment:
                _, last_val_m = ac._dist(mirror_obs(obs))
                last_val = 0.5 * (last_val + last_val_m)
            adv_buf = torch.zeros_like(rew_buf)
            gae = torch.zeros(n_envs, device=device)
            for t in reversed(range(t_steps)):
                next_val = last_val if t == t_steps - 1 else val_buf[t + 1]
                non_term = 1.0 - done_buf[t]
                delta = rew_buf[t] + config.gamma * next_val * non_term - val_buf[t]
                gae = delta + config.gamma * config.lam * non_term * gae
                adv_buf[t] = gae
            ret_buf = adv_buf + val_buf

        flat_obs = obs_buf.reshape(-1, env.obs_dim)
        flat_act = act_buf.reshape(-1, env.action_dim)
        flat_logp = logp_buf.reshape(-1)
        flat_val = val_buf.reshape(-1)
        flat_adv = adv_buf.reshape(-1)
        flat_ret = ret_buf.reshape(-1)
        flat_mu = mean_buf.reshape(-1, env.action_dim)
        flat_sd = std_buf.reshape(-1, env.action_dim)
        flat_adv = (flat_adv - flat_adv.mean()) / (flat_adv.std() + 1e-8)

        total_batch = flat_obs.shape[0]
        mb_size = max(1, total_batch // config.mini_batches)
        flat_act_m = flat_logp_m = flat_val_m = flat_mu_m = flat_sd_m = None
        if config.mirror_augment:
            # Capture theta_old outputs on reflected rollout states and recenter
            # mirrored actions onto mu_old(M(s)) + M(a - mu_old(s)) so the
            # reflected exploration noise stays O(1 sigma) on-policy even on OOD
            # states where mu_old(M(s)) != M(mu_old(s)).
            flat_act_m = torch.empty_like(flat_act)
            flat_logp_m = torch.empty_like(flat_logp)
            flat_val_m = torch.empty_like(flat_val)
            flat_mu_m = torch.empty_like(flat_mu)
            flat_sd_m = torch.empty_like(flat_sd)
            with torch.no_grad():
                for start in range(0, total_batch, mb_size):
                    end = min(start + mb_size, total_batch)
                    sl = slice(start, end)
                    s_mb = (
                        scales[torch.arange(start, end, device=device) % n_envs]
                        if scales is not None
                        else None
                    )
                    dist_m, v_m = ac._dist(mirror_obs(flat_obs[sl]), s_mb)
                    act_m = dist_m.mean + mirror_joints(flat_act[sl] - flat_mu[sl])
                    flat_act_m[sl] = act_m
                    flat_logp_m[sl] = dist_m.log_prob(act_m).sum(dim=-1)
                    flat_val_m[sl] = v_m
                    flat_mu_m[sl] = dist_m.mean
                    flat_sd_m[sl] = dist_m.stddev
        pi_loss_acc = 0.0
        vf_loss_acc = 0.0
        kl_acc = 0.0
        n_mb = 0
        bc_error = torch.zeros((), device=device)
        mirror_error = torch.zeros((), device=device)

        for _ in range(config.epochs):
            perm = torch.randperm(total_batch, device=device)
            for start in range(0, total_batch, mb_size):
                idx = perm[start : start + mb_size]
                mb_scales = scales[idx % n_envs] if scales is not None else None
                new_logp, entropy, new_val, new_mu, new_sd = ac.evaluate(
                    flat_obs[idx],
                    flat_act[idx],
                    # The rollout is flattened time-major, then shuffled.
                    mb_scales,
                )
                ratio = (new_logp - flat_logp[idx]).clamp(-20.0, 20.0).exp()
                surr1 = -flat_adv[idx] * ratio
                surr2 = -flat_adv[idx] * ratio.clamp(
                    1.0 - config.clip_param, 1.0 + config.clip_param
                )
                pi_loss = torch.max(surr1, surr2).mean()

                val_clipped = flat_val[idx] + (new_val - flat_val[idx]).clamp(
                    -config.clip_param, config.clip_param
                )
                vf_loss = torch.max(
                    (new_val - flat_ret[idx]).square(),
                    (val_clipped - flat_ret[idx]).square(),
                ).mean()
                ent_loss = entropy.mean()
                new_mu_m = new_sd_m = None
                if config.mirror_augment:
                    assert (
                        flat_act_m is not None
                        and flat_logp_m is not None
                        and flat_val_m is not None
                        and flat_mu_m is not None
                        and flat_sd_m is not None
                    )
                    new_logp_m, entropy_m, new_val_m, new_mu_m, new_sd_m = (
                        ac.evaluate(
                            mirror_obs(flat_obs[idx]),
                            flat_act_m[idx],
                            mb_scales,
                        )
                    )
                    ratio_m = (
                        (new_logp_m - flat_logp_m[idx]).clamp(-20.0, 20.0).exp()
                    )
                    surr1_m = -flat_adv[idx] * ratio_m
                    surr2_m = -flat_adv[idx] * ratio_m.clamp(
                        1.0 - config.clip_param, 1.0 + config.clip_param
                    )
                    pi_loss = 0.5 * (pi_loss + torch.max(surr1_m, surr2_m).mean())
                    val_clipped_m = flat_val_m[idx] + (
                        new_val_m - flat_val_m[idx]
                    ).clamp(-config.clip_param, config.clip_param)
                    vf_loss_m = torch.max(
                        (new_val_m - flat_ret[idx]).square(),
                        (val_clipped_m - flat_ret[idx]).square(),
                    ).mean()
                    vf_loss = 0.5 * (vf_loss + vf_loss_m)
                    ent_loss = 0.5 * (ent_loss + entropy_m.mean())
                loss = (
                    pi_loss
                    + config.value_loss_coef * vf_loss
                    - config.entropy_coef * ent_loss
                )

                if cloning is not None:
                    bc_loss = cloning.loss(ac.actor, cloning.indices(512))
                    loss = loss + max(0.1, 1.0 - it / 500) * bc_loss
                    bc_error += bc_loss.detach()
                if mirror:
                    if new_mu_m is not None:
                        mismatch = new_mu_m - mirror_joints(new_mu)
                    else:
                        # The minibatch is already shuffled. Use a bounded subset
                        # to regularize the actor only. Keep PPO ratios on-policy.
                        sub = idx[:512]
                        reflected = ac.obs_normalizer.normalize(
                            mirror_obs(flat_obs[sub])
                        )
                        mismatch = ac.actor(reflected) - mirror_joints(
                            new_mu[: len(sub)]
                        )
                    symmetry_loss = mismatch.square().mean()
                    if config.mirror_weight > 0:
                        loss = loss + config.mirror_weight * symmetry_loss
                    mirror_error += symmetry_loss.detach()
                ppo_opt.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(ac.parameters(), config.max_grad_norm)
                ppo_opt.step()
                if config.mirror_augment:
                    with torch.no_grad():
                        ac.log_std.copy_(symmetrize_joint_scale(ac.log_std))

                with torch.no_grad():
                    kl = _gaussian_kl(flat_mu[idx], flat_sd[idx], new_mu, new_sd)
                    if new_mu_m is not None and new_sd_m is not None:
                        assert flat_mu_m is not None and flat_sd_m is not None
                        kl = 0.5 * (
                            kl
                            + _gaussian_kl(
                                flat_mu_m[idx], flat_sd_m[idx], new_mu_m, new_sd_m
                            )
                        )
                    kl_val = float(kl.item())
                    _adjust_ppo_lr(ppo_opt, config, kl_val)

                pi_loss_acc += float(pi_loss.item())
                vf_loss_acc += float(vf_loss.item())
                kl_acc += kl_val
                n_mb += 1

        if scales is not None:
            with torch.no_grad():
                ac.log_std.clamp_(-3.0, math.log(cap))

        # Retain exactly the context used for each valid policy reward.
        if amp_t_list:
            pol_t_all = torch.cat(amp_t_list, dim=0)
            pol_n_all = torch.cat(amp_n_list, dim=0)
            replay.insert(
                pol_t_all,
                pol_n_all,
                torch.cat(amp_contexts) if amp_contexts else None,
            )

        disc_metrics: dict[str, float] = {}
        sampled_contexts: list[Tensor] = []
        if replay.size > 0:
            bsz = min(config.amp.disc_batch_size, replay.size)
            draw = max(1, bsz // 2) if config.mirror_augment else bsz
            for _ in range(config.amp.disc_updates_per_iter):
                if config.amp.contextual:
                    pol_t, pol_n, context = replay.sample_with_context(draw)
                    exp_t, exp_n = motion_bank.sample_context_transitions(context)
                    if config.mirror_augment:
                        context = torch.cat((context, context), dim=0)
                    sampled_contexts.append(context)
                else:
                    context = None
                    pol_t, pol_n = replay.sample(draw)
                    exp_t, exp_n = motion_bank.sample_transitions(
                        draw, category_weights=config.amp.category_weights
                    )
                if config.mirror_augment:
                    pol_t = torch.cat((pol_t, mirror_amp_obs(pol_t)), dim=0)
                    pol_n = torch.cat((pol_n, mirror_amp_obs(pol_n)), dim=0)
                    exp_t = torch.cat((exp_t, mirror_amp_obs(exp_t)), dim=0)
                    exp_n = torch.cat((exp_n, mirror_amp_obs(exp_n)), dim=0)
                disc.normalizer.update(pol_t)
                disc.normalizer.update(exp_t)
                disc_loss, disc_metrics = disc.compute_loss(
                    policy_s_t=pol_t,
                    policy_s_next=pol_n,
                    expert_s_t=exp_t,
                    expert_s_next=exp_n,
                    context=context,
                )
                disc_opt.zero_grad()
                disc_loss.backward()
                nn.utils.clip_grad_norm_(disc.parameters(), config.max_grad_norm)
                disc_opt.step()

        if sampled_contexts:
            sample_counts = torch.bincount(
                torch.cat(sampled_contexts), minlength=len(AMP_CONTEXT_NAMES)
            ).tolist()
            for name, count in zip(AMP_CONTEXT_NAMES, sample_counts, strict=True):
                disc_metrics[f"amp/samples_{name}"] = float(count)

        last_metrics = {
            "iter": float(it + 1),
            "env_steps": float(env_steps),
            "elapsed_s": float(time.perf_counter() - t0),
            "ppo/pi_loss": pi_loss_acc / max(n_mb, 1),
            "ppo/vf_loss": vf_loss_acc / max(n_mb, 1),
            "ppo/kl": kl_acc / max(n_mb, 1),
            "ppo/lr": float(ppo_opt.param_groups[0]["lr"]),
            "reward/task_mean": task_rew_sum / t_steps,
            "reward/style_mean": style_rew_sum / t_steps,
            **counts.metrics(),
            **disc_metrics,
        }
        if scales is not None:
            last_metrics.update(
                {
                    "exploration/quiet_scale": quiet,
                    "exploration/std_cap": cap,
                    "exploration/quiet_std": float(std_buf[:, ::4].mean()),
                    "exploration/all_std": float(std_buf.mean()),
                }
            )
        if parking is not None:
            parking.strength = parking_schedule(it + 1, origin)
            last_metrics["standing/command_mix"] = parking.strength
            extra_metadata["env_options"] = {
                **extra_metadata["env_options"],
                "parking_strength": parking.strength,
            }
        if groups is not None:
            last_metrics["groups/mixed/stage"] = float(groups.stage)
        if dr_strength is not None:
            last_metrics["dr/strength"] = float(dr_strength)
        if cloning is not None:
            last_metrics["bc/replay_mse"] = float(bc_error) / max(n_mb, 1)
        if mirror:
            last_metrics["ppo/mirror_mse"] = float(mirror_error) / max(n_mb, 1)
            last_metrics["ppo/mirror_loss"] = (
                config.mirror_weight * last_metrics["ppo/mirror_mse"]
            )
        if not all(math.isfinite(v) for v in last_metrics.values()):
            raise RuntimeError(
                f"Non-finite AMP-PPO metric at iter {it + 1}: {last_metrics}"
            )

        with (output_dir / "metrics.jsonl").open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(last_metrics) + "\n")

        if on_metrics is not None:
            on_metrics(last_metrics)

        if (it + 1) % config.save_interval == 0:
            _save_amp_checkpoint(
                output_dir / f"model_{it + 1}.pt",
                ac=ac,
                ppo_opt=ppo_opt,
                disc=disc,
                disc_opt=disc_opt,
                config=config,
                completed_iterations=it + 1,
                env_steps=env_steps,
                git_head=git_head,
                manifest_digest=motion_bank.manifest_digest,
                last_metrics=last_metrics,
                extra_metadata=extra_metadata,
            )

    latest = output_dir / "latest.pt"
    _save_amp_checkpoint(
        latest,
        ac=ac,
        ppo_opt=ppo_opt,
        disc=disc,
        disc_opt=disc_opt,
        config=config,
        completed_iterations=start_iter + config.iterations,
        env_steps=env_steps,
        git_head=git_head,
        manifest_digest=motion_bank.manifest_digest,
        last_metrics=last_metrics,
        extra_metadata=extra_metadata,
    )
    return latest
