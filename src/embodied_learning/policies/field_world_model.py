"""Recurrent Field World Model (RFWM) for ego-centric 3D body-field prediction.

This pure-Torch module implements the circular LiDAR / depth encoders, gated
GRU + light-RSSM latent dynamics, 77-dim CAT potential-field packing/unpacking,
near-obstacle weighted losses, forward world-model losses, and zero-initialized
Stage B policy adapters without importing any simulator package.
"""

from __future__ import annotations

import copy
from dataclasses import dataclass

import torch
from torch import Tensor, nn
from torch.nn import functional as F

FIELD_GROUPS: tuple[tuple[int, ...], ...] = (
    (0,),
    (1,),
    (2,),
    (3, 4),
    (5, 6),
    (7, 8),
    (9, 10),
)
NUM_BODY_POINTS = 11
FIELD_DIM = 77
CRITICAL_BODY_INDICES = (0, 3, 4)
DEFAULT_MAX_SENSOR_AGE_STEPS = 20


def pack_field_features(gf: Tensor, bf: Tensor, sdf: Tensor) -> Tensor:
    """Pack ``(gf, bf, sdf)`` tensors into the 77-dim CAT field layout.

    Args:
        gf: Geodesic guidance vectors of shape ``[..., 11, 3]``.
        bf: Obstacle repulsion vectors of shape ``[..., 11, 3]``.
        sdf: Signed distances of shape ``[..., 11]``.

    Returns:
        Packed tensor of shape ``[..., 77]`` matching ``cat_observation``.

    Raises:
        ValueError: If trailing shapes do not match ``11`` body keypoints.
    """
    if gf.shape[-2:] != (NUM_BODY_POINTS, 3) or bf.shape != gf.shape:
        raise ValueError("gf and bf must have trailing shape [11, 3].")
    if sdf.shape != gf.shape[:-1]:
        raise ValueError("sdf must have trailing shape [11].")
    lead = gf.shape[:-2]
    chunks: list[Tensor] = []
    for ids in FIELD_GROUPS:
        idx = list(ids)
        chunks.append(gf[..., idx, :].reshape(*lead, -1))
        chunks.append(bf[..., idx, :].reshape(*lead, -1))
        chunks.append(sdf[..., idx].reshape(*lead, -1))
    return torch.cat(chunks, dim=-1)


def unpack_field_features(flat: Tensor) -> tuple[Tensor, Tensor, Tensor]:
    """Unpack 77-dim CAT field features back into ``(gf, bf, sdf)``.

    Args:
        flat: Packed field features of shape ``[..., 77]``.

    Returns:
        Tuple ``(gf, bf, sdf)`` with shapes ``[..., 11, 3]``, ``[..., 11, 3]``,
        and ``[..., 11]``.

    Raises:
        ValueError: If ``flat.shape[-1] != 77``.
    """
    if flat.shape[-1] != FIELD_DIM:
        raise ValueError(f"Expected trailing dimension {FIELD_DIM}.")
    lead = flat.shape[:-1]
    gf = flat.new_empty(*lead, NUM_BODY_POINTS, 3)
    bf = flat.new_empty(*lead, NUM_BODY_POINTS, 3)
    sdf = flat.new_empty(*lead, NUM_BODY_POINTS)
    offset = 0
    for ids in FIELD_GROUPS:
        count = len(ids)
        vec_dim = count * 3
        gf[..., list(ids), :] = flat[..., offset : offset + vec_dim].reshape(
            *lead, count, 3
        )
        offset += vec_dim
        bf[..., list(ids), :] = flat[..., offset : offset + vec_dim].reshape(
            *lead, count, 3
        )
        offset += vec_dim
        sdf[..., list(ids)] = flat[..., offset : offset + count]
        offset += count
    return gf, bf, sdf


def postprocess_predicted_field(flat: Tensor) -> Tensor:
    """Apply CAT actor SDF clamping, repulsion masking, and norm ceilings."""
    gf, bf, sdf = unpack_field_features(flat)
    clamped_sdf = sdf.clamp(-1.0, 0.5)
    masked_bf = bf * (clamped_sdf < 0.5)[..., None]
    clamped_gf = gf / gf.norm(dim=-1, keepdim=True).clamp_min(1.0)
    clamped_bf = masked_bf / masked_bf.norm(dim=-1, keepdim=True).clamp_min(1.0)
    return pack_field_features(clamped_gf, clamped_bf, clamped_sdf)


@dataclass(frozen=True)
class RFWMConfig:
    """Architecture and loss hyperparameters for ``RecurrentFieldWorldModel``."""

    sensor_mode: str = "lidar"
    ablation_mode: str = "full_rfwm"
    proprio_dim: int = 88
    delta_dim: int = 4
    action_dim: int = 12
    proprio_pred_dim: int = 52
    sensor_embed_dim: int = 128
    gru_hidden_dim: int = 256
    latent_dim: int = 32
    field_dim: int = FIELD_DIM
    dynamics_dim: int = 5
    horizon_long: int = 10
    max_sensor_age_steps: int = DEFAULT_MAX_SENSOR_AGE_STEPS
    min_latent_std: float = 0.05
    dyn_loss_weight: float = 0.5
    wm_loss_weight: float = 0.5
    kl_loss_weight: float = 0.05
    kl_balance: float = 0.8
    kl_free_bits: float = 1.0
    near_sdf_threshold: float = 0.35
    near_sdf_weight: float = 5.0
    critical_body_weight: float = 3.0
    direction_loss_weight: float = 0.25
    free_space_fp_weight: float = 2.0

    def __post_init__(self) -> None:
        if self.sensor_mode not in ("lidar", "depth"):
            raise ValueError("sensor_mode must be 'lidar' or 'depth'.")
        if self.ablation_mode not in (
            "full_rfwm",
            "gru_no_wm",
            "single_frame_mlp",
        ):
            raise ValueError("Unsupported ablation_mode.")
        if self.field_dim != FIELD_DIM:
            raise ValueError(f"field_dim must be {FIELD_DIM}.")
        if (
            min(
                self.proprio_dim,
                self.delta_dim,
                self.action_dim,
                self.proprio_pred_dim,
                self.sensor_embed_dim,
                self.gru_hidden_dim,
                self.latent_dim,
                self.horizon_long,
                self.max_sensor_age_steps,
            )
            < 1
        ):
            raise ValueError("Dimensions and horizons must be positive.")
        if not (0.0 < self.kl_balance < 1.0):
            raise ValueError("kl_balance must be in (0, 1).")
        if self.min_latent_std <= 0.0:
            raise ValueError("min_latent_std must be positive.")
        if self.free_space_fp_weight < 0.0:
            raise ValueError("free_space_fp_weight must be non-negative.")


def load_rfwm_config(saved_config: dict[str, object]) -> RFWMConfig:
    """Build ``RFWMConfig`` from checkpoint metadata with legacy defaults."""
    cfg_dict = dict(saved_config)
    # Checkpoints saved before max_sensor_age_steps was stored normalized by 10.
    cfg_dict.setdefault("max_sensor_age_steps", 10)
    cfg_dict.setdefault("free_space_fp_weight", 0.0)
    return RFWMConfig(**cfg_dict)  # type: ignore[arg-type]


class _Conv2dSensorEncoder(nn.Module):
    """Lightweight 3-layer 2D CNN with optional horizontal circular padding."""

    def __init__(self, embed_dim: int, *, circular_azimuth: bool) -> None:
        super().__init__()
        self.circular_azimuth = circular_azimuth
        self.conv1 = nn.Conv2d(2, 24, kernel_size=3, stride=2, padding=0)
        self.conv2 = nn.Conv2d(24, 48, kernel_size=3, stride=2, padding=0)
        self.conv3 = nn.Conv2d(48, 64, kernel_size=3, stride=2, padding=0)
        self.pool = nn.AdaptiveAvgPool2d((2, 4))
        self.proj = nn.Linear(64 * 2 * 4, embed_dim)

    def _pad_and_conv(self, x: Tensor, conv: nn.Conv2d) -> Tensor:
        if self.circular_azimuth:
            x = F.pad(x, (1, 1, 0, 0), mode="circular")
            x = F.pad(x, (0, 0, 1, 1), mode="constant", value=0.0)
        else:
            x = F.pad(x, (1, 1, 1, 1), mode="constant", value=0.0)
        return F.elu(conv(x))

    def forward(self, sensor_image: Tensor) -> Tensor:
        if sensor_image.ndim != 4 or sensor_image.shape[1] != 2:
            raise ValueError("sensor_image must have shape [B, 2, H, W].")
        h = self._pad_and_conv(sensor_image, self.conv1)
        h = self._pad_and_conv(h, self.conv2)
        h = self._pad_and_conv(h, self.conv3)
        pooled = self.pool(h).flatten(1)
        return F.elu(self.proj(pooled))


class CircularLidarEncoder(_Conv2dSensorEncoder):
    """Lightweight encoder for spherical ``[B, 2, E, A]`` LiDAR range maps."""

    def __init__(self, embed_dim: int = 128) -> None:
        super().__init__(embed_dim, circular_azimuth=True)


class DepthImageEncoder(_Conv2dSensorEncoder):
    """Lightweight encoder for forward ``[B, 2, H, W]`` depth frames."""

    def __init__(self, embed_dim: int = 128) -> None:
        super().__init__(embed_dim, circular_azimuth=False)


def _make_mlp(in_dim: int, hidden_dim: int, out_dim: int) -> nn.Sequential:
    return nn.Sequential(
        nn.Linear(in_dim, hidden_dim),
        nn.ELU(),
        nn.Linear(hidden_dim, out_dim),
    )


@dataclass
class RFWMState:
    """Recurrent hidden state container across control ticks."""

    hidden: Tensor


@dataclass
class RFWMStepOutput:
    """Outputs emitted by a single 50 Hz RFWM step."""

    field_pred: Tensor
    root_vel_pred: Tensor
    feet_contact_logits: Tensor
    latent: Tensor
    hidden: Tensor
    prior_mean: Tensor
    prior_std: Tensor
    post_mean: Tensor
    post_std: Tensor
    wm_next_proprio: Tensor | None = None
    wm_next_field: Tensor | None = None
    wm_long_field: Tensor | None = None


@dataclass
class RFWMSequenceOutput:
    """Outputs emitted across a sequence ``[B, T, ...]``."""

    field_pred: Tensor
    root_vel_pred: Tensor
    feet_contact_logits: Tensor
    latent: Tensor
    hidden: Tensor
    prior_mean: Tensor
    prior_std: Tensor
    post_mean: Tensor
    post_std: Tensor
    sensor_valid: Tensor
    wm_next_proprio: Tensor
    wm_next_field: Tensor
    wm_long_field: Tensor


@dataclass
class RFWMTargets:
    """Supervised and world-model sequence targets of shape ``[B, T, ...]``."""

    field_target: Tensor
    root_vel_target: Tensor
    feet_contact_target: Tensor
    proprio_delta_target: Tensor | None = None
    next_field_target: Tensor | None = None
    long_field_target: Tensor | None = None
    valid_mask: Tensor | None = None
    wm_next_mask: Tensor | None = None
    wm_long_mask: Tensor | None = None


def build_sequence_targets(
    *,
    field_seq: Tensor,
    root_vel_seq: Tensor,
    feet_contact_seq: Tensor,
    proprio_seq: Tensor,
    dones: Tensor,
    horizon_long: int = 5,
    proprio_pred_dim: int = 52,
) -> RFWMTargets:
    """Construct aligned ``t``, ``t+1``, and ``t+H`` targets respecting ``dones``.

    Args:
        field_seq: True 77-dim field sequence ``[B, T, 77]``.
        root_vel_seq: True root local velocity ``[B, T, 3]``.
        feet_contact_seq: True foot contacts in ``[0, 1]`` of shape ``[B, T, 2]``.
        proprio_seq: Proprioceptive observations of shape ``[B, T, D >= 52]``.
        dones: Boolean episode termination mask of shape ``[B, T]``.
        horizon_long: Long-horizon offset in steps (default 5 = 100 ms).
        proprio_pred_dim: Number of leading proprio dims for 1-step delta loss.

    Returns:
        ``RFWMTargets`` with reset-safe ``wm_next_mask`` and ``wm_long_mask``.
    """
    batch, steps, _ = field_seq.shape
    device = field_seq.device
    if dones.shape != (batch, steps) or dones.dtype != torch.bool:
        raise ValueError("dones must be boolean with shape [B, T].")
    if horizon_long < 1:
        raise ValueError("horizon_long must be >= 1.")

    proprio_delta = torch.zeros(
        batch, steps, proprio_pred_dim, dtype=field_seq.dtype, device=device
    )
    next_field = torch.zeros_like(field_seq)
    long_field = torch.zeros_like(field_seq)
    wm_next_mask = torch.zeros(batch, steps, dtype=torch.bool, device=device)
    wm_long_mask = torch.zeros(batch, steps, dtype=torch.bool, device=device)

    if steps > 1:
        proprio_delta[:, :-1] = (
            proprio_seq[:, 1:, :proprio_pred_dim]
            - proprio_seq[:, :-1, :proprio_pred_dim]
        )
        next_field[:, :-1] = field_seq[:, 1:]
        wm_next_mask[:, :-1] = ~dones[:, :-1]

    if steps > horizon_long:
        long_field[:, :-horizon_long] = field_seq[:, horizon_long:]
        # A multi-step target is invalid if any step in [t, t+H-1] terminated.
        windows = dones.unfold(dimension=1, size=horizon_long, step=1)
        valid_long = ~windows[:, :-1].any(dim=-1)
        wm_long_mask[:, :-horizon_long] = valid_long

    return RFWMTargets(
        field_target=field_seq,
        root_vel_target=root_vel_seq,
        feet_contact_target=feet_contact_seq,
        proprio_delta_target=proprio_delta,
        next_field_target=next_field,
        long_field_target=long_field,
        valid_mask=torch.ones(batch, steps, dtype=torch.bool, device=device),
        wm_next_mask=wm_next_mask,
        wm_long_mask=wm_long_mask,
    )


class RecurrentFieldWorldModel(nn.Module):
    """Ego-centric recurrent latent world model predicting 77-dim CAT fields."""

    def __init__(self, config: RFWMConfig | None = None) -> None:
        super().__init__()
        self.config = config or RFWMConfig()
        cfg = self.config
        if cfg.sensor_mode == "lidar":
            self.sensor_encoder: nn.Module = CircularLidarEncoder(
                cfg.sensor_embed_dim
            )
        else:
            self.sensor_encoder = DepthImageEncoder(cfg.sensor_embed_dim)

        core_in_dim = cfg.proprio_dim + cfg.delta_dim + cfg.sensor_embed_dim + 2
        self.input_proj = _make_mlp(
            core_in_dim, cfg.gru_hidden_dim, cfg.gru_hidden_dim
        )
        if cfg.ablation_mode == "single_frame_mlp":
            self.core: nn.Module = nn.Sequential(
                nn.ELU(),
                nn.Linear(cfg.gru_hidden_dim, cfg.gru_hidden_dim),
                nn.ELU(),
            )
        else:
            self.core = nn.GRUCell(cfg.gru_hidden_dim, cfg.gru_hidden_dim)

        self.prior_net = _make_mlp(cfg.gru_hidden_dim, 128, 2 * cfg.latent_dim)
        self.posterior_net = _make_mlp(
            cfg.gru_hidden_dim + cfg.sensor_embed_dim,
            128,
            2 * cfg.latent_dim,
        )

        feat_dim = cfg.gru_hidden_dim + cfg.latent_dim
        self.field_head = _make_mlp(feat_dim, 256, cfg.field_dim)
        self.dyn_head = _make_mlp(feat_dim, 128, cfg.dynamics_dim)

        wm_in_dim = feat_dim + cfg.action_dim
        self.wm_next_proprio_head = _make_mlp(wm_in_dim, 256, cfg.proprio_pred_dim)
        self.wm_next_field_head = _make_mlp(wm_in_dim, 256, cfg.field_dim)
        self.wm_long_field_head = _make_mlp(wm_in_dim, 256, cfg.field_dim)

    def init_state(
        self,
        batch_size: int,
        device: torch.device | str,
        dtype: torch.dtype = torch.float32,
    ) -> RFWMState:
        """Create a zero-initialized recurrent hidden state for ``batch_size``."""
        hidden = torch.zeros(
            batch_size, self.config.gru_hidden_dim, device=device, dtype=dtype
        )
        return RFWMState(hidden=hidden)

    def encode_sensor(self, sensor_image: Tensor) -> Tensor:
        """Encode a batch of 2-channel sensor frames ``[B, 2, H, W]``."""
        return self.sensor_encoder(sensor_image)

    def _split_gaussian(self, stats: Tensor) -> tuple[Tensor, Tensor]:
        mean, raw_std = stats.chunk(2, dim=-1)
        std = F.softplus(raw_std) + self.config.min_latent_std
        return mean, std

    def _compute_step_from_embed(
        self,
        *,
        proprio: Tensor,
        step_delta: Tensor,
        sensor_embed: Tensor,
        sensor_valid: Tensor,
        sensor_age: Tensor,
        state: RFWMState,
        actions: Tensor | None,
        deterministic: bool,
    ) -> tuple[RFWMStepOutput, RFWMState]:
        cfg = self.config
        valid_f = sensor_valid.to(proprio.dtype)[:, None]
        masked_embed = sensor_embed * valid_f
        age_col = sensor_age.to(proprio.dtype)[:, None]
        core_in = torch.cat(
            (proprio, step_delta, masked_embed, valid_f, age_col), dim=-1
        )
        projected = self.input_proj(core_in)

        if cfg.ablation_mode == "single_frame_mlp":
            hidden = self.core(projected)
            next_state = RFWMState(hidden=torch.zeros_like(state.hidden))
        else:
            hidden = self.core(projected, state.hidden)
            next_state = RFWMState(hidden=hidden)

        if cfg.ablation_mode == "full_rfwm":
            prior_mean, prior_std = self._split_gaussian(self.prior_net(hidden))
            if sensor_valid.any():
                post_in = torch.cat((hidden, masked_embed), dim=-1)
                post_mean, post_std = self._split_gaussian(
                    self.posterior_net(post_in)
                )
            else:
                post_mean, post_std = prior_mean, prior_std
            mean = torch.where(valid_f > 0.5, post_mean, prior_mean)
            std = torch.where(valid_f > 0.5, post_std, prior_std)
            if deterministic:
                latent = mean
            else:
                latent = mean + std * torch.randn_like(std)
        else:
            zeros = hidden.new_zeros(hidden.shape[0], cfg.latent_dim)
            ones = hidden.new_ones(hidden.shape[0], cfg.latent_dim)
            prior_mean = post_mean = latent = zeros
            prior_std = post_std = ones

        feat = torch.cat((hidden, latent), dim=-1)
        field_pred = self.field_head(feat)
        dyn_pred = self.dyn_head(feat)
        root_vel_pred = dyn_pred[:, :3]
        feet_contact_logits = dyn_pred[:, 3:]

        wm_next_proprio = None
        wm_next_field = None
        wm_long_field = None
        if actions is not None:
            wm_in = torch.cat((feat, actions), dim=-1)
            wm_next_proprio = self.wm_next_proprio_head(wm_in)
            wm_next_field = self.wm_next_field_head(wm_in)
            wm_long_field = self.wm_long_field_head(wm_in)

        out = RFWMStepOutput(
            field_pred=field_pred,
            root_vel_pred=root_vel_pred,
            feet_contact_logits=feet_contact_logits,
            latent=latent,
            hidden=hidden,
            prior_mean=prior_mean,
            prior_std=prior_std,
            post_mean=post_mean,
            post_std=post_std,
            wm_next_proprio=wm_next_proprio,
            wm_next_field=wm_next_field,
            wm_long_field=wm_long_field,
        )
        return out, next_state

    def step(
        self,
        proprio: Tensor,
        step_delta: Tensor,
        sensor_image: Tensor | None,
        sensor_valid: Tensor,
        sensor_age: Tensor,
        state: RFWMState,
        *,
        actions: Tensor | None = None,
        deterministic: bool = True,
    ) -> tuple[RFWMStepOutput, RFWMState]:
        """Advance one 50 Hz step, gating CNN execution by ``sensor_valid``.

        Args:
            proprio: Ego-frame proprioception + goal features ``[B, 88]``.
            step_delta: Short-horizon odometry delta ``[B, 4]``.
            sensor_image: Optional 2-channel sensor frame ``[B, 2, H, W]``.
            sensor_valid: Boolean mask ``[B]`` indicating fresh sensor frames.
            sensor_age: Normalized age since last scan ``[B]`` in ``[0, 1]``.
            state: Previous recurrent hidden state.
            actions: Optional executed action ``[B, 12]`` for forward WM heads.
            deterministic: Whether to use distribution means instead of sampling.

        Returns:
            Tuple ``(step_output, next_state)``.
        """
        batch = proprio.shape[0]
        if sensor_valid.shape != (batch,) or sensor_valid.dtype != torch.bool:
            raise ValueError("sensor_valid must be boolean with shape [B].")
        if sensor_age.shape != (batch,):
            raise ValueError("sensor_age must have shape [B].")

        embed = proprio.new_zeros(batch, self.config.sensor_embed_dim)
        if sensor_image is not None and sensor_valid.any():
            if sensor_valid.all():
                embed = self.encode_sensor(sensor_image)
            else:
                embed[sensor_valid] = self.encode_sensor(sensor_image[sensor_valid])

        return self._compute_step_from_embed(
            proprio=proprio,
            step_delta=step_delta,
            sensor_embed=embed,
            sensor_valid=sensor_valid,
            sensor_age=sensor_age,
            state=state,
            actions=actions,
            deterministic=deterministic,
        )

    def forward_sequence(
        self,
        proprio: Tensor,
        step_delta: Tensor,
        actions: Tensor,
        sensor_image: Tensor | None,
        sensor_valid: Tensor,
        sensor_age: Tensor,
        *,
        initial_state: RFWMState | None = None,
        deterministic: bool = False,
    ) -> RFWMSequenceOutput:
        """Roll the recurrent world model over a batch of sequences ``[B, T]``."""
        batch, steps, _ = proprio.shape
        if sensor_valid.shape != (batch, steps):
            raise ValueError("sensor_valid must have shape [B, T].")
        if sensor_age.shape != (batch, steps):
            raise ValueError("sensor_age must have shape [B, T].")

        state = initial_state or self.init_state(
            batch, proprio.device, proprio.dtype
        )
        embeds = proprio.new_zeros(batch, steps, self.config.sensor_embed_dim)
        if sensor_image is not None and sensor_valid.any():
            valid_frames = sensor_image[sensor_valid]
            embeds[sensor_valid] = self.encode_sensor(valid_frames)

        step_outputs: list[RFWMStepOutput] = []
        for idx in range(steps):
            out, state = self._compute_step_from_embed(
                proprio=proprio[:, idx],
                step_delta=step_delta[:, idx],
                sensor_embed=embeds[:, idx],
                sensor_valid=sensor_valid[:, idx],
                sensor_age=sensor_age[:, idx],
                state=state,
                actions=actions[:, idx],
                deterministic=deterministic,
            )
            step_outputs.append(out)

        return RFWMSequenceOutput(
            field_pred=torch.stack([o.field_pred for o in step_outputs], dim=1),
            root_vel_pred=torch.stack(
                [o.root_vel_pred for o in step_outputs], dim=1
            ),
            feet_contact_logits=torch.stack(
                [o.feet_contact_logits for o in step_outputs], dim=1
            ),
            latent=torch.stack([o.latent for o in step_outputs], dim=1),
            hidden=torch.stack([o.hidden for o in step_outputs], dim=1),
            prior_mean=torch.stack([o.prior_mean for o in step_outputs], dim=1),
            prior_std=torch.stack([o.prior_std for o in step_outputs], dim=1),
            post_mean=torch.stack([o.post_mean for o in step_outputs], dim=1),
            post_std=torch.stack([o.post_std for o in step_outputs], dim=1),
            sensor_valid=sensor_valid,
            wm_next_proprio=torch.stack(
                [
                    o.wm_next_proprio
                    for o in step_outputs
                    if o.wm_next_proprio is not None
                ],
                dim=1,
            ),
            wm_next_field=torch.stack(
                [
                    o.wm_next_field
                    for o in step_outputs
                    if o.wm_next_field is not None
                ],
                dim=1,
            ),
            wm_long_field=torch.stack(
                [
                    o.wm_long_field
                    for o in step_outputs
                    if o.wm_long_field is not None
                ],
                dim=1,
            ),
        )


def _body_weights(
    sdf_true: Tensor,
    *,
    config: RFWMConfig,
) -> Tensor:
    """Compute per-keypoint near-obstacle importance weights."""
    body_w = sdf_true.new_ones(NUM_BODY_POINTS)
    for idx in CRITICAL_BODY_INDICES:
        body_w[idx] = config.critical_body_weight
    near = (sdf_true < config.near_sdf_threshold).to(sdf_true.dtype)
    return body_w * (1.0 + config.near_sdf_weight * near)


def _masked_mean(values: Tensor, mask: Tensor | None) -> Tensor:
    if mask is None:
        return values.mean()
    m = mask.to(values.dtype)
    while m.ndim < values.ndim:
        m = m.unsqueeze(-1)
    denom = m.sum().clamp_min(1.0)
    return (values * m).sum() / denom


def weighted_field_loss(
    pred_77: Tensor,
    target_77: Tensor,
    *,
    mask: Tensor | None = None,
    config: RFWMConfig | None = None,
) -> tuple[Tensor, dict[str, Tensor]]:
    """Compute near-obstacle weighted Huber + cosine loss on 77-dim fields."""
    cfg = config or RFWMConfig()
    pred_gf, pred_bf, pred_sdf = unpack_field_features(pred_77)
    true_gf, true_bf, true_sdf = unpack_field_features(target_77)

    weights = _body_weights(true_sdf, config=cfg)
    sdf_err = F.smooth_l1_loss(pred_sdf, true_sdf, beta=0.05, reduction="none")
    gf_err = F.smooth_l1_loss(pred_gf, true_gf, beta=0.05, reduction="none").mean(
        dim=-1
    )
    bf_err = F.smooth_l1_loss(pred_bf, true_bf, beta=0.05, reduction="none").mean(
        dim=-1
    )
    reg_loss = _masked_mean(weights * (sdf_err + gf_err + bf_err), mask)

    gf_norm = true_gf.norm(dim=-1)
    gf_active = gf_norm > 0.05
    if mask is not None:
        gf_active = gf_active & mask.unsqueeze(-1)
    gf_cos = F.cosine_similarity(pred_gf, true_gf, dim=-1)
    gf_dir_loss = _masked_mean(1.0 - gf_cos, gf_active)

    bf_active = (true_sdf < 0.5) & (true_bf.norm(dim=-1) > 0.05)
    if mask is not None:
        bf_active = bf_active & mask.unsqueeze(-1)
    bf_cos = F.cosine_similarity(pred_bf, true_bf, dim=-1)
    bf_dir_loss = _masked_mean(1.0 - bf_cos, bf_active)

    total = reg_loss + cfg.direction_loss_weight * (gf_dir_loss + bf_dir_loss)

    free_mask = true_sdf >= 0.495
    if mask is not None:
        free_mask = free_mask & mask.unsqueeze(-1)
    if cfg.free_space_fp_weight > 0.0 and free_mask.any():
        fp_sdf = F.relu(0.495 - pred_sdf)
        fp_bf = pred_bf.norm(dim=-1)
        free_fp_loss = _masked_mean(fp_sdf + fp_bf, free_mask)
        total = total + cfg.free_space_fp_weight * free_fp_loss
    else:
        free_fp_loss = pred_77.new_zeros(())

    with torch.no_grad():
        crit = list(CRITICAL_BODY_INDICES)
        near_crit = true_sdf[..., crit] < cfg.near_sdf_threshold
        if mask is not None:
            near_crit = near_crit & mask.unsqueeze(-1)
        abs_sdf_err = (pred_sdf[..., crit] - true_sdf[..., crit]).abs()
        near_sdf_mae = _masked_mean(abs_sdf_err, near_crit)
        if gf_active.any():
            angles = torch.rad2deg(torch.acos(gf_cos[gf_active].clamp(-1.0, 1.0)))
            gf_angle_median = angles.median()
        else:
            gf_angle_median = pred_77.new_zeros(())

    metrics = {
        "field_loss": total.detach(),
        "near_sdf_mae": near_sdf_mae,
        "gf_angle_deg_median": gf_angle_median,
        "free_fp_loss": free_fp_loss.detach(),
    }
    return total, metrics


def _diag_gaussian_kl(
    q_mean: Tensor, q_std: Tensor, p_mean: Tensor, p_std: Tensor
) -> Tensor:
    var_ratio = (q_std / p_std) ** 2
    mean_diff = ((q_mean - p_mean) / p_std) ** 2
    kl_per_dim = 0.5 * (
        var_ratio + mean_diff - 1.0 - 2.0 * (torch.log(q_std) - torch.log(p_std))
    )
    return kl_per_dim.sum(dim=-1)


def compute_rfwm_loss(
    seq_out: RFWMSequenceOutput,
    targets: RFWMTargets,
    *,
    config: RFWMConfig | None = None,
) -> tuple[Tensor, dict[str, Tensor]]:
    """Compute full Stage A training loss with near-field, WM, and KL terms."""
    cfg = config or RFWMConfig()
    valid = targets.valid_mask
    pf_loss, metrics = weighted_field_loss(
        seq_out.field_pred, targets.field_target, mask=valid, config=cfg
    )

    vel_err = F.mse_loss(
        seq_out.root_vel_pred, targets.root_vel_target, reduction="none"
    ).mean(dim=-1)
    contact_err = F.binary_cross_entropy_with_logits(
        seq_out.feet_contact_logits,
        targets.feet_contact_target,
        reduction="none",
    ).mean(dim=-1)
    dyn_loss = _masked_mean(vel_err + contact_err, valid)
    total = pf_loss + cfg.dyn_loss_weight * dyn_loss

    wm_loss = pf_loss.new_zeros(())
    kl_loss = pf_loss.new_zeros(())
    if cfg.ablation_mode == "full_rfwm":
        wm_terms: list[Tensor] = []
        if (
            targets.proprio_delta_target is not None
            and targets.wm_next_mask is not None
        ):
            p_err = F.smooth_l1_loss(
                seq_out.wm_next_proprio,
                targets.proprio_delta_target,
                beta=0.1,
                reduction="none",
            ).mean(dim=-1)
            wm_terms.append(_masked_mean(p_err, targets.wm_next_mask))
        if (
            targets.next_field_target is not None
            and targets.wm_next_mask is not None
        ):
            nf_loss, _ = weighted_field_loss(
                seq_out.wm_next_field,
                targets.next_field_target,
                mask=targets.wm_next_mask,
                config=cfg,
            )
            wm_terms.append(nf_loss)
        if (
            targets.long_field_target is not None
            and targets.wm_long_mask is not None
        ):
            lf_loss, _ = weighted_field_loss(
                seq_out.wm_long_field,
                targets.long_field_target,
                mask=targets.wm_long_mask,
                config=cfg,
            )
            wm_terms.append(0.5 * lf_loss)
        if wm_terms:
            wm_loss = sum(wm_terms, pf_loss.new_zeros(()))
            total = total + cfg.wm_loss_weight * wm_loss

        kl_mask = seq_out.sensor_valid
        if valid is not None:
            kl_mask = kl_mask & valid
        kl_prior = _diag_gaussian_kl(
            seq_out.post_mean.detach(),
            seq_out.post_std.detach(),
            seq_out.prior_mean,
            seq_out.prior_std,
        )
        kl_post = _diag_gaussian_kl(
            seq_out.post_mean,
            seq_out.post_std,
            seq_out.prior_mean.detach(),
            seq_out.prior_std.detach(),
        )
        bal = cfg.kl_balance
        kl_raw = bal * kl_prior + (1.0 - bal) * kl_post
        kl_free = kl_raw.clamp_min(cfg.kl_free_bits)
        kl_loss = _masked_mean(kl_free, kl_mask)
        total = total + cfg.kl_loss_weight * kl_loss

    metrics.update(
        {
            "total_loss": total.detach(),
            "dyn_loss": dyn_loss.detach(),
            "wm_loss": wm_loss.detach(),
            "kl_loss": kl_loss.detach(),
        }
    )
    return total, metrics


def build_zero_init_extended_linear(
    base_linear: nn.Linear,
    extra_dim: int,
) -> nn.Linear:
    """Expand a ``Linear`` layer with zero-initialized columns for Stage B."""
    if extra_dim < 1:
        raise ValueError("extra_dim must be >= 1.")
    has_bias = base_linear.bias is not None
    extended = nn.Linear(
        base_linear.in_features + extra_dim,
        base_linear.out_features,
        bias=has_bias,
        device=base_linear.weight.device,
        dtype=base_linear.weight.dtype,
    )
    with torch.no_grad():
        extended.weight[:, : base_linear.in_features].copy_(base_linear.weight)
        extended.weight[:, base_linear.in_features :].zero_()
        if has_bias and base_linear.bias is not None and extended.bias is not None:
            extended.bias.copy_(base_linear.bias)
    return extended


def extend_mlp_first_layer(
    base_mlp: nn.Sequential,
    extra_dim: int,
) -> nn.Sequential:
    """Clone an ``nn.Sequential`` MLP and zero-extend its first ``Linear``."""
    cloned = copy.deepcopy(base_mlp)
    for idx, module in enumerate(cloned):
        if isinstance(module, nn.Linear):
            cloned[idx] = build_zero_init_extended_linear(module, extra_dim)
            return cloned
    raise ValueError("base_mlp does not contain an nn.Linear layer.")


class ZeroInitResidualPolicy(nn.Module):
    """Wrap any base actor with a zero-initialized latent residual branch."""

    def __init__(
        self,
        base_actor: nn.Module,
        *,
        base_obs_dim: int = 162,
        extra_dim: int = 37,
        action_dim: int = 12,
        hidden_dim: int = 128,
    ) -> None:
        super().__init__()
        self.base_actor = base_actor
        self.base_obs_dim = base_obs_dim
        self.extra_dim = extra_dim
        self.residual = nn.Sequential(
            nn.Linear(base_obs_dim + extra_dim, hidden_dim),
            nn.ELU(),
            nn.Linear(hidden_dim, action_dim),
        )
        last = self.residual[-1]
        if isinstance(last, nn.Linear):
            nn.init.zeros_(last.weight)
            if last.bias is not None:
                nn.init.zeros_(last.bias)

    def forward(self, obs_base: Tensor, extra_latent: Tensor) -> Tensor:
        """Return ``base_actor(obs_base) + residual(cat(obs_base, extra))``."""
        if obs_base.shape[-1] != self.base_obs_dim:
            raise ValueError(f"obs_base must have trailing dim {self.base_obs_dim}.")
        if extra_latent.shape[-1] != self.extra_dim:
            raise ValueError(
                f"extra_latent must have trailing dim {self.extra_dim}."
            )
        base_out = self.base_actor(obs_base)
        res_in = torch.cat((obs_base, extra_latent), dim=-1)
        return base_out + self.residual(res_in)
