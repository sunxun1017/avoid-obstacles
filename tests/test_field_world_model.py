import torch
from torch import nn

from embodied_learning.perception.local_sensor_encoding import (
    apply_sensor_noise,
    compute_local_goal_features,
    compute_local_step_delta,
    encode_depth_image,
    encode_lidar_range_image,
)
from embodied_learning.policies.field_world_model import (
    CircularLidarEncoder,
    RecurrentFieldWorldModel,
    RFWMConfig,
    ZeroInitResidualPolicy,
    build_sequence_targets,
    compute_rfwm_loss,
    extend_mlp_first_layer,
    load_rfwm_config,
    pack_field_features,
    postprocess_predicted_field,
    unpack_field_features,
    weighted_field_loss,
)
from embodied_learning.tasks.cat_observation import field_features
from embodied_learning.tasks.cat_rfwm_adapter import (
    CatRFWMAdapter,
    RFWMAdapterConfig,
)


def test_encode_lidar_range_image_and_depth_semantics() -> None:
    distances = torch.full((2, 32 * 128), -1.0, dtype=torch.float32)
    self_hits = torch.zeros_like(distances, dtype=torch.bool)
    ground_hits = torch.zeros_like(distances, dtype=torch.bool)

    distances[0, 0] = 2.5
    distances[0, 1] = 1.0
    ground_hits[0, 1] = True
    distances[0, 2] = 0.4
    self_hits[0, 2] = True
    distances[0, 3] = float("nan")
    distances[1, 10] = 5.5

    img = encode_lidar_range_image(
        distances,
        self_hits=self_hits,
        ground_hits=ground_hits,
        max_range=5.0,
    )
    assert img.shape == (2, 2, 32, 128)
    assert img.dtype == torch.float32
    assert torch.isclose(img[0, 0, 0, 0], torch.tensor(0.5))
    assert img[0, 1, 0, 0] == 1.0
    assert img[0, 0, 0, 1] == 1.0 and img[0, 1, 0, 1] == 0.0
    assert img[0, 0, 0, 2] == 1.0 and img[0, 1, 0, 2] == -1.0
    assert img[0, 1, 0, 3] == -1.0
    assert img[0, 1, 0, 4] == 0.0
    assert img[1, 1, 0, 10] == 0.0

    depth = torch.tensor([[[2.0, 6.0, 0.0, float("nan")], [1.0, 3.0, 4.0, 5.0]]])
    d_img = encode_depth_image(depth, max_range=4.0)
    assert d_img.shape == (1, 2, 2, 4)
    assert torch.isclose(d_img[0, 0, 0, 0], torch.tensor(0.5))
    assert d_img[0, 1, 0, 0] == 1.0
    assert d_img[0, 1, 0, 1] == 0.0
    assert d_img[0, 1, 0, 2] == -1.0
    assert d_img[0, 1, 0, 3] == -1.0

    noisy = apply_sensor_noise(
        d_img,
        range_noise_std=0.02,
        dropout_prob=0.5,
        generator=torch.Generator().manual_seed(7),
    )
    assert noisy.shape == d_img.shape
    assert torch.isfinite(noisy).all()


def test_local_step_delta_and_goal_yaw_invariance() -> None:
    yaw = torch.tensor([0.0, torch.pi / 2.0])
    prev_xy = torch.tensor([[1.0, 2.0], [1.0, 2.0]])
    curr_xy = torch.tensor([[1.5, 2.0], [1.0, 2.5]])
    delta = compute_local_step_delta(
        prev_xy, yaw, curr_xy, yaw + torch.tensor([0.1, 0.1])
    )
    assert torch.allclose(delta[0, :2], torch.tensor([0.5, 0.0]), atol=1e-6)
    assert torch.allclose(delta[1, :2], torch.tensor([0.5, 0.0]), atol=1e-6)
    assert torch.allclose(delta[0, 2:], delta[1, 2:], atol=1e-6)

    goal_xy = torch.tensor([[3.0, 2.0], [1.0, 4.0]])
    goal_feat = compute_local_goal_features(prev_xy, yaw, goal_xy, max_dist=5.0)
    expected = torch.tensor([[2.0, 0.0, 2.0], [2.0, 0.0, 2.0]])
    assert torch.allclose(goal_feat, expected, atol=1e-5)


def test_field_pack_unpack_matches_cat_observation() -> None:
    torch.manual_seed(3)
    gf = torch.randn(4, 11, 3)
    bf = torch.randn(4, 11, 3)
    sdf = torch.randn(4, 11)

    expected = field_features(gf, bf, sdf)
    packed = pack_field_features(gf, bf, sdf)
    assert torch.allclose(packed, expected, atol=1e-6)

    ugf, ubf, usdf = unpack_field_features(packed)
    assert torch.allclose(ugf, gf)
    assert torch.allclose(ubf, bf)
    assert torch.allclose(usdf, sdf)

    far_sdf = torch.full((2, 11), 0.9)
    far_sdf[:, 0] = -0.2
    raw = pack_field_features(gf[:2], torch.ones(2, 11, 3), far_sdf)
    post = postprocess_predicted_field(raw)
    _, post_bf, post_sdf = unpack_field_features(post)
    assert (post_sdf <= 0.5).all() and (post_sdf >= -1.0).all()
    assert torch.allclose(post_bf[:, 0], torch.ones(2, 3) / (3.0**0.5), atol=1e-6)
    assert torch.allclose(post_bf[:, 1:], torch.zeros(2, 10, 3))

    near_boundary_sdf = torch.full((2, 11), 0.49)
    small_noise = torch.full((2, 11, 3), 0.04)
    sub_unit_gf = torch.zeros(2, 11, 3)
    sub_unit_gf[..., 0] = 0.25
    sub_unit_gf[:, 0, 0] = 2.0
    noise_raw = pack_field_features(sub_unit_gf, small_noise, near_boundary_sdf)
    post_gf, noise_bf, _ = unpack_field_features(
        postprocess_predicted_field(noise_raw)
    )
    assert torch.allclose(noise_bf, small_noise)
    assert torch.allclose(post_gf[:, 0, 0], torch.ones(2), atol=1e-6)
    assert torch.allclose(post_gf[:, 1:, 0], torch.full((2, 10), 0.25), atol=1e-6)

    assert RFWMConfig().max_sensor_age_steps == 20
    assert RFWMConfig().free_space_fp_weight == 2.0
    legacy_cfg = load_rfwm_config({"ablation_mode": "full_rfwm"})
    assert legacy_cfg.max_sensor_age_steps == 10
    assert legacy_cfg.free_space_fp_weight == 0.0


def test_rfwm_param_budget_and_step_sequence_parity() -> None:
    enc = CircularLidarEncoder(128)
    n_params = sum(p.numel() for p in enc.parameters())
    assert n_params < 150_000

    batch, steps = 2, 6
    proprio = torch.randn(batch, steps, 88)
    deltas = torch.randn(batch, steps, 4)
    actions = torch.randn(batch, steps, 12)
    scans = torch.randn(batch, steps, 2, 32, 128)
    valid = torch.zeros(batch, steps, dtype=torch.bool)
    valid[:, 0] = True
    valid[1, 3] = True
    ages = torch.rand(batch, steps)

    for mode in ("full_rfwm", "gru_no_wm", "single_frame_mlp"):
        model = RecurrentFieldWorldModel(RFWMConfig(ablation_mode=mode))
        seq_out = model.forward_sequence(
            proprio,
            deltas,
            actions,
            scans,
            valid,
            ages,
            deterministic=True,
        )
        state = model.init_state(batch, torch.device("cpu"))
        step_fields = []
        for t in range(steps):
            out, state = model.step(
                proprio[:, t],
                deltas[:, t],
                scans[:, t],
                valid[:, t],
                ages[:, t],
                state,
                actions=actions[:, t],
                deterministic=True,
            )
            step_fields.append(out.field_pred)
        stacked = torch.stack(step_fields, dim=1)
        assert torch.allclose(seq_out.field_pred, stacked, atol=1e-5)

    depth_model = RecurrentFieldWorldModel(RFWMConfig(sensor_mode="depth"))
    d_out, _ = depth_model.step(
        proprio[:, 0],
        deltas[:, 0],
        torch.randn(batch, 2, 48, 64),
        torch.ones(batch, dtype=torch.bool),
        torch.zeros(batch),
        depth_model.init_state(batch, torch.device("cpu")),
        deterministic=True,
    )
    assert d_out.field_pred.shape == (batch, 77)


def test_rfwm_10hz_cnn_gating_and_prior_selection(monkeypatch) -> None:
    model = RecurrentFieldWorldModel(RFWMConfig(ablation_mode="full_rfwm"))
    calls = {"count": 0, "batch": 0}
    orig_encode = model.encode_sensor

    def tracked_encode(x: torch.Tensor) -> torch.Tensor:
        calls["count"] += 1
        calls["batch"] += x.shape[0]
        return orig_encode(x)

    monkeypatch.setattr(model, "encode_sensor", tracked_encode)
    state = model.init_state(3, torch.device("cpu"))
    proprio = torch.randn(3, 88)
    delta = torch.randn(3, 4)
    age = torch.full((3,), 0.4)
    scans = torch.randn(3, 2, 32, 128)

    out_skip, state = model.step(
        proprio,
        delta,
        scans,
        torch.zeros(3, dtype=torch.bool),
        age,
        state,
        deterministic=True,
    )
    assert calls["count"] == 0
    assert torch.allclose(out_skip.latent, out_skip.prior_mean, atol=1e-6)

    partial_valid = torch.tensor([True, False, False])
    out_mix, _ = model.step(
        proprio,
        delta,
        scans,
        partial_valid,
        torch.zeros(3),
        state,
        deterministic=True,
    )
    assert calls["count"] == 1 and calls["batch"] == 1
    assert torch.allclose(out_mix.latent[0], out_mix.post_mean[0], atol=1e-6)
    assert torch.allclose(out_mix.latent[1:], out_mix.prior_mean[1:], atol=1e-6)


def test_rfwm_loss_near_weighting_dones_masking_and_ablations() -> None:
    cfg = RFWMConfig(ablation_mode="full_rfwm")
    gf = torch.zeros(1, 11, 3)
    gf[:, :, 0] = 0.6
    bf = torch.zeros(1, 11, 3)
    sdf_true = torch.full((1, 11), 0.45)
    sdf_true[:, 3] = 0.05
    target = pack_field_features(gf, bf, sdf_true)

    sdf_near_err = sdf_true.clone()
    sdf_near_err[:, 3] += 0.2
    sdf_far_err = sdf_true.clone()
    sdf_far_err[:, 7] += 0.2
    loss_near, metrics_near = weighted_field_loss(
        pack_field_features(gf, bf, sdf_near_err), target, config=cfg
    )
    loss_far, _ = weighted_field_loss(
        pack_field_features(gf, bf, sdf_far_err), target, config=cfg
    )
    assert loss_near > loss_far
    assert torch.isclose(metrics_near["near_sdf_mae"], torch.tensor(0.2))

    batch, steps = 2, 8
    dones = torch.zeros(batch, steps, dtype=torch.bool)
    dones[0, 3] = True
    targets = build_sequence_targets(
        field_seq=torch.randn(batch, steps, 77),
        root_vel_seq=torch.randn(batch, steps, 3),
        feet_contact_seq=torch.randint(0, 2, (batch, steps, 2)).float(),
        proprio_seq=torch.randn(batch, steps, 85),
        dones=dones,
        horizon_long=5,
    )
    assert targets.wm_next_mask is not None
    assert not targets.wm_next_mask[0, 3]
    assert targets.wm_long_mask is not None
    assert not targets.wm_long_mask[0, :3].any()
    assert targets.wm_long_mask[1, 0]

    model = RecurrentFieldWorldModel(cfg)
    seq_out = model.forward_sequence(
        torch.randn(batch, steps, 88),
        torch.randn(batch, steps, 4),
        torch.randn(batch, steps, 12),
        torch.randn(batch, steps, 2, 32, 128),
        torch.ones(batch, steps, dtype=torch.bool),
        torch.zeros(batch, steps),
        deterministic=False,
    )
    loss, loss_metrics = compute_rfwm_loss(seq_out, targets, config=cfg)
    assert torch.isfinite(loss)
    loss.backward()
    assert any(
        p.grad is not None and p.grad.abs().sum() > 0 for p in model.parameters()
    )
    assert loss_metrics["wm_loss"] > 0 and loss_metrics["kl_loss"] > 0

    for mode in ("gru_no_wm", "single_frame_mlp"):
        ab_cfg = RFWMConfig(ablation_mode=mode)
        ab_model = RecurrentFieldWorldModel(ab_cfg)
        ab_out = ab_model.forward_sequence(
            torch.randn(batch, steps, 88),
            torch.randn(batch, steps, 4),
            torch.randn(batch, steps, 12),
            None,
            torch.zeros(batch, steps, dtype=torch.bool),
            torch.ones(batch, steps),
            deterministic=True,
        )
        ab_loss, ab_metrics = compute_rfwm_loss(ab_out, targets, config=ab_cfg)
        assert torch.isfinite(ab_loss)
        assert ab_metrics["wm_loss"] == 0.0 and ab_metrics["kl_loss"] == 0.0


def test_stage_b_zero_init_equivalence_and_gradients() -> None:
    base_mlp = nn.Sequential(
        nn.Linear(162, 64),
        nn.ELU(),
        nn.Linear(64, 12),
    )
    extended = extend_mlp_first_layer(base_mlp, 37)
    obs = torch.randn(5, 162)
    extra = torch.randn(5, 37)
    with torch.no_grad():
        base_out = base_mlp(obs)
        ext_out = extended(torch.cat((obs, extra), dim=-1))
    assert torch.allclose(base_out, ext_out, atol=1e-6)

    loss = extended(torch.cat((obs, extra), dim=-1)).pow(2).sum()
    loss.backward()
    first_linear = extended[0]
    assert isinstance(first_linear, nn.Linear)
    assert first_linear.weight.grad[:, 162:].abs().sum() > 0

    wrapped = ZeroInitResidualPolicy(base_mlp, base_obs_dim=162, extra_dim=37)
    assert torch.allclose(wrapped(obs, extra), base_out, atol=1e-6)


def test_cat_rfwm_adapter_warmup_50hz_and_reset_isolation() -> None:
    model = RecurrentFieldWorldModel(RFWMConfig(ablation_mode="full_rfwm"))
    adapter = CatRFWMAdapter(
        model,
        num_envs=2,
        device="cpu",
        config=RFWMAdapterConfig(max_sensor_age_steps=10),
    )
    raw_actor = torch.randn(2, 162)
    pos = torch.tensor([[0.0, 0.0], [1.0, 1.0]])
    yaw = torch.zeros(2)
    goal = torch.tensor([[3.0, 0.0], [4.0, 1.0]])
    scans = torch.randn(2, 2, 32, 128)

    warm = adapter.warmup_step(
        raw_actor,
        root_pos_xy=pos,
        root_yaw=yaw,
        goal_xy=goal,
        sensor_image=scans,
        sensor_valid=torch.ones(2, dtype=torch.bool),
    )
    assert warm.field_pred.shape == (2, 77)
    assert (adapter.steps_since_scan == 0).all()

    pos2 = pos + torch.tensor([[0.02, 0.0], [0.02, 0.0]])
    assembled, step_out = adapter.step(
        raw_actor,
        root_pos_xy=pos2,
        root_yaw=yaw,
        goal_xy=goal,
        sensor_image=None,
        sensor_valid=torch.zeros(2, dtype=torch.bool),
    )
    assert assembled.shape == (2, 162)
    assert torch.allclose(assembled[:, :85], raw_actor[:, :85])
    assert adapter.stage_b_extra(step_out).shape == (2, 37)
    assert (adapter.steps_since_scan == 1).all()

    hidden_slot1 = adapter.state.hidden[1].clone()
    adapter.reset(torch.tensor([0], dtype=torch.long))
    assert (adapter.state.hidden[0] == 0.0).all()
    assert torch.allclose(adapter.state.hidden[1], hidden_slot1)
    assert not adapter.has_prev[0] and adapter.has_prev[1]
    assert adapter.steps_since_scan[0] == 10 and adapter.steps_since_scan[1] == 1


def test_weighted_field_loss_penalizes_free_space_false_positives() -> None:
    true_gf = torch.zeros(2, 11, 3)
    true_gf[..., 0] = 0.25
    true_bf = torch.zeros(2, 11, 3)
    true_sdf = torch.full((2, 11), 0.5)
    target = pack_field_features(true_gf, true_bf, true_sdf)

    clean_loss, clean_metrics = weighted_field_loss(
        target, target, config=RFWMConfig(free_space_fp_weight=2.0)
    )
    assert torch.isclose(clean_metrics["free_fp_loss"], torch.tensor(0.0))
    assert torch.isclose(clean_loss, torch.tensor(0.0))

    pred_bf = torch.zeros(2, 11, 3)
    pred_bf[..., 0] = 0.8
    pred_sdf = torch.full((2, 11), 0.15)
    bad_pred = pack_field_features(true_gf, pred_bf, pred_sdf)

    loss_with_fp, metrics_with_fp = weighted_field_loss(
        bad_pred, target, config=RFWMConfig(free_space_fp_weight=2.0)
    )
    loss_no_fp, metrics_no_fp = weighted_field_loss(
        bad_pred, target, config=RFWMConfig(free_space_fp_weight=0.0)
    )
    assert metrics_with_fp["free_fp_loss"] > 0.5
    assert metrics_no_fp["free_fp_loss"] == 0.0
    assert loss_with_fp > loss_no_fp
