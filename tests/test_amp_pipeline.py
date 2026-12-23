"""Unit tests for Phase 0 & Phase 1 29-DoF AMP + GPU potential-field pipeline."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest
import torch

from embodied_learning.algorithms.amp import (
    AmpConfig,
    AmpDiscriminator,
    AmpReplayBuffer,
)
from embodied_learning.data.amp_features import (
    AMP_FRAME_DIM,
    AMP_JOINT_DIM,
    AMP_KEY_BODY_NAMES,
    extract_amp_observation,
    quat_rotate_wxyz,
)
from embodied_learning.data.amp_motion_bank import (
    AmpClipMetadata,
    AmpMotionBank,
    save_amp_clip_npz,
    write_amp_manifest,
)
from embodied_learning.perception.voxel_heightmap import (
    CEIL_HEIGHTMAP_DIM,
    GROUND_HEIGHTMAP_DIM,
    VoxelHeightmapBank,
    rebuild_voxel_foot_guidance,
)
from embodied_learning.robots.g1 import CAT_JOINT_NAMES
from embodied_learning.simulators.mjlab.amp_control import WholeBodyJointController
from embodied_learning.tasks.cat_amp_reward import (
    AmpFieldRewardInputs,
    aggregate_amp_field_task_reward,
    compute_amp_field_task_terms,
)


def _quat_mul_wxyz(q1: torch.Tensor, q2: torch.Tensor) -> torch.Tensor:
    w1, x1, y1, z1 = q1.unbind(-1)
    w2, x2, y2, z2 = q2.unbind(-1)
    return torch.stack(
        [
            w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
            w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
            w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
            w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
        ],
        dim=-1,
    )


def test_amp_observation_xy_and_yaw_invariance() -> None:
    torch.manual_seed(0)
    batch = 8
    q = torch.randn(batch, AMP_JOINT_DIM)
    dq = torch.randn(batch, AMP_JOINT_DIM)
    root_pos = torch.randn(batch, 3)
    root_pos[:, 2] = 0.78
    root_quat = torch.randn(batch, 4)
    root_quat = root_quat / root_quat.norm(dim=-1, keepdim=True)
    root_lin = torch.randn(batch, 3)
    root_ang = torch.randn(batch, 3)
    key_pos = root_pos.unsqueeze(1) + torch.randn(batch, len(AMP_KEY_BODY_NAMES), 3)

    obs_a = extract_amp_observation(
        joint_pos=q,
        joint_vel=dq,
        root_pos_w=root_pos,
        root_quat_wxyz=root_quat,
        root_lin_vel_w=root_lin,
        root_ang_vel_w=root_ang,
        key_body_pos_w=key_pos,
    )
    assert obs_a.shape == (batch, AMP_FRAME_DIM)

    # Apply arbitrary global XY shift and global Z-yaw rotation.
    yaw = torch.tensor(1.234)
    q_yaw = torch.tensor(
        [math.cos(yaw / 2.0), 0.0, 0.0, math.sin(yaw / 2.0)], dtype=torch.float32
    ).expand(batch, 4)
    xy_shift = torch.tensor([5.5, -3.2, 0.0], dtype=torch.float32)

    rot_root_pos = quat_rotate_wxyz(q_yaw, root_pos) + xy_shift
    rot_root_quat = _quat_mul_wxyz(q_yaw, root_quat)
    rot_lin = quat_rotate_wxyz(q_yaw, root_lin)
    rot_ang = quat_rotate_wxyz(q_yaw, root_ang)
    rot_key_pos = (
        quat_rotate_wxyz(
            q_yaw.unsqueeze(1).expand(-1, len(AMP_KEY_BODY_NAMES), -1), key_pos
        )
        + xy_shift
    )

    obs_b = extract_amp_observation(
        joint_pos=q,
        joint_vel=dq,
        root_pos_w=rot_root_pos,
        root_quat_wxyz=rot_root_quat,
        root_lin_vel_w=rot_lin,
        root_ang_vel_w=rot_ang,
        key_body_pos_w=rot_key_pos,
    )
    assert torch.allclose(obs_a, obs_b, atol=1e-5, rtol=1e-5)


def test_amp_motion_bank_roundtrip_and_balanced_sampling(tmp_path: Path) -> None:
    clips_meta: list[AmpClipMetadata] = []
    specs = [
        ("walk_long", "locomotion", "bipedal", 200, 0.0),
        ("duck_short", "overhead", "bipedal", 10, 1.0),
        ("dodge_short", "dodge", "bipedal", 10, 2.0),
    ]
    for clip_id, category, contact, n_frames, marker in specs:
        amp_obs = np.full((n_frames, AMP_FRAME_DIM), marker, dtype=np.float32)
        zeros_q = np.zeros((n_frames, AMP_JOINT_DIM), dtype=np.float32)
        root_pos = np.zeros((n_frames, 3), dtype=np.float32)
        root_pos[:, 2] = 0.75
        root_quat = np.zeros((n_frames, 4), dtype=np.float32)
        root_quat[:, 0] = 1.0
        rel = Path("clips") / f"{clip_id}.npz"
        save_amp_clip_npz(
            tmp_path / rel,
            amp_obs=amp_obs,
            joint_pos=zeros_q,
            joint_vel=zeros_q,
            root_pos_w=root_pos,
            root_quat_wxyz=root_quat,
            root_lin_vel_w=np.zeros((n_frames, 3), dtype=np.float32),
            root_ang_vel_w=np.zeros((n_frames, 3), dtype=np.float32),
            fps=50.0,
        )
        clips_meta.append(
            AmpClipMetadata(
                clip_id=clip_id,
                path=rel.as_posix(),
                category=category,
                contact_type=contact,
                num_frames=n_frames,
                fps=50.0,
                source="synthetic_test",
            )
        )

    manifest = tmp_path / "manifest.json"
    digest = write_amp_manifest(manifest, clips_meta)
    bank = AmpMotionBank.from_manifest(manifest, device="cpu")
    assert bank.manifest_digest == digest
    assert bank.num_transitions == (200 - 1) + (10 - 1) + (10 - 1)

    gen = torch.Generator().manual_seed(42)
    s_t, s_next = bank.sample_transitions(
        3000,
        category_weights={"locomotion": 0.2, "overhead": 0.4, "dodge": 0.4},
        generator=gen,
    )
    assert s_t.shape == (3000, AMP_FRAME_DIM)
    assert s_next.shape == (3000, AMP_FRAME_DIM)
    # Marker column 0 identifies which category each sample came from.
    overhead_frac = float((s_t[:, 0] == 1.0).float().mean().item())
    dodge_frac = float((s_t[:, 0] == 2.0).float().mean().item())
    assert 0.34 < overhead_frac < 0.46
    assert 0.34 < dodge_frac < 0.46

    ref = bank.sample_reference_states(16, generator=gen)
    assert ref["joint_pos"].shape == (16, AMP_JOINT_DIM)
    assert ref["root_quat_wxyz"].shape == (16, 4)


def test_amp_discriminator_loss_and_checkpoint_roundtrip() -> None:
    torch.manual_seed(7)
    cfg = AmpConfig(
        frame_dim=AMP_FRAME_DIM,
        disc_hidden_dims=(64, 32),
        grad_penalty_weight=10.0,
        input_noise_std=0.025,
    )
    disc = AmpDiscriminator(cfg)
    buf = AmpReplayBuffer(capacity=64, frame_dim=AMP_FRAME_DIM, device="cpu")

    expert_s0 = torch.randn(32, AMP_FRAME_DIM) + 1.0
    expert_s1 = expert_s0 + 0.05 * torch.randn(32, AMP_FRAME_DIM)
    policy_s0 = torch.randn(80, AMP_FRAME_DIM) - 1.0
    policy_s1 = policy_s0 + 0.05 * torch.randn(80, AMP_FRAME_DIM)

    buf.insert(policy_s0, policy_s1)
    assert buf.size == 64
    pol_t, pol_n = buf.sample(32)

    disc.normalizer.update(expert_s0)
    disc.normalizer.update(pol_t)

    opt = torch.optim.Adam(disc.parameters(), lr=1e-3)
    loss0, metrics0 = disc.compute_loss(
        policy_s_t=pol_t,
        policy_s_next=pol_n,
        expert_s_t=expert_s0,
        expert_s_next=expert_s1,
    )
    assert torch.isfinite(loss0)
    assert metrics0["amp/grad_pen"] >= 0.0

    for _ in range(15):
        opt.zero_grad()
        loss, _ = disc.compute_loss(
            policy_s_t=pol_t,
            policy_s_next=pol_n,
            expert_s_t=expert_s0,
            expert_s_next=expert_s1,
        )
        loss.backward()
        opt.step()

    r_exp = disc.predict_style_reward(expert_s0, expert_s1)
    r_pol = disc.predict_style_reward(pol_t, pol_n)
    assert (r_exp >= 0.0).all() and (r_exp <= 1.0).all()
    assert (r_pol >= 0.0).all() and (r_pol <= 1.0).all()
    assert float(r_exp.mean().item()) > float(r_pol.mean().item())

    # Checkpoint state_dict restores normalizer buffers exactly.
    restored = AmpDiscriminator(cfg)
    restored.load_state_dict(disc.state_dict())
    assert torch.allclose(
        disc.predict_style_reward(expert_s0, expert_s1),
        restored.predict_style_reward(expert_s0, expert_s1),
        atol=1e-6,
    )


def test_whole_body_controller_and_amp_field_reward() -> None:
    reversed_names = list(reversed(CAT_JOINT_NAMES))
    lower = torch.full((29,), -2.0)
    upper = torch.full((29,), 2.0)
    ctrl = WholeBodyJointController(
        reversed_names, lower, upper, num_envs=4, device="cpu"
    )
    actions = torch.ones(4, 29) * 0.5
    ctrl.process_action(actions)
    assert torch.all(ctrl.targets >= -2.0) and torch.all(ctrl.targets <= 2.0)
    torques = ctrl.compute_torques(
        torch.zeros(4, 29), torch.zeros(4, 29), rfi=torch.zeros(4, 29)
    )
    assert torques.shape == (4, 29)
    assert torch.all(torques.abs() <= ctrl.limits + 1e-5)

    # Check AMP field task reward responds monotonically to head clearance.
    base_inputs = dict(
        root_vel_w=torch.tensor([[0.6, 0.0, 0.0], [0.6, 0.0, 0.0]]),
        root_field_dir_w=torch.tensor([[1.0, 0.0, 0.0], [1.0, 0.0, 0.0]]),
        target_speed_m_s=torch.tensor([0.6, 0.6]),
        head_sdf_m=torch.tensor([0.20, 0.02]),
        feet_sdf_m=torch.full((2, 2), 0.15),
        hands_sdf_m=torch.full((2, 2), 0.15),
        knees_sdf_m=torch.full((2, 2), 0.15),
        shoulders_sdf_m=torch.full((2, 2), 0.15),
        joint_pos=torch.zeros(2, 29),
        soft_lower=lower,
        soft_upper=upper,
        torques=torch.zeros(2, 29),
        actions=torch.zeros(2, 29),
        last_actions=torch.zeros(2, 29),
        last_last_actions=torch.zeros(2, 29),
        obstacle_collision=torch.tensor([0.0, 1.0]),
    )
    terms = compute_amp_field_task_terms(AmpFieldRewardInputs(**base_inputs))
    rew = aggregate_amp_field_task_reward(terms, dt=0.02)
    assert float(rew[0].item()) > float(rew[1].item())


def test_amp_ppo_train_and_resume_synthetic(tmp_path: Path) -> None:
    from embodied_learning.algorithms.amp_ppo import (
        AmpPpoConfig,
        load_amp_policy,
        train_amp_ppo,
    )

    class _DummyAmpEnv:
        def __init__(self) -> None:
            self.num_envs = 8
            self.obs_dim = 16
            self.action_dim = 6
            self.device = torch.device("cpu")
            self._step = 0

        def reset(self) -> torch.Tensor:
            self._step = 0
            return torch.zeros(self.num_envs, self.obs_dim)

        def step(self, actions: torch.Tensor):
            self._step += 1
            obs = torch.randn(self.num_envs, self.obs_dim)
            rew = torch.ones(self.num_envs) * 0.2
            dones = torch.zeros(self.num_envs, dtype=torch.bool)
            if self._step % 5 == 0:
                dones[0] = True
            amp_t = torch.randn(self.num_envs, AMP_FRAME_DIM)
            amp_n = amp_t + 0.05 * torch.randn(self.num_envs, AMP_FRAME_DIM)
            return (
                obs,
                rew,
                dones,
                {
                    "amp_s_t": amp_t,
                    "amp_s_next": amp_n,
                    "amp_valid": ~dones,
                    "amp_style_scale": torch.full((self.num_envs,), 0.8),
                    "stand_style_sub": torch.full((self.num_envs,), 0.1),
                    "reached_goal": torch.zeros(self.num_envs, dtype=torch.bool),
                    "settled_stand": dones.clone(),
                    "obstacle_collision": torch.zeros(
                        self.num_envs, dtype=torch.bool
                    ),
                    "fall": torch.zeros(self.num_envs, dtype=torch.bool),
                },
            )

    s_t = torch.randn(64, AMP_FRAME_DIM)
    s_n = s_t + 0.05 * torch.randn(64, AMP_FRAME_DIM)
    cat_ids = torch.zeros(64, dtype=torch.int64)
    bank = AmpMotionBank(
        s_t=s_t,
        s_next=s_n,
        category_ids=cat_ids,
        categories=("low_obstacle", "irregular", "overhead", "dodge", "locomotion"),
        clips=(),
        manifest_digest="test_digest",
    )

    env = _DummyAmpEnv()
    cfg = AmpPpoConfig(
        iterations=3,
        rollout_steps=6,
        epochs=2,
        mini_batches=2,
        hidden_dims=(32, 16),
        save_interval=2,
        amp=AmpConfig(disc_hidden_dims=(32, 16), disc_batch_size=16),
    )
    out1 = tmp_path / "run1"
    ckpt1 = train_amp_ppo(env, bank, cfg, out1, git_head="abc123")
    assert ckpt1.exists()
    assert (out1 / "model_2.pt").exists()

    ac, loaded = load_amp_policy(ckpt1, device="cpu")
    assert loaded["completed_iterations"] == 3
    assert loaded["git_head"] == "abc123"
    det_act = ac.act_deterministic(torch.zeros(2, env.obs_dim))
    assert det_act.shape == (2, env.action_dim)

    out2 = tmp_path / "run2"
    cfg2 = AmpPpoConfig(
        iterations=2,
        rollout_steps=6,
        epochs=2,
        mini_batches=2,
        hidden_dims=(32, 16),
        save_interval=2,
        amp=AmpConfig(disc_hidden_dims=(32, 16), disc_batch_size=16),
    )
    ckpt2 = train_amp_ppo(env, bank, cfg2, out2, resume=ckpt1, git_head="abc123")
    _, loaded2 = load_amp_policy(ckpt2, device="cpu")
    assert loaded2["completed_iterations"] == 5
    assert "events/settled_stands" in loaded2["last_metrics"]
    assert math.isfinite(loaded2["last_metrics"]["events/settled_stands"])


def test_voxel_heightmap_and_foot_guidance() -> None:
    from embodied_learning.data.field_scenes import (
        FieldScene,
        SceneBox,
        voxelize_scene,
    )
    from embodied_learning.perception.voxel_field import build_voxel_field

    def _make_field(scene_id: str, boxes: tuple[SceneBox, ...]):
        scene = FieldScene(
            id=scene_id,
            origin=(-1.0, -0.6, 0.0),
            shape=(41, 25, 35),
            voxel_size=0.05,
            boxes=boxes,
            starts=((-0.8, 0.0, 0.8),),
            goals=((0.8, 0.0, 0.8),),
        )
        occ = voxelize_scene(scene)
        return build_voxel_field(
            occ,
            goal=scene.goals[0],
            voxel_size=scene.voxel_size,
            origin=scene.origin,
        )

    bar_field = _make_field(
        "bar_12", (SceneBox((0.0, 0.0, 0.06), (0.08, 0.5, 0.06)),)
    )
    step_field = _make_field(
        "step_12", (SceneBox((0.0, 0.0, 0.06), (0.4, 0.5, 0.06)),)
    )
    roof_field = _make_field(
        "roof_118", (SceneBox((0.0, 0.0, 1.28), (0.4, 0.5, 0.10)),)
    )

    hbank = VoxelHeightmapBank((bar_field, step_field, roof_field), device="cpu")
    root_xy = torch.tensor([[-0.4, 0.0], [-0.4, 0.0], [-0.4, 0.0]])
    heading_xy = torch.tensor([[1.0, 0.0], [1.0, 0.0], [1.0, 0.0]])
    scene_ids = torch.tensor([0, 1, 2], dtype=torch.int64)

    ground_hm, ceil_hm = hbank.sample_local_maps(root_xy, heading_xy, scene_ids)
    assert ground_hm.shape == (3, GROUND_HEIGHTMAP_DIM)
    assert ceil_hm.shape == (3, CEIL_HEIGHTMAP_DIM)
    assert float(ground_hm[0].max().item()) == pytest.approx(0.125, abs=0.03)
    assert float(ground_hm[1].max().item()) == pytest.approx(0.125, abs=0.03)
    assert float(ceil_hm[0].min().item()) == pytest.approx(2.0, abs=1e-4)
    assert float(ceil_hm[2].min().item()) == pytest.approx(1.175, abs=0.03)

    # Yaw invariance: heading +Y sees bar placed along +Y at (0, 0.4).
    y_bar = _make_field(
        "bar_y", (SceneBox((0.0, 0.4, 0.06), (0.5, 0.08, 0.06)),)
    )
    hbank_y = VoxelHeightmapBank((y_bar,), device="cpu")
    g_y, _ = hbank_y.sample_local_maps(
        torch.tensor([[0.0, 0.0]]),
        torch.tensor([[0.0, 1.0]]),
        torch.tensor([0], dtype=torch.int64),
    )
    assert float(g_y.max().item()) == pytest.approx(0.125, abs=0.03)

    feet_xy = torch.tensor([[[-0.2, 0.0], [-0.2, 0.1]]])
    under_h, ahead_h = hbank.sample_foot_obstacle_height(
        feet_xy,
        torch.tensor([[1.0, 0.0]]),
        torch.tensor([0], dtype=torch.int64),
    )
    assert under_h.shape == (1, 2) and ahead_h.shape == (1, 2)
    assert float(under_h.max().item()) < 0.05
    assert float(ahead_h.max().item()) == pytest.approx(0.125, abs=0.03)

    rebuilt = rebuild_voxel_foot_guidance(bar_field, foot_radius_m=0.35)
    assert rebuilt.shape == bar_field.guidance.shape
    assert torch.isfinite(rebuilt).all()
    # In front of bar at x=-0.20 (idx 16), y=0.0 (idx 12), z=0.05 (idx 1).
    vec = rebuilt[16, 12, 1]
    assert float(vec[2].item()) > 0.10
    assert torch.allclose(
        rebuilt.norm(dim=-1), bar_field.guidance.norm(dim=-1), atol=1e-4
    )


def test_amp_motion_bank_exclude_prefixes(tmp_path: Path) -> None:
    clips_meta: list[AmpClipMetadata] = []
    for clip_id, cat in (
        ("jumps_01", "low_obstacle"),
        ("obstacles_01", "low_obstacle"),
        ("walk_01", "locomotion"),
    ):
        amp_obs = np.zeros((10, AMP_FRAME_DIM), dtype=np.float32)
        zeros_q = np.zeros((10, AMP_JOINT_DIM), dtype=np.float32)
        root_pos = np.zeros((10, 3), dtype=np.float32)
        root_pos[:, 2] = 0.75
        root_quat = np.zeros((10, 4), dtype=np.float32)
        root_quat[:, 0] = 1.0
        rel = Path("clips") / f"{clip_id}.npz"
        save_amp_clip_npz(
            tmp_path / rel,
            amp_obs=amp_obs,
            joint_pos=zeros_q,
            joint_vel=zeros_q,
            root_pos_w=root_pos,
            root_quat_wxyz=root_quat,
            root_lin_vel_w=np.zeros((10, 3), dtype=np.float32),
            root_ang_vel_w=np.zeros((10, 3), dtype=np.float32),
            fps=50.0,
        )
        clips_meta.append(
            AmpClipMetadata(
                clip_id=clip_id,
                path=rel.as_posix(),
                category=cat,
                contact_type="bipedal",
                num_frames=10,
                fps=50.0,
                source="synthetic_test",
            )
        )
    manifest = tmp_path / "manifest.json"
    write_amp_manifest(manifest, clips_meta)
    bank = AmpMotionBank.from_manifest(
        manifest, device="cpu", exclude_clip_prefixes=("jumps",)
    )
    ids = [c.clip_id for c in bank.clips]
    assert ids == ["obstacles_01", "walk_01"]


def test_amp_v3_gait_hygiene_and_standing_rewards() -> None:
    lower = torch.full((29,), -2.0)
    upper = torch.full((29,), 2.0)
    default_q = torch.zeros(29)

    # +20 deg pitch (toes down) wxyz quaternion
    half_20 = math.radians(20.0) / 2.0
    q_tiptoe = [math.cos(half_20), 0.0, math.sin(half_20), 0.0]
    q_flat = [1.0, 0.0, 0.0, 0.0]

    # Batch of 6:
    # 0: standing on top of step, flat feet, smooth dq (is_step_env=True)
    # 1: foot hitting bar side + tiptoe stance + backward lean + flying kick
    # 2: standing still at start (goal_dist=4.4, move_weight=1.0)
    # 3: standing upright inside goal (goal_dist=0.10, move_weight=0.0)
    # 4: ducking forward under low roof (head_sdf=0.15)
    # 5: foot directly over 12cm bar at 0.21m + twitching joint_accel
    inputs = AmpFieldRewardInputs(
        root_vel_w=torch.tensor(
            [
                [0.6, 0.0, 0.0],
                [0.6, 0.0, 0.0],
                [0.0, 0.0, 0.0],
                [0.0, 0.0, 0.0],
                [0.5, 0.0, 0.0],
                [0.5, 0.0, 0.0],
            ]
        ),
        root_field_dir_w=torch.tensor([[1.0, 0.0, 0.0]] * 6),
        target_speed_m_s=torch.tensor([0.6, 0.6, 0.6, 0.0, 0.6, 0.6]),
        head_sdf_m=torch.tensor([1.0, 1.0, 1.0, 1.0, 0.15, 1.0]),
        feet_sdf_m=torch.tensor(
            [
                [0.01, 0.01],
                [0.01, 0.15],
                [0.5, 0.5],
                [0.5, 0.5],
                [0.5, 0.5],
                [0.2, 0.2],
            ]
        ),
        hands_sdf_m=torch.full((6, 2), 0.5),
        knees_sdf_m=torch.full((6, 2), 0.5),
        shoulders_sdf_m=torch.full((6, 2), 0.5),
        joint_pos=torch.zeros(6, 29),
        soft_lower=lower,
        soft_upper=upper,
        torques=torch.zeros(6, 29),
        actions=torch.zeros(6, 29),
        last_actions=torch.zeros(6, 29),
        last_last_actions=torch.zeros(6, 29),
        obstacle_collision=torch.zeros(6, dtype=torch.bool),
        root_heading_xy_w=torch.tensor([[1.0, 0.0]] * 6),
        feet_z_w=torch.tensor(
            [
                [0.12, 0.12],
                [0.02, 0.55],
                [0.02, 0.02],
                [0.02, 0.02],
                [0.02, 0.02],
                [0.02, 0.21],
            ]
        ),
        root_ang_vel_b=torch.zeros(6, 3),
        default_joint_pos=default_q,
        pelvis_z_w=torch.tensor([0.89, 0.77, 0.77, 0.77, 0.65, 0.77]),
        goal_dist_m=torch.tensor([2.0, 2.0, 4.4, 0.10, 2.0, 2.0]),
        move_weight=torch.tensor([1.0, 1.0, 1.0, 0.0, 1.0, 1.0]),
        feet_sdf_grad_w=torch.tensor(
            [
                [[0.0, 0.0, 1.0], [0.0, 0.0, 1.0]],
                [[-1.0, 0.0, 0.0], [0.0, 0.0, 1.0]],
                [[0.0, 0.0, 1.0], [0.0, 0.0, 1.0]],
                [[0.0, 0.0, 1.0], [0.0, 0.0, 1.0]],
                [[0.0, 0.0, 1.0], [0.0, 0.0, 1.0]],
                [[0.0, 0.0, 1.0], [0.0, 0.0, 1.0]],
            ]
        ),
        feet_contact=torch.tensor(
            [
                [True, True],
                [True, False],
                [True, True],
                [True, True],
                [True, True],
                [True, False],
            ]
        ),
        feet_ahead_obs_h=torch.tensor(
            [
                [0.0, 0.0],
                [0.12, 0.12],
                [0.12, 0.12],
                [0.0, 0.0],
                [0.0, 0.0],
                [0.0, 0.12],
            ]
        ),
        feet_under_obs_h=torch.tensor(
            [
                [0.12, 0.12],
                [0.0, 0.0],
                [0.0, 0.0],
                [0.0, 0.0],
                [0.0, 0.0],
                [0.0, 0.12],
            ]
        ),
        is_step_env=torch.tensor([True, False, False, False, False, False]),
        joint_vel=torch.tensor(
            [
                [1.0] * 29,
                [1.0] * 29,
                [0.0] * 29,
                [0.0] * 29,
                [1.0] * 29,
                [8.0] * 29,
            ]
        ),
        prev_joint_vel=torch.tensor(
            [
                [1.0] * 29,
                [1.0] * 29,
                [0.0] * 29,
                [0.0] * 29,
                [1.0] * 29,
                [-4.0] * 29,
            ]
        ),
        proj_grav_b=torch.tensor(
            [
                [0.0, 0.0, -1.0],
                [-0.2, 0.0, -0.98],
                [0.0, 0.0, -1.0],
                [0.0, 0.0, -1.0],
                [0.4, 0.0, -0.91],
                [0.0, 0.0, -1.0],
            ]
        ),
        feet_quat_w=torch.tensor(
            [
                [q_flat, q_flat],
                [q_tiptoe, q_flat],
                [q_flat, q_flat],
                [q_flat, q_flat],
                [q_flat, q_flat],
                [q_flat, q_flat],
            ]
        ),
    )
    terms = compute_amp_field_task_terms(inputs)
    rew = aggregate_amp_field_task_reward(terms, dt=0.02)
    assert float(terms["near_intrusion"][0].item()) == 0.0
    assert float(terms["near_intrusion"][1].item()) > 0.5
    assert float(terms["foot_flat"][0].item()) == 0.0
    assert float(terms["foot_flat"][1].item()) > 0.05
    assert float(terms["pelvis_tilt"][1].item()) > 0.02
    assert float(terms["pelvis_tilt"][4].item()) == 0.0
    assert float(terms["excess_kick"][1].item()) > 0.05
    assert float(terms["excess_kick"][5].item()) == 0.0
    assert float(terms["bar_step_margin"][5].item()) > 0.9
    assert float(terms["bar_step_margin"][2].item()) == 0.0
    assert float(terms["joint_accel"][0].item()) == 0.0
    assert float(terms["joint_vel_excess"][0].item()) == 0.0
    assert float(terms["joint_accel"][5].item()) > 100.0
    assert float(terms["joint_vel_excess"][5].item()) > 10.0
    assert float(terms["standing_stability"][2].item()) == 0.0
    assert float(terms["goal_proximity"][2].item()) == 0.0
    assert float(terms["field_vel_track"][2].item()) == 0.0
    assert float(rew[2].item()) == pytest.approx(0.0, abs=1e-5)
    assert float(terms["standing_stability"][3].item()) > 0.75
    assert float(rew[3].item()) > float(rew[0].item())


def test_amp_ppo_init_from_resets_critic(tmp_path: Path) -> None:
    from embodied_learning.algorithms.amp_ppo import (
        AmpPpoConfig,
        load_amp_policy,
        train_amp_ppo,
    )

    class _DummyEnv:
        def __init__(self) -> None:
            self.num_envs = 8
            self.obs_dim = 16
            self.action_dim = 6
            self.device = torch.device("cpu")

        def reset(self) -> torch.Tensor:
            return torch.zeros(self.num_envs, self.obs_dim)

        def step(self, actions: torch.Tensor):
            obs = torch.randn(self.num_envs, self.obs_dim)
            rew = torch.ones(self.num_envs) * 0.2
            dones = torch.zeros(self.num_envs, dtype=torch.bool)
            amp_t = torch.randn(self.num_envs, AMP_FRAME_DIM)
            amp_n = amp_t + 0.05 * torch.randn(self.num_envs, AMP_FRAME_DIM)
            return (
                obs,
                rew,
                dones,
                {"amp_s_t": amp_t, "amp_s_next": amp_n, "amp_valid": ~dones},
            )

    s_t = torch.randn(32, AMP_FRAME_DIM)
    bank = AmpMotionBank(
        s_t=s_t,
        s_next=s_t + 0.02 * torch.randn_like(s_t),
        category_ids=torch.zeros(32, dtype=torch.int64),
        categories=("low_obstacle", "irregular", "overhead", "dodge", "locomotion"),
        clips=(),
        manifest_digest="init_test",
    )
    cfg1 = AmpPpoConfig(
        iterations=2,
        rollout_steps=4,
        epochs=1,
        mini_batches=2,
        hidden_dims=(32, 16),
        save_interval=2,
        amp=AmpConfig(disc_hidden_dims=(32, 16), disc_batch_size=16),
        seed=1,
    )
    env = _DummyEnv()
    ckpt1 = train_amp_ppo(env, bank, cfg1, tmp_path / "src")
    _, src_meta = load_amp_policy(ckpt1, device="cpu")
    assert src_meta["completed_iterations"] == 2

    cfg2 = AmpPpoConfig(
        iterations=1,
        rollout_steps=4,
        epochs=1,
        mini_batches=2,
        hidden_dims=(32, 16),
        save_interval=1,
        amp=AmpConfig(disc_hidden_dims=(32, 16), disc_batch_size=16),
        seed=2,
    )
    ckpt2 = train_amp_ppo(env, bank, cfg2, tmp_path / "dst", init_from=ckpt1)
    _, dst_meta = load_amp_policy(ckpt2, device="cpu")
    assert dst_meta["completed_iterations"] == 1
