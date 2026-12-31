"""Tests for OBB geometry, procedural Stage 2 scenes, DR profiles and curriculum."""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from embodied_learning.algorithms.amp import AmpConfig
from embodied_learning.algorithms.amp_ppo import (
    AmpPpoConfig,
    load_amp_policy,
    train_amp_ppo,
)
from embodied_learning.data.amp_motion_bank import AmpMotionBank
from embodied_learning.data.amp_random_scenes import randomized_records
from embodied_learning.data.field_scenes import (
    FieldScene,
    SceneBox,
    SceneManifest,
    box_quat_wxyz,
    box_rot_matrix,
    load_scene_manifest,
    voxelize_scene,
)
from embodied_learning.robots.g1 import CAT_JOINT_NAMES
from embodied_learning.simulators.mjlab.amp_control import WholeBodyJointController
from embodied_learning.simulators.mjlab.amp_geometry import _box_clearance
from embodied_learning.tasks.amp_guided_reward import GuidedProgress
from embodied_learning.tasks.amp_randomization import (
    AmpDomainRandomizer,
    randomization_profile,
)


def test_manifest_identity_is_backward_compatible_and_tracks_obb_bypass() -> None:
    base_box = SceneBox((0.0, 0.0, 0.05), (0.08, 1.6, 0.05))
    scene = FieldScene(
        "bar_10",
        (-3.0, -1.6, 0.0),
        (121, 65, 45),
        0.05,
        (base_box,),
        ((-2.2, 0.0, 0.8),),
        ((2.2, 0.0, 0.8),),
    )
    manifest = SceneManifest((scene,))
    legacy_payload = {
        "scenes": [
            {
                "boxes": [
                    {"center": [0.0, 0.0, 0.05], "half_size": [0.08, 1.6, 0.05]}
                ],
                "goals": [[2.2, 0.0, 0.8]],
                "id": "bar_10",
                "origin": [-3.0, -1.6, 0.0],
                "shape": [121, 65, 45],
                "starts": [[-2.2, 0.0, 0.8]],
                "voxel_size": 0.05,
            }
        ]
    }
    legacy_hash = hashlib.sha256(
        json.dumps(legacy_payload, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()
    assert manifest.identity == legacy_hash

    tilted = SceneManifest((replace(scene, boxes=(replace(base_box, yaw=0.25),)),))
    bypass = SceneManifest((replace(scene, allow_bypass=True),))
    assert tilted.identity != legacy_hash
    assert bypass.identity != legacy_hash
    assert tilted.identity != bypass.identity


def test_obb_clearance_and_voxelization_match_rotated_box() -> None:
    yaw = math.radians(30.0)
    roll = math.radians(10.0)
    box = SceneBox((0.2, -0.1, 0.15), (0.10, 0.50, 0.06), yaw=yaw, roll=roll)
    rot = box_rot_matrix(yaw, roll)
    # Place a sphere 0.25 m along the box local +x axis outside its 0.10 m face.
    local_pt = np.array([0.35, 0.0, 0.0])
    world_pt = np.asarray(box.center) + rot @ local_pt
    pts = torch.tensor(world_pt, dtype=torch.float32).view(1, 1, 3)
    radii = torch.tensor([0.05], dtype=torch.float32)
    boxes = torch.tensor((*box.center, *box.half_size), dtype=torch.float32).view(
        1, 1, 6
    )
    quats = torch.tensor(box_quat_wxyz(box), dtype=torch.float32).view(1, 1, 4)
    sdf, normal = _box_clearance(pts, radii, boxes, quats)
    # Distance = (0.35 - 0.10) - 0.05 = 0.20 m; normal = box local +x in world.
    assert sdf.item() == pytest.approx(0.20, abs=1e-5)
    expected_n = torch.tensor(rot[:, 0], dtype=torch.float32)
    torch.testing.assert_close(normal[0, 0], expected_n, atol=1e-5, rtol=1e-5)

    scene = FieldScene(
        "obb_test",
        (-1.0, -1.0, 0.0),
        (41, 41, 21),
        0.05,
        (box,),
        ((-0.8, 0.0, 0.5),),
        ((0.8, 0.0, 0.5),),
    )
    occ = voxelize_scene(scene)
    assert occ.any()
    # Grid point right at box center (0.2, -0.1, 0.15) -> indices (24, 18, 3).
    assert bool(occ[24, 18, 3])
    # Point well along world +x outside rotated box must be free.
    assert not bool(occ[35, 18, 3])


def test_randomized_scene_generator_validates_all_families_and_splits(
    tmp_path: Path,
) -> None:
    train_recs = randomized_records("train", 18, seed=1234)
    dev_recs = randomized_records("dev", 12, seed=1234)
    blind_recs = randomized_records("blind", 12, seed=1234)
    assert train_recs == randomized_records("train", 18, seed=1234)
    assert {r["id"] for r in train_recs}.isdisjoint({r["id"] for r in dev_recs})
    assert {r["id"] for r in dev_recs}.isdisjoint({r["id"] for r in blind_recs})
    for split, recs in (
        ("train", train_recs),
        ("dev", dev_recs),
        ("blind", blind_recs),
    ):
        path = tmp_path / f"{split}.json"
        path.write_text(json.dumps({"scenes": recs}), encoding="utf-8")
        manifest = load_scene_manifest(path)
        assert len(manifest.scenes) == len(recs)
    # Check that tilted, broken (bypassable), and multi-box layouts are present.
    train_manifest = load_scene_manifest(tmp_path / "train.json")
    assert any(
        b.yaw != 0.0 or b.roll != 0.0 for s in train_manifest.scenes for b in s.boxes
    )
    assert any(s.allow_bypass for s in train_manifest.scenes)
    assert any(len(s.boxes) >= 2 for s in train_manifest.scenes)


def test_domain_randomizer_profiles_scaling_push_and_delay() -> None:
    torch.manual_seed(11)
    none_cfg = randomization_profile("none", nominal_speed=0.45)
    assert not none_cfg.enabled
    dr_none = AmpDomainRandomizer(none_cfg, 8, torch.device("cpu"))
    dr_none.reset(torch.arange(8))
    assert (dr_none.target_speed == 0.45).all()
    gf = torch.randn(8, 11, 3)
    grad = torch.randn(8, 11, 3)
    sdf = torch.ones(8, 11) * 0.5
    gf2, grad2, sdf2 = dr_none.corrupt_field(gf, grad, sdf)
    assert (
        torch.equal(gf2, gf) and torch.equal(grad2, grad) and torch.equal(sdf2, sdf)
    )

    deploy_cfg = randomization_profile("deploy", nominal_speed=0.45)
    assert deploy_cfg.enabled
    dr = AmpDomainRandomizer(deploy_cfg, 64, torch.device("cpu"))
    dr.set_strength(0.0)
    dr.reset(torch.arange(64))
    assert (dr.target_speed == 0.45).all()
    dy0, dyaw0 = dr.sample_start_offsets(64)
    assert dy0.abs().max() == 0.0 and dyaw0.abs().max() == 0.0

    dr.set_strength(1.0)
    dr.reset(torch.arange(64))
    assert dr.target_speed.min() < 0.40 and dr.target_speed.max() > 0.55
    dy1, dyaw1 = dr.sample_start_offsets(64)
    assert dy1.abs().max() > 0.1 and dyaw1.abs().max() > 0.1

    # Proprioceptive noise keeps projected gravity normalized.
    w = torch.zeros(16, 3)
    g = torch.tensor([[0.0, 0.0, -1.0]]).repeat(16, 1)
    q = torch.zeros(16, 29)
    dq = torch.zeros(16, 29)
    w_n, g_n, q_n, dq_n = dr.corrupt_proprio(w, g, q, dq)
    assert w_n.abs().max() > 0 and q_n.abs().max() > 0 and dq_n.abs().max() > 0
    torch.testing.assert_close(
        g_n.norm(dim=-1), torch.ones(16), atol=1e-5, rtol=1e-5
    )

    # Push respects swing_push_scale attenuation.
    written: list[torch.Tensor] = []
    robot = SimpleNamespace(
        data=SimpleNamespace(root_link_vel_w=torch.zeros(64, 6)),
        write_root_link_velocity_to_sim=lambda v, env_ids: written.append(v.clone()),
    )
    dr.push_timer.zero_()
    in_swing = torch.arange(64) >= 32
    pushed = dr.apply_push(robot, in_swing=in_swing, dt=0.02)
    assert pushed.all() and len(written) == 1
    non_swing_max = written[0][:32, :2].abs().max().item()
    swing_max = written[0][32:, :2].abs().max().item()
    assert (
        swing_max <= deploy_cfg.push_vel_xy_m_s * deploy_cfg.swing_push_scale + 1e-6
    )
    assert non_swing_max > swing_max

    # One-step action delay executes previous commanded action on delayed slots.
    ctrl = WholeBodyJointController(
        list(CAT_JOINT_NAMES),
        torch.full((29,), -3.0),
        torch.full((29,), 3.0),
        2,
        "cpu",
    )
    ctrl.delayed[:] = torch.tensor([False, True])
    a1 = torch.ones(2, 29)
    a2 = torch.full((2, 29), 2.0)
    ctrl.process_action(a1)
    ctrl.process_action(a2)
    torch.testing.assert_close(ctrl.actions, a2)
    torch.testing.assert_close(
        ctrl.targets[0], (ctrl.default + ctrl.action_scale * a2[0]).clamp(-3.0, 3.0)
    )
    torch.testing.assert_close(
        ctrl.targets[1], (ctrl.default + ctrl.action_scale * a1[1]).clamp(-3.0, 3.0)
    )


def test_guided_progress_skips_bar_bonuses_on_bypassable_scenes() -> None:
    p = GuidedProgress(1, 1, torch.device("cpu"))
    p.reset(torch.tensor([0]), torch.tensor([2.0]))
    boxes = torch.tensor([[[0.05, 0.0, 0.03, 0.05, 0.5, 0.03]]])
    aux = dict(
        root_xy=torch.tensor([[-0.25, 0.0]]),
        foot_bounds=torch.tensor([[[-0.30, -0.10, 0.12], [-0.50, -0.30, 0.0]]]),
        pelvis_z=torch.tensor([0.78]),
        goal_dist=torch.tensor([1.991]),
        target_speed=torch.tensor([0.45]),
        sdf=torch.ones(1, 11),
    )
    events = dict(safe_progress=torch.tensor([True]), cleared_count=torch.zeros(1))
    terms = {
        k: torch.ones(1) for k in ("field_vel_track", "heading_align", "sdf_barrier")
    }
    motion = p.motion(
        aux["goal_dist"], events["safe_progress"], braking=0.45, target_step=0.009
    )
    rew, _, _ = p.guided(
        boxes,
        aux,
        events,
        torch.zeros(1, 1, dtype=torch.bool),
        torch.zeros(1),
        torch.zeros(1, 3),
        torch.zeros(1, 3),
        torch.tensor([[False, True]]),
        terms,
        *motion,
        narrow_hurdle=True,
        allow_bypass=torch.tensor([True]),
    )
    # Only flat drive (0.55) applies; hurdle lift and swing bonuses are skipped.
    assert rew.item() == pytest.approx(0.55, abs=1e-4)
    assert terms["field_vel_track"].item() == pytest.approx(1.0)


class _DrDummyEnv:
    device = torch.device("cpu")
    num_envs = 4
    obs_dim = 175
    action_dim = 29

    def __init__(self) -> None:
        self.dr_cfg = randomization_profile("deploy")
        self.strengths: list[float] = []
        self.parking = SimpleNamespace(strength=0.0)
        self.reset_phase = torch.zeros(self.num_envs, dtype=torch.long)
        self.state = SimpleNamespace(groups=SimpleNamespace(stage=0))

    def set_dr_strength(self, s: float) -> None:
        self.strengths.append(s)

    def reset(self):
        return torch.randn(self.num_envs, self.obs_dim)

    def step(self, actions):
        s = torch.randn(self.num_envs, 83)
        return (
            self.reset(),
            torch.randn(self.num_envs),
            torch.zeros(self.num_envs, dtype=torch.bool),
            {"amp_s_t": s, "amp_s_next": s + 0.01},
        )


def test_ppo_dr_ramp_and_init_load_critic(tmp_path: Path) -> None:
    torch.manual_seed(61)
    bank = AmpMotionBank(
        s_t=torch.randn(20, 83),
        s_next=torch.randn(20, 83),
        category_ids=torch.zeros(20, dtype=torch.long),
        categories=("locomotion",),
        clips=(),
        manifest_digest="dr-test",
    )
    base_cfg = AmpPpoConfig(
        iterations=2,
        rollout_steps=3,
        epochs=1,
        mini_batches=2,
        hidden_dims=(16,),
        mirror_weight=0.20,
        mirror_augment=True,
        dr_ramp_iters=2,
        amp=AmpConfig(
            disc_hidden_dims=(16,), disc_batch_size=4, replay_buffer_size=24
        ),
    )
    env = _DrDummyEnv()
    recs: list[dict[str, float]] = []
    stage1_ckpt = train_amp_ppo(
        env,
        bank,
        base_cfg,
        tmp_path / "stage1",
        on_metrics=recs.append,
        extra_metadata={
            "env_options": {"parking_strength": 1.0},
            "stand_origin": -250,
        },
    )
    assert env.strengths == [0.0, 0.5, 1.0]
    assert [r["dr/strength"] for r in recs] == [0.5, 1.0]
    assert env.state.groups.stage == 0

    # Resume rejects changing dr_ramp_iters.
    with pytest.raises(ValueError, match="dr_ramp_iters"):
        train_amp_ppo(
            _DrDummyEnv(),
            bank,
            replace(base_cfg, dr_ramp_iters=4),
            tmp_path / "stage1",
            resume=stage1_ckpt,
        )

    # Warm-start preserves obs_normalizer, critic, parking=1, and stage=1.
    ac_src, _ = load_amp_policy(stage1_ckpt, device="cpu")
    src_norm_count = ac_src.obs_normalizer.count.clone()
    env2 = _DrDummyEnv()
    recs2: list[dict[str, float]] = []
    stage2_ckpt = train_amp_ppo(
        env2,
        bank,
        replace(
            base_cfg, iterations=1, init_load_critic=True, low_noise_cohort=True
        ),
        tmp_path / "stage2",
        init_from=stage1_ckpt,
        on_metrics=recs2.append,
        extra_metadata={"env_options": {"parking_strength": 0.0}},
    )
    assert env2.parking.strength == pytest.approx(1.0)
    assert env2.state.groups.stage == 1
    assert recs2[0]["standing/command_mix"] == pytest.approx(1.0)
    assert recs2[0]["groups/mixed/stage"] == pytest.approx(1.0)
    assert recs2[0]["exploration/std_cap"] <= 0.25 + 1e-6
    ac_dst, _ = load_amp_policy(stage2_ckpt, device="cpu")
    torch.testing.assert_close(ac_dst.obs_normalizer.count, src_norm_count)
    # Warm-start with init_load_critic keeps log_std in the gentle Stage 2 band.
    sd = ac_dst.log_std.exp()
    assert float(sd.min()) >= 0.08 and float(sd.max()) <= 0.24

    # Resuming Stage 2 preserves stage_unlocked and parking_strength=1.0.
    env3 = _DrDummyEnv()
    recs3: list[dict[str, float]] = []
    train_amp_ppo(
        env3,
        bank,
        replace(
            base_cfg, iterations=1, init_load_critic=True, low_noise_cohort=True
        ),
        tmp_path / "stage2",
        resume=stage2_ckpt,
        on_metrics=recs3.append,
        extra_metadata={"env_options": {"parking_strength": 0.0}},
    )
    assert env3.parking.strength == pytest.approx(1.0)
    assert env3.state.groups.stage == 1
    assert recs3[0]["groups/mixed/stage"] == pytest.approx(1.0)


def test_anti_drag_penalizes_skating_and_preserves_clean_walking() -> None:
    from embodied_learning.tasks.amp_guided_reward import GuidedProgress

    def run_case(
        sole_z: float,
        speed: float,
        grounded: bool,
        *,
        under_roof: bool = False,
        move_w: float = 1.0,
    ) -> tuple[float, float, float]:
        gp = GuidedProgress(1, 1, torch.device("cpu"))
        gp.reset(torch.tensor([0]), torch.tensor([2.5]))
        boxes = torch.tensor([[[0.0, 0.0, 0.05, 0.08, 1.6, 0.05]]])
        aux = {
            "foot_bounds": torch.tensor([[[-1.6, -1.4, 0.0], [-1.5, -1.3, sole_z]]]),
            "root_xy": torch.tensor([[-1.5, 0.0]]),
            "pelvis_z": torch.tensor([0.78]),
            "goal_dist": torch.tensor([2.491]),
            "target_speed": torch.tensor([0.45]),
            "head_sdf": torch.tensor([1.0]),
            "sdf": torch.ones(1, 9),
            "move_weight": torch.tensor([move_w]),
        }
        events = {
            "safe_progress": torch.tensor([True]),
            "amp_context": torch.tensor([0]),
            "under_roof": torch.tensor([under_roof]),
            "entered_roof": torch.tensor([0.0]),
            "cleared_count": torch.tensor([0.0]),
        }
        terms = {
            "field_vel_track": torch.tensor([1.0]),
            "heading_align": torch.tensor([1.0]),
            "sdf_barrier": torch.tensor([0.0]),
        }
        motion = gp.motion(
            torch.tensor([2.491]),
            torch.tensor([True]),
            braking=0.4,
            target_step=0.009,
        )
        rew, _, sig = gp.guided(
            boxes,
            aux,
            events,
            torch.tensor([[False]]),
            torch.tensor([0.0]),
            torch.tensor([[0.0, 0.0, -1.0]]),
            torch.tensor([[0.45, 0.0, 0.0]]),
            torch.tensor([[True, grounded]]),
            terms,
            *motion,
            foot_speed=torch.tensor([[0.02, speed]]),
            narrow_hurdle=True,
            anti_drag=True,
        )
        return (
            float(rew.item()),
            float(sig["foot_drag_cost"].item()),
            float(sig["foot_slip_cost"].item()),
        )

    r_skate, drag_skate, slip_skate = run_case(0.0005, 1.2, True)
    r_clean, drag_clean, slip_clean = run_case(0.06, 1.2, False)
    _, drag_stance, slip_stance = run_case(0.0, 0.05, True)
    _, drag_stand, slip_stand = run_case(0.0005, 0.5, False, move_w=0.0)
    _, drag_roof5, _ = run_case(0.05, 1.0, False, under_roof=True)
    _, drag_open5, _ = run_case(0.05, 1.0, False, under_roof=False)

    assert drag_skate > 0.30 and slip_skate > 0.30
    assert drag_clean == pytest.approx(0.0, abs=1e-6)
    assert slip_clean == pytest.approx(0.0, abs=1e-6)
    assert r_clean == pytest.approx(0.55, abs=1e-4)  # flat drive preserved!
    assert r_clean - r_skate > 0.60
    assert drag_stance == pytest.approx(0.0) and slip_stance == pytest.approx(0.0)
    assert drag_stand == pytest.approx(0.0) and slip_stand == pytest.approx(0.0)
    assert drag_roof5 == pytest.approx(0.0) and drag_open5 > 0.005


def test_anti_drag_penalizes_limping_and_rewards_alternating_steps() -> None:
    from embodied_learning.tasks.amp_guided_reward import GuidedProgress

    def step_env(
        gp: GuidedProgress,
        dist: float,
        contact_lr: tuple[bool, bool],
        sole_lr: tuple[float, float],
        dx_val: float,
    ) -> dict[str, float]:
        boxes = torch.tensor([[[5.0, 0.0, 0.05, 0.08, 1.6, 0.05]]])
        aux = {
            "foot_bounds": torch.tensor(
                [[[-1.6, -1.4, sole_lr[0]], [-1.6, -1.4, sole_lr[1]]]]
            ),
            "root_xy": torch.tensor([[-1.5, 0.0]]),
            "pelvis_z": torch.tensor([0.78]),
            "goal_dist": torch.tensor([dist]),
            "target_speed": torch.tensor([0.45]),
            "heading_xy": torch.tensor([[1.0, 0.0]]),
            "head_sdf": torch.tensor([1.0]),
            "sdf": torch.ones(1, 9),
            "move_weight": torch.tensor([1.0]),
        }
        events = {
            "safe_progress": torch.tensor([True]),
            "amp_context": torch.tensor([0]),
            "under_roof": torch.tensor([False]),
            "entered_roof": torch.tensor([0.0]),
            "cleared_count": torch.tensor([0.0]),
        }
        terms = {
            "field_vel_track": torch.tensor([1.0]),
            "heading_align": torch.tensor([1.0]),
            "sdf_barrier": torch.tensor([0.0]),
        }
        motion = gp.motion(
            torch.tensor([dist]),
            torch.tensor([True]),
            braking=0.4,
            target_step=0.009,
        )
        _, _, sig = gp.guided(
            boxes,
            aux,
            events,
            torch.tensor([[False]]),
            torch.tensor([0.0]),
            torch.tensor([[0.0, 0.0, -1.0]]),
            torch.tensor([[0.45, 0.0, 0.0]]),
            torch.tensor([[contact_lr[0], contact_lr[1]]]),
            terms,
            *motion,
            foot_speed=torch.tensor([[0.05, 0.05]]),
            foot_dx=torch.tensor([dx_val]),
            narrow_hurdle=True,
            anti_drag=True,
        )
        return {k: float(v.item()) for k, v in sig.items()}

    # 1) Alternating L/R clean swings earn ~2.50 each, zero limp cost.
    gp_alt = GuidedProgress(1, 1, torch.device("cpu"))
    gp_alt.reset(torch.tensor([0]), torch.tensor([6.0]))
    dist = 6.0
    l_td, r_td, limps = 0.0, 0.0, []
    # L swing 13 frames (0.26s) -> L touchdown at +0.22m
    for _ in range(13):
        dist -= 0.009
        limps.append(
            step_env(gp_alt, dist, (False, True), (0.06, 0.0), 0.15)[
                "gait_limp_cost"
            ]
        )
    dist -= 0.009
    l_td = step_env(gp_alt, dist, (True, True), (0.0, 0.0), 0.22)["alt_step_bonus"]
    # Same-foot repeat L tap must earn 0.0!
    for _ in range(13):
        dist -= 0.009
        step_env(gp_alt, dist, (False, True), (0.06, 0.0), 0.22)
    dist -= 0.009
    repeat_l = step_env(gp_alt, dist, (True, True), (0.0, 0.0), 0.22)[
        "alt_step_bonus"
    ]
    # R swing 13 frames (0.26s) -> R touchdown at -0.22m (R ahead of L by 22cm!)
    for _ in range(13):
        dist -= 0.009
        step_env(gp_alt, dist, (True, False), (0.0, 0.06), -0.15)
    dist -= 0.009
    r_td = step_env(gp_alt, dist, (True, True), (0.0, 0.0), -0.22)["alt_step_bonus"]
    assert l_td == pytest.approx(2.50, abs=1e-3)
    assert repeat_l == pytest.approx(0.0, abs=1e-6)
    assert r_td == pytest.approx(2.50, abs=1e-3)
    assert max(limps) == pytest.approx(0.0, abs=1e-6)

    # 2) Persistent step-to limp (L always +0.10m ahead, R lands behind at -0.03m)
    gp_limp = GuidedProgress(1, 1, torch.device("cpu"))
    gp_limp.reset(torch.tensor([0]), torch.tensor([6.0]))
    dist = 6.0
    limp_vals, r_trail_td = [], 0.0
    for _ in range(80):
        dist -= 0.009
        s = step_env(gp_limp, dist, (True, False), (0.0, 0.06), 0.12)
        limp_vals.append(s["gait_limp_cost"])
    dist -= 0.009
    r_trail_td = step_env(gp_limp, dist, (True, True), (0.0, 0.0), 0.03)[
        "alt_step_bonus"
    ]
    assert limp_vals[-1] > 0.20
    assert r_trail_td == pytest.approx(0.0, abs=1e-6)
    gp_limp.reset(torch.tensor([0]), torch.tensor([6.0]))
    assert float(gp_limp.foot_dx_ema.item()) == 0.0
    assert int(gp_limp.last_step_foot.item()) == -1
