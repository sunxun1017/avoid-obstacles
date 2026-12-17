"""Evaluate P2b bidirectional handoffs and P4b indoor 12 s stand on Stage 2."""

# ruff: noqa: E402
from __future__ import annotations

import argparse
import copy
import json
import sys
import time
from dataclasses import replace
from math import atan2, inf
from pathlib import Path
from statistics import median

import numpy as np
import torch

CODE = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(CODE / "src"))
sys.path.insert(0, str(CODE / "tools/experiments"))

from train_cat_curriculum import config as ppo_config
from train_cat_curriculum import contract as build_contract
from train_cat_curriculum import sha256, write_json
from train_p2a_hurdle_expert import IndexedSourceBank

from embodied_learning.data.config import load_experiment_config
from embodied_learning.data.field_scenes import load_scene_manifest
from embodied_learning.policies.cat_expert_handoff import (
    _MODE_CODES,
    ExpertMode,
    HandoffConfig,
    MultiExpertHandoffActor,
)
from embodied_learning.policies.cat_unitree_isaac import IsaacLabG1Stand
from embodied_learning.policies.field_policy import load_teacher
from embodied_learning.protocols.imitation import PolicyContract
from embodied_learning.robots.g1 import CAT_DEFAULT_JOINTS, CAT_JOINT_NAMES
from embodied_learning.simulators.mjlab.cat_traversal import make_cat_env
from embodied_learning.simulators.mjlab.field_traversal import (
    validate_g1_clearance,
)
from embodied_learning.tasks.cat_corridor_avoidance import (
    compute_unitree_waypoint_command,
)
from embodied_learning.tasks.cat_curriculum import (
    robot_fingerprint,
    validate_transfer,
)
from embodied_learning.tasks.cat_foot_guidance import (
    load_foot_bank,
    prepare_foot_cache,
)
from embodied_learning.tasks.cat_hurdle import apply_runtime_settings
from embodied_learning.tasks.field_assets import load_field_cache, prepare_fields

STAGE = 9
DT = 0.02
NAV_STEP_LIMIT = 900
STAND_TARGET_STEPS = 600  # 12.0 s at 50 Hz.
FINAL_QUIET_STEPS = 100  # Final 2.0 s of the 12.0 s standing window.
HEAD_RADIUS_M = 0.06

CAT_EXPERT_SHA256 = (
    "dd85b5d0307804e278aab6f09688e1740a150877df3e0fbe21ffff0d3d64152f"
)
UNITREE_POLICY_SHA = (
    "610c27e463a8f666aa50a06346678c00b4df3859f10b54bcc1f817c28251406f"
)
UNITREE_PARAMETERS_SHA = (
    "64b04c0596a7010f39f8ac6e9ec46dc750141063cdcf2d42c83ecc444e57bc63"
)
UNITREE_LIMITS = ((-0.5, 1.0), (-0.3, 0.3), (-0.2, 0.2))
FLAGS = (
    "fall",
    "physical_collision",
    "prohibited_contact",
    "collision",
    "invalid",
    "timeout",
)


def _box(
    name: str,
    kind: str,
    x: float,
    y: float,
    bottom: float,
    l_m: float,
    w_m: float,
    h_m: float,
) -> dict:
    return dict(
        name=name,
        kind=kind,
        center=[x, y, bottom + h_m / 2],
        size=[l_m, w_m, h_m],
    )


def build_handoff_scenes() -> list[dict]:
    """Construct static 3-bar hurdle and 1.35 m low-roof chain test scenes."""
    wall_y = 2.20 / 2 + 0.06
    walls = [
        _box("wall_0", "wall", 0.0, -wall_y, 0.0, 4.00, 0.12, 1.60),
        _box("wall_1", "wall", 0.0, wall_y, 0.0, 4.00, 0.12, 1.60),
    ]
    hurdle = dict(
        id="hurdle_chain_scene",
        family="bars",
        start=[-2.55, 0.0],
        goal=[2.55, 0.0],
        boxes=walls
        + [
            _box("bar_0", "bar", -0.65, 0.0, 0.0, 0.18, 1.60, 0.082),
            _box("bar_1", "bar", 0.15, 0.0, 0.0, 0.18, 1.60, 0.100),
            _box("bar_2", "bar", 1.05, 0.0, 0.0, 0.20, 1.60, 0.100),
        ],
    )
    low_roof = dict(
        id="low_roof_chain_scene",
        family="roof",
        start=[-2.55, 0.0],
        goal=[2.55, 0.0],
        boxes=walls + [_box("roof", "roof", 0.0, 0.0, 1.35, 1.30, 2.44, 0.14)],
    )
    return [hurdle, low_roof]


def prepare_handoff_assets(archive: Path, out_dir: Path) -> tuple[Path, list[dict]]:
    """Prepare shared-grid offline fields and foot banks for the 2 scenes."""
    scenes = build_handoff_scenes()
    root = out_dir / "assets"
    stage = root / f"stages/{STAGE}"
    stage.mkdir(parents=True, exist_ok=True)
    benchmark = archive / "experiment"
    settings = json.loads((benchmark / f"stages/{STAGE}/config.json").read_text())
    rows = []
    for scene in scenes:
        x, y = scene["start"]
        rows.append(
            dict(
                id=scene["id"],
                origin=[-3.1, -1.4, -0.2],
                shape=[156, 71, 51],
                voxel_size=0.04,
                starts=[[x, y + d, 0.8] for d in (-0.05, 0.05)],
                goals=[[*scene["goal"], 0.8]],
                boxes=[
                    dict(
                        center=b["center"],
                        half_size=[s / 2 for s in b["size"]],
                    )
                    for b in scene["boxes"]
                ],
            )
        )
    settings["scenes"] = rows
    protocol_bytes = (benchmark / "protocol.json").read_bytes()
    config_path = stage / "config.json"
    cases_path = root / "scenes.json"
    if (stage / "assets.json").is_file():
        if (
            json.loads(config_path.read_text()) != settings
            or json.loads(cases_path.read_text()) != scenes
            or (root / "protocol.json").read_bytes() != protocol_bytes
        ):
            raise ValueError("Existing handoff assets mismatch.")
        return root, scenes
    (root / "protocol.json").write_bytes(protocol_bytes)
    write_json(config_path, settings)
    write_json(cases_path, scenes)
    manifest = load_scene_manifest(config_path)
    validate_g1_clearance(
        manifest,
        joint_positions=dict(zip(CAT_JOINT_NAMES, CAT_DEFAULT_JOINTS, strict=True)),
    )
    fields_dir, feet_dir = stage / "fields", stage / "foot_fields"
    profile = settings["source_profile"]
    prepare_fields(manifest, fields_dir, source_profile=profile)
    base = load_field_cache(
        fields_dir / "manifest.json", manifest, device="cpu", source_profile=profile
    )
    protocol = json.loads(protocol_bytes)
    bank = prepare_foot_cache(
        base, manifest, feet_dir, radius=protocol["foot_radius_m"]
    )
    write_json(
        stage / "assets.json",
        dict(
            fields=str(fields_dir),
            foot_fields=str(feet_dir),
            config_sha256=sha256(config_path),
            composite_cache_identity=bank.cache_identity,
        ),
    )
    return root, scenes


def _install_fast_fields(env) -> None:
    bank = env.cat_state.bank
    fast_base = IndexedSourceBank(bank.base)
    fast_foot = IndexedSourceBank(bank.foot, shared=fast_base)
    bank.base, bank.foot = fast_base, fast_foot


def _build_env(
    root: Path, scenes: list[dict], *, num_envs: int, seed: int, device: str
):
    protocol = json.loads((root / "protocol.json").read_text())
    directory = root / f"stages/{STAGE}"
    assets = json.loads((directory / "assets.json").read_text())
    settings = load_experiment_config(directory / "config.json")
    manifest = load_scene_manifest(directory / "config.json")
    assert assets["config_sha256"] == sha256(directory / "config.json")
    base = load_field_cache(
        Path(assets["fields"]) / "manifest.json",
        manifest,
        device=device,
        source_profile=settings["source_profile"],
    )
    base = replace(
        base, source_interpolation=protocol.get("source_interpolation", "legacy_xz")
    )
    bank = load_foot_bank(
        base, assets["foot_fields"], radius=protocol["foot_radius_m"]
    )
    assert bank.cache_identity == assets["composite_cache_identity"]
    env = make_cat_env(
        manifest,
        bank,
        foot_contact_force=protocol.get("foot_contact_force"),
        risk_guidance=protocol.get("risk_guidance"),
        scene_ids=[scene["id"] for scene in scenes],
        obstacle_phase_push=None,
        num_envs=num_envs,
        device=device,
        seed=seed,
        options=settings["task"],
        execution_profile="source_train",
        rfi_amplitude_multiplier=protocol.get("rfi_amplitude_multiplier", 1.0),
        training_disturbance_profile=protocol["training_disturbance_profile"],
        training_speed=False,
    )
    env.schema["foot_guidance_experiment"] = bank.experiment_schema
    if protocol.get("standing_slip_mode") == "ground_contact_v1":
        env.cat_state.standing_contact_slip = True
        env.schema["standing_slip_mode"] = "ground_contact_v1"
    if protocol.get("standing_balance_mode") == "stand_free_v1":
        env.cat_state.standing_balance_free = True
        env.schema["standing_balance_mode"] = "stand_free_v1"
    apply_runtime_settings(env, protocol)
    if "source_interpolation" in protocol:
        env.schema["source_interpolation"] = protocol["source_interpolation"]
    if protocol.get("optimization_profile") == "brax_0_12_3_v1":
        env.schema["optimization_profile"] = "brax_0_12_3_v1"
        env.schema["policy_activation"] = "swish"
    env.curriculum_metadata = dict(
        stage=STAGE,
        experiment=root.name,
        protocol_sha256=sha256(root / "protocol.json"),
        robot_fingerprint=robot_fingerprint(env.unwrapped.sim.mj_model),
    )
    _install_fast_fields(env)
    return env, protocol


def _load_cat_actor(ckpt: Path, env, protocol: dict, device: str):
    saved = torch.load(ckpt, map_location="cpu", weights_only=False)
    expected = build_contract(env, ppo_config(protocol, 1)).to_dict()
    old = copy.deepcopy(saved["field_contract"])
    old["schema"]["scene_names"] = expected["schema"]["scene_names"]
    exp_name = saved["curriculum"]["experiment"]
    validate_transfer(
        old,
        expected,
        saved["curriculum"],
        dict(env.curriculum_metadata, stage=20, experiment=exp_name),
        evaluation=True,
    )
    return load_teacher(
        ckpt,
        expected_contract=PolicyContract.from_dict(saved["field_contract"]),
        device=device,
    )


class _BatchedOnnxSession:
    """Slice batch rows for static batch=1 ONNX runtime sessions."""

    def __init__(self, session) -> None:
        self._session = session

    def get_inputs(self):
        return self._session.get_inputs()

    def run(self, output_names, input_feed):
        name, arr = next(iter(input_feed.items()))
        if len(arr) == 1:
            return self._session.run(output_names, input_feed)
        outs = [
            self._session.run(output_names, {name: arr[i : i + 1]})[0]
            for i in range(len(arr))
        ]
        return [np.concatenate(outs, axis=0)]


def _make_unitree_factory(env, policy_dir: Path, seed: int):
    import onnxruntime as ort
    import yaml

    onnx_path = policy_dir / "policy.onnx"
    yaml_path = policy_dir / "deploy.yaml"
    assert sha256(onnx_path) == UNITREE_POLICY_SHA
    assert sha256(yaml_path) == UNITREE_PARAMETERS_SHA
    cfg = yaml.safe_load(yaml_path.read_text())
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 1
    session = _BatchedOnnxSession(
        ort.InferenceSession(
            str(onnx_path), sess_options=opts, providers=["CPUExecutionProvider"]
        )
    )
    return lambda: IsaacLabG1Stand(env, cfg, session, seed)


def _upright_head_clearance(scene: dict, xy: tuple[float, float]) -> float:
    best = inf
    for b in scene["boxes"]:
        if b["kind"] != "roof":
            continue
        bx, by, bz = b["center"]
        lx, ly, lz = b["size"]
        bottom = bz - lz / 2
        if (
            abs(xy[0] - bx) <= lx / 2 + HEAD_RADIUS_M
            and abs(xy[1] - by) <= ly / 2 + HEAD_RADIUS_M
        ):
            best = min(best, bottom)
    return best


def _yaw_from_quat(q: tuple[float, float, float, float]) -> float:
    w, x, y, z = q
    return atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))


def _apply_nominal_physics(native, state) -> None:
    state.options["noise_level"] = 0.0
    state.push_interval.fill_(100000)
    ctrl = native.cat_controller
    ctrl.kp_scale.fill_(1.0)
    ctrl.kd_scale.fill_(1.0)
    ctrl.rfi_scale.zero_()


def _quiet_run_longest(quiet_flags: list[bool]) -> float:
    best = cur = 0
    for q in quiet_flags:
        cur = cur + 1 if q else 0
        best = max(best, cur)
    return round(best * DT, 3)


def _median_or_none(values: list[float]) -> float | None:
    return round(float(median(values)), 4) if values else None


@torch.inference_mode()
def _evaluate_arm(
    env,
    cat_actor,
    unitree_factory,
    scenes: list[dict],
    *,
    arm_name: str,
    blend_steps: int,
    chain_names: tuple[str, ...],
    chain_scenes: tuple[int, ...],
    chain_init_modes: tuple[ExpertMode, ...],
    n_ep: int,
    eval_seed: int,
    reference_initial: dict | None,
) -> tuple[dict, dict, dict]:
    state = env.cat_state
    native = env.unwrapped
    robot = native.scene["robot"].data
    total_envs = len(chain_names) * n_ep
    cfg = HandoffConfig(blend_steps=blend_steps)
    actor = MultiExpertHandoffActor(env, cat_actor, unitree_factory, cfg)
    try:
        _apply_nominal_physics(native, state)
        for c_idx, s_idx in enumerate(chain_scenes):
            torch.manual_seed(eval_seed + c_idx)
            if torch.cuda.is_available():
                torch.cuda.manual_seed_all(eval_seed + c_idx)
            ids = torch.arange(c_idx * n_ep, (c_idx + 1) * n_ep, device=env.device)
            state.allowed = (s_idx,)
            env.reset_slots(ids)
        torch.manual_seed(eval_seed)
        actor.unitree.rng.manual_seed(eval_seed + 100_000_000)
        state.allowed = tuple(range(len(scenes)))
        _apply_nominal_physics(native, state)
        actor.initialize_episodes(
            torch.arange(0, 2 * n_ep, device=env.device),
            ExpertMode.UNITREE_WALK,
        )
        actor.initialize_episodes(
            torch.arange(2 * n_ep, 3 * n_ep, device=env.device),
            ExpertMode.CAT_TRAVERSAL,
        )
        state._key = None
        state._last_common = None
        obs = native.observation_manager.compute()
        data = native.sim.data
        initial = dict(
            qpos=data.qpos.detach().cpu().numpy().copy(),
            qvel=data.qvel.detach().cpu().numpy().copy(),
            phase=state.gait.phase.detach().cpu().numpy().copy(),
            scene_ids=state.scene_ids.detach().cpu().numpy().copy(),
            goals=state.goals.detach().cpu().numpy().copy(),
            actor_obs=obs["actor"].detach().cpu().numpy().copy(),
        )
        if reference_initial is not None:
            for key, arr in initial.items():
                np.testing.assert_array_equal(
                    arr, reference_initial[key], err_msg=f"{arm_name}:{key}"
                )

        slot_states = []
        for slot in range(total_envs):
            c_idx = slot // n_ep
            s_idx = chain_scenes[c_idx]
            is_cat = chain_init_modes[c_idx] is ExpertMode.CAT_TRAVERSAL
            slot_states.append(
                dict(
                    slot=slot,
                    chain=chain_names[c_idx],
                    scene=scenes[s_idx],
                    init_mode=chain_init_modes[c_idx],
                    mode=chain_init_modes[c_idx],
                    active=True,
                    nav_steps=0,
                    bars_cleared=[False, False, False],
                    obstacle_cleared=False,
                    h1_done=is_cat,
                    h1_step=None,
                    h1_in_bounds=False,
                    h1_max_jump=0.0,
                    h1_stable_1s=None,
                    h2_done=is_cat,
                    h2_step=None,
                    h2_max_jump=0.0,
                    h2_stable_1s=None,
                    arrived_goal=False,
                    min_speed_at_goal=inf,
                    stand_dwell=0,
                    entered_stand=False,
                    stand_step=None,
                    stand_max_jump=0.0,
                    stand_steps=0,
                    stand_quiet_flags=[],
                    stand_final_2s_ang=[],
                    collision=False,
                    fall=False,
                    invalid=False,
                    nav_timeout=False,
                )
            )

        old_refresh = state.refresh
        step_flags = None

        def refresh(payload, controller, lengths, common):
            nonlocal step_flags
            fresh = state._last_common != common
            old_refresh(payload, controller, lengths, common)
            if fresh:
                centers, radii, _ = payload["foot_cover"]
                heels = (centers[:, :, 0] - radii[None, :]).amin(dim=1)
                step_flags = dict(
                    heels=heels.cpu().numpy().copy(),
                    flags=torch.stack(
                        [state.saved_outcomes[k] for k in FLAGS], 1
                    )
                    .cpu()
                    .numpy()
                    .copy(),
                )

        state.refresh = refresh
        try:
            max_total_steps = NAV_STEP_LIMIT + STAND_TARGET_STEPS + 50
            for step in range(1, max_total_steps + 1):
                _apply_nominal_physics(native, state)
                left_g = native.scene["cat_left_ground"].data.found.flatten(
                    1
                ).any(1)
                right_g = native.scene["cat_right_ground"].data.found.flatten(
                    1
                ).any(1)
                double_sup = (left_g & right_g).cpu().numpy()
                roots = (
                    robot.root_link_pos_w - native.scene.env_origins
                ).cpu().numpy()
                quats = robot.root_link_quat_w.cpu().numpy()
                lin_v = robot.root_link_lin_vel_w.norm(dim=-1).cpu().numpy()
                ang_v = robot.root_link_ang_vel_b.norm(dim=-1).cpu().numpy()

                in_stand_t = torch.tensor(
                    [
                        st["active"]
                        and st["mode"] is ExpertMode.UNITREE_STAND
                        for st in slot_states
                    ],
                    device=env.device,
                )
                if in_stand_t.any():
                    native.episode_length_buf[in_stand_t] = torch.clamp(
                        native.episode_length_buf[in_stand_t], max=900
                    )

                cmds = torch.zeros((total_envs, 3), device=env.device)
                target_modes = torch.tensor(
                    [_MODE_CODES[st["mode"]] for st in slot_states],
                    dtype=torch.int64,
                    device=env.device,
                )
                ramp_trigger = torch.zeros(
                    total_envs, dtype=torch.bool, device=env.device
                )

                for idx, st in enumerate(slot_states):
                    if not st["active"]:
                        continue
                    rx, ry, _ = roots[idx]
                    yaw = _yaw_from_quat(tuple(quats[idx].tolist()))
                    lin = float(lin_v[idx])
                    ang = float(ang_v[idx])
                    goal_xy = st["scene"]["goal"]
                    dist_goal = float(np.hypot(rx - goal_xy[0], ry - goal_xy[1]))

                    if st["mode"] is ExpertMode.UNITREE_WALK:
                        vx, vy, wz = compute_unitree_waypoint_command(
                            (float(rx), float(ry)),
                            (float(goal_xy[0]), float(goal_xy[1])),
                            yaw,
                            1.0,
                            UNITREE_LIMITS,
                        )
                        if not st["h1_done"] and step <= 25:
                            vx, vy, wz = 0.0, 0.0, 0.0
                        cmds[idx] = cmds.new_tensor((vx, vy, wz))

                        if not st["h1_done"]:
                            trig_x = (
                                -1.55
                                if st["chain"] == "hurdle_full_chain"
                                else -1.65
                            )
                            if rx >= trig_x:
                                st["h1_done"] = True
                                st["h1_step"] = step
                                st["h1_in_bounds"] = (
                                    abs(ry) < 0.35
                                    and abs(yaw) < 0.35
                                    and lin < 0.85
                                    and ang < 1.0
                                )
                                st["mode"] = ExpertMode.CAT_TRAVERSAL
                                target_modes[idx] = _MODE_CODES[
                                    ExpertMode.CAT_TRAVERSAL
                                ]
                                continue

                        if (
                            st["h2_done"]
                            and dist_goal <= 0.35
                            and not bool(actor.mixer.ramping[idx])
                        ):
                            ramp_trigger[idx] = True
                        if dist_goal <= 0.45:
                            st["arrived_goal"] = True
                            st["min_speed_at_goal"] = min(
                                st["min_speed_at_goal"], lin
                            )
                        head_clear = (
                            _upright_head_clearance(
                                st["scene"], (float(rx), float(ry))
                            )
                            >= cfg.stand_min_head_clearance_m
                        )
                        stand_ok = (
                            st["h2_done"]
                            and bool(actor.mixer.ramping[idx])
                            and dist_goal <= 0.45
                            and head_clear
                            and bool(double_sup[idx])
                            and lin < cfg.stand_enter_linear_m_s
                            and ang < cfg.stand_enter_angular_rad_s
                        )
                        st["stand_dwell"] = (
                            st["stand_dwell"] + 1 if stand_ok else 0
                        )
                        if (
                            st["stand_dwell"] >= cfg.stand_dwell_steps
                            or (
                                bool(actor.mixer.ramping[idx])
                                and int(actor.mixer.ramp_step[idx])
                                >= cfg.ramp_steps
                                and head_clear
                                and bool(double_sup[idx])
                                and ang < 1.0
                            )
                        ):
                            st["entered_stand"] = True
                            st["stand_step"] = step
                            st["mode"] = ExpertMode.UNITREE_STAND
                            target_modes[idx] = _MODE_CODES[
                                ExpertMode.UNITREE_STAND
                            ]

                    elif st["mode"] is ExpertMode.CAT_TRAVERSAL:
                        if st["chain"] != "cat_to_stand_indoor_chain":
                            if (
                                not st["h2_done"]
                                and st["obstacle_cleared"]
                                and (
                                    (
                                        st["chain"] == "hurdle_full_chain"
                                        and rx >= 1.60
                                    )
                                    or (
                                        st["chain"] == "low_roof_full_chain"
                                        and rx >= 1.15
                                    )
                                )
                            ):
                                st["h2_done"] = True
                                st["h2_step"] = step
                                st["mode"] = ExpertMode.UNITREE_WALK
                                target_modes[idx] = _MODE_CODES[
                                    ExpertMode.UNITREE_WALK
                                ]
                                vx, vy, wz = compute_unitree_waypoint_command(
                                    (float(rx), float(ry)),
                                    (float(goal_xy[0]), float(goal_xy[1])),
                                    yaw,
                                    1.0,
                                    UNITREE_LIMITS,
                                )
                                cmds[idx] = cmds.new_tensor((vx, vy, wz))
                        else:
                            if dist_goal <= 0.25:
                                st["arrived_goal"] = True
                                st["min_speed_at_goal"] = min(
                                    st["min_speed_at_goal"], lin
                                )
                            head_clear = (
                                _upright_head_clearance(
                                    st["scene"], (float(rx), float(ry))
                                )
                                >= cfg.stand_min_head_clearance_m
                            )
                            stand_ok = (
                                st["obstacle_cleared"]
                                and dist_goal <= 0.25
                                and head_clear
                                and bool(double_sup[idx])
                                and lin < cfg.stand_enter_linear_m_s
                                and ang < cfg.stand_enter_angular_rad_s
                            )
                            st["stand_dwell"] = (
                                st["stand_dwell"] + 1 if stand_ok else 0
                            )
                            if st["stand_dwell"] >= cfg.stand_dwell_steps:
                                st["entered_stand"] = True
                                st["stand_step"] = step
                                st["mode"] = ExpertMode.UNITREE_STAND
                                target_modes[idx] = _MODE_CODES[
                                    ExpertMode.UNITREE_STAND
                                ]

                actor.set_commands(cmds)
                if ramp_trigger.any():
                    actor.start_ramp_brake(ramp_trigger, cmds)
                actor.set_modes(target_modes)

                step_flags = None
                obs, _, done, _ = env.step(actor.predict(obs))
                assert step_flags is not None
                jumps = actor.last_target_jump_rad.cpu().numpy()
                after_roots = (
                    robot.root_link_pos_w - native.scene.env_origins
                ).cpu().numpy()
                after_lin = robot.root_link_lin_vel_w.norm(dim=-1).cpu().numpy()
                after_ang = robot.root_link_ang_vel_b.norm(dim=-1).cpu().numpy()
                after_quat = robot.root_link_quat_w.cpu().numpy()
                left_a = native.scene["cat_left_ground"].data.found.flatten(
                    1
                ).any(1)
                right_a = native.scene["cat_right_ground"].data.found.flatten(
                    1
                ).any(1)
                after_double = (left_a & right_a).cpu().numpy()
                done_np = done.cpu().numpy().astype(bool)

                for idx, st in enumerate(slot_states):
                    if not st["active"]:
                        continue
                    fl = step_flags["flags"][idx]
                    col = bool(fl[1:4].any())
                    fal = bool(fl[0])
                    inv = bool(fl[4])
                    if col:
                        st["collision"] = True
                    if fal:
                        st["fall"] = True
                    if inv:
                        st["invalid"] = True

                    h1s = st["h1_step"]
                    if h1s is not None and h1s <= step <= h1s + blend_steps + 2:
                        st["h1_max_jump"] = max(
                            st["h1_max_jump"], float(jumps[idx])
                        )
                    if (
                        h1s is not None
                        and st["h1_stable_1s"] is None
                        and (col or fal or inv)
                    ):
                        st["h1_stable_1s"] = False
                    elif (
                        h1s is not None
                        and st["h1_stable_1s"] is None
                        and step >= h1s + 50
                    ):
                        st["h1_stable_1s"] = True

                    h2s = st["h2_step"]
                    if h2s is not None and h2s <= step <= h2s + blend_steps + 2:
                        st["h2_max_jump"] = max(
                            st["h2_max_jump"], float(jumps[idx])
                        )
                    if (
                        h2s is not None
                        and st["h2_stable_1s"] is None
                        and (col or fal or inv)
                    ):
                        st["h2_stable_1s"] = False
                    elif (
                        h2s is not None
                        and st["h2_stable_1s"] is None
                        and step >= h2s + 50
                    ):
                        st["h2_stable_1s"] = True

                    ss = st["stand_step"]
                    if ss is not None and ss <= step <= ss + blend_steps + 2:
                        st["stand_max_jump"] = max(
                            st["stand_max_jump"], float(jumps[idx])
                        )

                    heel_x = float(step_flags["heels"][idx])
                    arx = float(after_roots[idx, 0])
                    ary = float(after_roots[idx, 1])
                    if st["scene"]["family"] == "bars":
                        bars = [
                            b for b in st["scene"]["boxes"] if b["kind"] == "bar"
                        ]
                        for bi, bar in enumerate(bars):
                            back = bar["center"][0] + bar["size"][0] / 2
                            half = bar["size"][1] / 2
                            if (
                                abs(ary - bar["center"][1]) < half
                                and heel_x > back + 0.015
                            ):
                                st["bars_cleared"][bi] = True
                        st["obstacle_cleared"] = all(st["bars_cleared"])
                    else:
                        roof = next(
                            b
                            for b in st["scene"]["boxes"]
                            if b["kind"] == "roof"
                        )
                        back = roof["center"][0] + roof["size"][0] / 2
                        if arx > back + 0.05 and abs(ary) < 1.0:
                            st["obstacle_cleared"] = True

                    if st["mode"] is ExpertMode.UNITREE_STAND:
                        st["stand_steps"] += 1
                        qw, qx, qy, qz = after_quat[idx].tolist()
                        tilt = float(
                            np.hypot(
                                2.0 * (qx * qz - qw * qy),
                                2.0 * (qw * qx + qy * qz),
                            )
                        )
                        quiet = (
                            not (col or fal or inv)
                            and bool(after_double[idx])
                            and float(after_lin[idx]) < 0.10
                            and float(after_ang[idx]) < 0.20
                            and tilt < 0.20
                        )
                        st["stand_quiet_flags"].append(quiet)
                        if (
                            st["stand_steps"]
                            > STAND_TARGET_STEPS - FINAL_QUIET_STEPS
                        ):
                            st["stand_final_2s_ang"].append(
                                float(after_ang[idx])
                            )
                        if (
                            st["stand_steps"] >= STAND_TARGET_STEPS
                            or col
                            or fal
                            or inv
                        ):
                            st["active"] = False
                    else:
                        st["nav_steps"] += 1
                        if col or fal or inv or done_np[idx]:
                            st["active"] = False
                        elif st["nav_steps"] >= NAV_STEP_LIMIT:
                            st["nav_timeout"] = True
                            st["active"] = False

                if not any(st["active"] for st in slot_states):
                    break
        finally:
            state.refresh = old_refresh

        arm_summary = {}
        arm_rows = {}
        for cname, init_m in zip(chain_names, chain_init_modes, strict=True):
            crows = [st for st in slot_states if st["chain"] == cname]
            n = len(crows)
            is_two_stage = init_m is ExpertMode.UNITREE_WALK
            stand_survived = [
                st["entered_stand"]
                and st["stand_steps"] >= STAND_TARGET_STEPS
                and not (st["collision"] or st["fall"] or st["invalid"])
                for st in crows
            ]
            stand_quiet_final = [
                surv
                and len(st["stand_quiet_flags"]) >= FINAL_QUIET_STEPS
                and all(st["stand_quiet_flags"][-FINAL_QUIET_STEPS:])
                for surv, st in zip(stand_survived, crows, strict=True)
            ]
            entry = dict(
                n=n,
                obstacle_cleared=sum(
                    1 for st in crows if st["obstacle_cleared"]
                ),
                arrived_goal=sum(1 for st in crows if st["arrived_goal"]),
                entered_stand=sum(1 for st in crows if st["entered_stand"]),
                stand_survived_12s=sum(1 for x in stand_survived if x),
                stand_quiet_final_2s=sum(1 for x in stand_quiet_final if x),
                full_chain_safe_12s=sum(
                    1
                    for surv, st in zip(stand_survived, crows, strict=True)
                    if surv and st["obstacle_cleared"]
                ),
                collision=sum(1 for st in crows if st["collision"]),
                fall=sum(1 for st in crows if st["fall"]),
                nav_timeout=sum(1 for st in crows if st["nav_timeout"]),
                min_speed_at_goal_median=_median_or_none(
                    [
                        st["min_speed_at_goal"]
                        for st in crows
                        if st["min_speed_at_goal"] < inf
                    ]
                ),
                stand_max_jump_median=_median_or_none(
                    [
                        st["stand_max_jump"]
                        for st in crows
                        if st["stand_step"] is not None
                    ]
                ),
                stand_longest_quiet_s_median=_median_or_none(
                    [
                        _quiet_run_longest(st["stand_quiet_flags"])
                        for st in crows
                        if st["entered_stand"]
                    ]
                ),
                stand_final_2s_ang_p95_median=_median_or_none(
                    [
                        float(np.percentile(st["stand_final_2s_ang"], 95))
                        for st in crows
                        if len(st["stand_final_2s_ang"]) >= FINAL_QUIET_STEPS
                    ]
                ),
            )
            if is_two_stage:
                entry.update(
                    reached_h1=sum(
                        1 for st in crows if st["h1_step"] is not None
                    ),
                    h1_in_bounds=sum(
                        1 for st in crows if st["h1_in_bounds"]
                    ),
                    h1_stable_1s=sum(
                        1 for st in crows if st["h1_stable_1s"] is True
                    ),
                    h1_max_jump_median=_median_or_none(
                        [
                            st["h1_max_jump"]
                            for st in crows
                            if st["h1_step"] is not None
                        ]
                    ),
                    reached_h2=sum(
                        1 for st in crows if st["h2_step"] is not None
                    ),
                    h2_stable_1s=sum(
                        1 for st in crows if st["h2_stable_1s"] is True
                    ),
                    h2_max_jump_median=_median_or_none(
                        [
                            st["h2_max_jump"]
                            for st in crows
                            if st["h2_step"] is not None
                        ]
                    ),
                )
            arm_summary[cname] = entry
            arm_rows[cname] = [
                surv and st["obstacle_cleared"]
                for surv, st in zip(stand_survived, crows, strict=True)
            ]
        return initial, arm_summary, arm_rows
    finally:
        actor.restore()


@torch.inference_mode()
def run_paired_eval(args) -> None:
    cat_ckpt = args.cat_checkpoint.resolve()
    assert sha256(cat_ckpt) == CAT_EXPERT_SHA256
    root, scenes = prepare_handoff_assets(args.archive, args.output)
    n_ep = args.episodes
    chain_names = (
        "hurdle_full_chain",
        "low_roof_full_chain",
        "cat_to_stand_indoor_chain",
    )
    chain_scenes = (0, 1, 0)
    chain_init_modes = (
        ExpertMode.UNITREE_WALK,
        ExpertMode.UNITREE_WALK,
        ExpertMode.CAT_TRAVERSAL,
    )
    total_envs = len(chain_names) * n_ep
    env, protocol = _build_env(
        root, scenes, num_envs=total_envs, seed=args.eval_seed, device=args.device
    )
    cat_actor = _load_cat_actor(cat_ckpt, env, protocol, args.device)
    unitree_factory = _make_unitree_factory(
        env, args.unitree_dir.resolve(), args.eval_seed
    )
    arms = (("direct", 1), ("smooth", args.smooth_blend_steps))

    reference_initial = None
    all_rows = {}
    all_summaries = {}
    try:
        for arm_name, blend_steps in arms:
            initial, arm_summary, arm_rows = _evaluate_arm(
                env,
                cat_actor,
                unitree_factory,
                scenes,
                arm_name=arm_name,
                blend_steps=blend_steps,
                chain_names=chain_names,
                chain_scenes=chain_scenes,
                chain_init_modes=chain_init_modes,
                n_ep=n_ep,
                eval_seed=args.eval_seed,
                reference_initial=reference_initial,
            )
            if reference_initial is None:
                reference_initial = initial
            all_summaries[arm_name] = arm_summary
            all_rows[arm_name] = arm_rows
            print(
                f"[p2b-p4b] {arm_name} (blend={blend_steps}): "
                f"{json.dumps(arm_summary)}",
                flush=True,
            )

        paired = {}
        for cname in chain_names:
            d_ok = all_rows["direct"][cname]
            s_ok = all_rows["smooth"][cname]
            paired[cname] = dict(
                smooth_gain=sum(
                    1 for s, d in zip(s_ok, d_ok, strict=True) if s and not d
                ),
                smooth_loss=sum(
                    1 for s, d in zip(s_ok, d_ok, strict=True) if not s and d
                ),
            )

        summary = dict(
            stage="p2b_p4b_handoffs",
            cat_checkpoint=str(cat_ckpt),
            cat_checkpoint_sha256=CAT_EXPERT_SHA256,
            unitree_policy_sha256=UNITREE_POLICY_SHA,
            eval_seed=args.eval_seed,
            episodes_per_chain=n_ep,
            exact_initial_state_matched=True,
            nominal_conditions=True,
            stand_horizon_s=STAND_TARGET_STEPS * DT,
            arms=all_summaries,
            paired_smooth_vs_direct=paired,
        )
        write_json(args.output / "summary.json", summary)
    finally:
        env.close()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--stage", choices=("prepare", "eval"), required=True
    )
    parser.add_argument(
        "--archive",
        type=Path,
        default=CODE / "runs/g1-cat-paired-routes-20261120",
    )
    parser.add_argument(
        "--cat-checkpoint",
        type=Path,
        default=CODE
        / "runs/g1-p2a-hurdle-retrain-20261203-v2/train/model_80.pt",
    )
    parser.add_argument(
        "--unitree-dir",
        type=Path,
        default=CODE / "runs/g1-unitree-velocity-corridor-20261125/upstream",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=CODE / "runs/g1-p2b-p4b-handoffs-20261203",
    )
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--eval-seed", type=int, default=20261203)
    parser.add_argument("--episodes", type=int, default=32)
    parser.add_argument("--smooth-blend-steps", type=int, default=10)
    args = parser.parse_args()
    args.archive = args.archive.resolve()
    args.output = args.output.resolve()
    args.output.mkdir(parents=True, exist_ok=True)
    if args.stage == "prepare":
        t0 = time.perf_counter()
        root, scenes = prepare_handoff_assets(args.archive, args.output)
        print(
            f"[prepare] {len(scenes)} scenes ready at {root} "
            f"in {time.perf_counter() - t0:.2f} s",
            flush=True,
        )
    else:
        run_paired_eval(args)


if __name__ == "__main__":
    main()
