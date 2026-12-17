"""Evaluate dynamic corridor planning with frozen CAT or Unitree velocity control."""

import argparse
import json
from dataclasses import dataclass, replace
from itertools import pairwise
from math import atan2, ceil, cos, hypot, sin
from pathlib import Path
from statistics import median
from unittest.mock import patch

import mujoco
import numpy as np
import torch
from train_cat_curriculum import config, contract, make_env, sha256, write_json

from embodied_learning.data.field_scenes import load_scene_manifest
from embodied_learning.policies.cat_unitree_isaac import (
    IsaacLabG1Stand,
    native_joint_values,
)
from embodied_learning.policies.field_policy import load_teacher
from embodied_learning.protocols.imitation import PolicyContract
from embodied_learning.simulators.mjlab import cat_traversal as native_cat
from embodied_learning.simulators.mjlab.cat_geometry import CollisionEnvelope
from embodied_learning.tasks.cat_corridor_avoidance import (
    CorridorTracker,
    compute_unitree_waypoint_command,
    detect_corridor_obstacle,
)
from embodied_learning.tasks.cat_curriculum import validate_transfer
from embodied_learning.tasks.cat_foot_guidance import prepare_foot_cache
from embodied_learning.tasks.cat_high_level_planner import (
    Bounds,
    BrakingOption,
    Motion,
    MotionCandidate,
    StaticRoute,
    TimedSweep,
    choose_dynamic_motion,
)
from embodied_learning.tasks.field_assets import load_field_cache, prepare_fields

DT = 0.02
APPEAR_STEP = 115
BLOCKER_X = 0.0
ROBOT_RADIUS_M = 0.37
UNITREE_REVISION = "4960b84732b0c2ec593dccbfe963fda1bcd7b1e3"
UNITREE_POLICY_SHA = (
    "610c27e463a8f666aa50a06346678c00b4df3859f10b54bcc1f817c28251406f"
)
UNITREE_PARAMETERS_SHA = (
    "64b04c0596a7010f39f8ac6e9ec46dc750141063cdcf2d42c83ecc444e57bc63"
)
FIXTURE_HALF_SIZE = (0.23, 0.31, 0.72)
GOALS = (
    (3.0, 0.0, 0.8),
    (-1.15, 1.12, 0.8),
    (1.15, 1.12, 0.8),
    (-1.15, -1.12, 0.8),
    (1.15, -1.12, 0.8),
)


@dataclass(frozen=True)
class Scenario:
    width: float
    expected: Motion
    lateral_speed: float = 0.0
    appearance_step: int = APPEAR_STEP
    start_y: float | None = None

    def fixture_pose(self, step):
        if step < self.appearance_step:
            return (BLOCKER_X, 0.0, -100.0)
        start_y = (
            self.start_y
            if self.start_y is not None
            else (-0.42 if self.lateral_speed else 0.0)
        )
        y = min(
            1.47, start_y + self.lateral_speed * (step - self.appearance_step) * DT
        )
        return (BLOCKER_X, y, 0.72)


SCENARIOS = {
    "crossing": Scenario(1.90, Motion.SLOW, 0.50),
    "crossing_conflict": Scenario(
        1.90, Motion.SLOW, 0.50, appearance_step=150, start_y=-1.47
    ),
    "bypass": Scenario(1.90, Motion.RIGHT),
    "blocked": Scenario(0.82, Motion.STOP),
}


def robot_fixture(half_size):
    """Create the moving collision fixture without adding a second policy."""
    if half_size != FIXTURE_HALF_SIZE:
        return BOX_SPEC(half_size)
    spec = mujoco.MjSpec()
    body = spec.worldbody.add_body(name="box")
    for name, pos, size in (
        ("torso", (0, 0, 0.24), (0.22, 0.29, 0.22)),
        ("head", (0.01, 0, 0.60), (0.13, 0.13, 0.12)),
        ("left_leg", (0, 0.14, -0.34), (0.15, 0.095, 0.34)),
        ("right_leg", (0, -0.14, -0.34), (0.15, 0.095, 0.34)),
    ):
        body.add_geom(
            name=name,
            type=mujoco.mjtGeom.mjGEOM_BOX,
            pos=pos,
            size=size,
            rgba=(0.21, 0.43, 0.72, 1),
        )
    return spec


BOX_SPEC = native_cat._box_spec


def prepare_fixture(archive, root, width):
    """Build matching static fields; the moving fixture starts below the map."""
    benchmark = archive / "experiment"
    stage = root / "stages/9"
    stage.mkdir(parents=True, exist_ok=True)
    settings = json.loads((benchmark / "stages/9/config.json").read_text())
    settings["scenes"][0].update(
        origin=[-3.75, -2.2, -0.20],
        shape=[189, 111, 49],
        goals=GOALS if width > 1 else GOALS[:1],
        boxes=[
            {
                "center": [0, side * (width + 0.06), 0.90],
                "half_size": [3.70, 0.06, 0.90],
            }
            for side in (-1, 1)
        ]
        + [{"center": [0.0, 0.0, -100.0], "half_size": FIXTURE_HALF_SIZE}],
    )
    settings = json.loads(json.dumps(settings))
    protocol_bytes = (benchmark / "protocol.json").read_bytes()
    path = stage / "config.json"
    if (stage / "assets.json").exists():
        if (
            json.loads(path.read_text()) != settings
            or (root / "protocol.json").read_bytes() != protocol_bytes
        ):
            raise ValueError("Existing fixture settings differ.")
        return
    (root / "protocol.json").write_bytes(protocol_bytes)
    write_json(path, settings)
    protocol = json.loads(protocol_bytes)
    manifest = load_scene_manifest(path)
    fields, feet = stage / "fields", stage / "foot_fields"
    prepare_fields(manifest, fields, source_profile=settings["source_profile"])
    base = load_field_cache(
        fields / "manifest.json",
        manifest,
        device="cpu",
        source_profile=settings["source_profile"],
    )
    bank = prepare_foot_cache(base, manifest, feet, radius=protocol["foot_radius_m"])
    write_json(
        stage / "assets.json",
        dict(
            fields=str(fields),
            foot_fields=str(feet),
            config_sha256=sha256(path),
            composite_cache_identity=bank.cache_identity,
        ),
    )


class ForwardLidar:
    """CPU MuJoCo scan of actual moving geometry at the current MJLab pose."""

    def __init__(self, native):
        self.model = native.sim.mj_model
        self.source = native.sim.data
        self.data = mujoco.MjData(self.model)
        az, el = np.meshgrid(
            np.deg2rad(np.linspace(-85, 85, 101)),
            np.deg2rad(np.linspace(-27, 9, 13)),
        )
        self.local_dirs = np.stack(
            (np.cos(el) * np.cos(az), np.cos(el) * np.sin(az), np.sin(el)), axis=-1
        ).reshape(-1, 3)
        self.geom_ids = np.empty(len(self.local_dirs), dtype=np.int32)
        self.ranges = np.empty(len(self.local_dirs), dtype=np.float64)
        self.self_geoms = np.array(
            [
                self.model.geom(i).name.startswith("robot/")
                for i in range(self.model.ngeom)
            ]
        )
        self.head = self.model.site("robot/head").id

    def scan(self):
        self.data.qpos[:] = self.source.qpos[0].cpu().numpy()
        self.data.mocap_pos[:] = self.source.mocap_pos[0].cpu().numpy()
        self.data.mocap_quat[:] = self.source.mocap_quat[0].cpu().numpy()
        mujoco.mj_fwdPosition(self.model, self.data)
        rotation = self.data.site_xmat[self.head].reshape(3, 3)
        heading = np.arctan2(rotation[1, 0], rotation[0, 0])
        c, s = np.cos(heading), np.sin(heading)
        yaw = np.array(((c, -s, 0), (s, c, 0), (0, 0, 1)))
        origin = self.data.site_xpos[self.head] + yaw @ np.array((0.13, 0, 0))
        directions = np.ascontiguousarray(self.local_dirs @ yaw.T)
        mujoco.mj_multiRay(
            self.model,
            self.data,
            origin,
            directions.flatten(),
            None,
            True,
            -1,
            self.geom_ids,
            self.ranges,
            None,
            len(directions),
            4.0,
        )
        mask = (self.geom_ids >= 0) & ~self.self_geoms[self.geom_ids.clip(min=0)]
        return origin + self.ranges[mask, None] * directions[mask]


class UnitreeCorridorActor:
    """Track the waypoint through Unitree's body-frame velocity interface."""

    def __init__(self, env, policy_dir, seed):
        import onnxruntime as ort
        import yaml

        checkpoint, parameters = (
            policy_dir / "policy.onnx",
            policy_dir / "deploy.yaml",
        )
        if (
            sha256(checkpoint) != UNITREE_POLICY_SHA
            or sha256(parameters) != UNITREE_PARAMETERS_SHA
        ):
            raise ValueError("Expected the fixed Unitree RL Lab Velocity v0 export.")
        config = yaml.safe_load(parameters.read_text())
        session_config = ort.SessionOptions()
        session_config.intra_op_num_threads = 1
        session = ort.InferenceSession(
            str(checkpoint),
            sess_options=session_config,
            providers=["CPUExecutionProvider"],
        )
        self.actor = IsaacLabG1Stand(env, config, session, seed)
        self.commands = self.actor.last_action.new_zeros((env.num_envs, 3))
        ranges = config["commands"]["base_velocity"]["ranges"]
        self.limit_tuples = tuple(
            (float(ranges[k][0]), float(ranges[k][1]))
            for k in ("lin_vel_x", "lin_vel_y", "ang_vel_z")
        )
        self.limits = self.commands.new_tensor(self.limit_tuples)

    def start(self):
        """Initialize the G1 at the official nominal joint pose and gains."""
        actor = self.actor
        nominal = native_joint_values(actor.default[None], actor.control.indices)
        actor.robot.write_joint_state_to_sim(nominal, torch.zeros_like(nominal))
        actor.control.targets.copy_(actor.default)
        actor.last_action.zero_()
        actor.history.frames.zero_()
        actor.pending_target.copy_(actor.default)
        self.commands.zero_()
        actor.native.sim.forward()
        actor.native.sim.sense()
        actor.native.cat_state._key = None
        if not getattr(self, "_action_hooked", False):
            process = actor.control.process_action

            def apply_targets(dummy):
                process(dummy)
                actor.control.targets.copy_(actor.pending_target)

            actor.control.process_action = apply_targets
            self._action_hooked = True

    def set_waypoint(self, xy, target, gain, step):
        w, x, y, z = self.actor.robot.data.root_link_quat_w[0].tolist()
        heading = atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))
        vx, vy, wz = compute_unitree_waypoint_command(
            xy,
            (float(target[0]), float(target[1])),
            heading,
            gain,
            self.limit_tuples,
        )
        self.commands.copy_(self.commands.new_tensor((vx, vy, wz)))
        if step <= 25:
            self.commands.zero_()

    def predict(self, _observations):
        action = self.actor.predict_velocity(self.commands)
        self.actor.last_action.copy_(action)
        return torch.zeros_like(self.actor.control.actions)


def footprint(a, b, radius=ROBOT_RADIUS_M):
    return Bounds(
        tuple(min(i, j) - radius for i, j in zip(a, b, strict=True)),
        tuple(max(i, j) + radius for i, j in zip(a, b, strict=True)),
    )


def motion_sweeps(points, speed):
    """Approximate the footprint in contiguous 250 ms pieces."""
    sweeps = []
    time_s = 0.0
    for a, b in pairwise(points):
        duration = hypot(b[0] - a[0], b[1] - a[1]) / speed
        pieces = ceil(duration / 0.25)
        for i in range(pieces):
            u, v = i / pieces, (i + 1) / pieces
            x = tuple(p + (q - p) * u for p, q in zip(a, b, strict=True))
            y = tuple(p + (q - p) * v for p, q in zip(a, b, strict=True))
            end = min(5.5, time_s + duration / pieces)
            sweeps.append(TimedSweep(time_s, end, footprint(x, y)))
            time_s = end
            if time_s >= 5.5:
                return tuple(sweeps)
    return tuple(sweeps)


def decide(
    xy, width, predictions, now_s, speed, active_motion, *, stop_profile="step"
):
    """Evaluate measured occupancy against the mapped corridor maneuvers."""
    straight = (xy, (3.0, 0.0))
    candidates = [
        MotionCandidate(Motion.CONTINUE, motion_sweeps(straight, 0.52), 0),
    ]
    prediction = predictions[0]
    if abs(prediction.velocity_m_s[1]) >= 0.15:
        candidates.append(
            MotionCandidate(Motion.SLOW, motion_sweeps(straight, 0.35), 1)
        )
    for mode, ids, cost in ((Motion.RIGHT, (3, 4), 2), (Motion.LEFT, (1, 2), 2.1)):
        if (
            width > abs(GOALS[ids[0]][1]) + ROBOT_RADIUS_M + 0.12
            and xy[0] < GOALS[ids[0]][0] - 0.15
        ):
            points = (xy, GOALS[ids[0]][:2], GOALS[ids[1]][:2], (3.0, 0.0))
            candidates.append(
                MotionCandidate(mode, motion_sweeps(points, 0.48), cost)
            )
    brake = None
    if speed <= 0.70:
        # Reserve room for both the reduced-speed approach and the stop.
        reduced_approach = active_motion is Motion.SLOW and speed <= 0.44
        if stop_profile == "ramp":
            travel_m = 0.38 if reduced_approach else 0.50
        else:
            travel_m = 0.48 if reduced_approach else 0.84
        after = (xy[0] + travel_m, xy[1])
        swept = TimedSweep(0, 4.5, footprint(xy, after))
        gap = max(0.0, prediction.bounds.lower[0] - xy[0] - ROBOT_RADIUS_M)
        brake = BrakingOption(swept, gap, 0.08, travel_m - 0.08, 0.12)
    decision = choose_dynamic_motion(
        tuple(candidates), predictions, brake, now_s=now_s
    )
    if active_motion is Motion.SLOW and decision.motion not in (
        Motion.SLOW,
        Motion.CONTINUE,
    ):
        # Recheck a short, low-speed advance before committing to a detour on
        # one noisy velocity estimate. Reserve the stopping distance after it.
        clear_at = prediction.during(now_s + 4.0, now_s + 4.0)
        advance = max(speed, 0.35) * 0.10
        if (
            clear_at is not None
            and brake is not None
            and brake.gap_m - advance
            >= brake.response_m + brake.braking_m + brake.margin_m
            and (clear_at.lower[1] > 0.55 or clear_at.upper[1] < -0.55)
        ):
            prefix = TimedSweep(0, 0.10, footprint(xy, (xy[0] + advance, xy[1])))
            continuation = MotionCandidate(Motion.SLOW, (prefix,), 0)
            retry = choose_dynamic_motion(
                (continuation,), predictions, brake, now_s=now_s
            )
            if retry.motion is Motion.SLOW:
                return retry
    return decision


def _apply_pose_offset(native, pose_offset):
    """Shift initial root XY and yaw deterministically without touching Z."""
    dx, dy, dyaw = pose_offset
    if dx == 0.0 and dy == 0.0 and dyaw == 0.0:
        return
    robot_ent = native.scene["robot"]
    data = robot_ent.data
    root = torch.zeros((1, 13), dtype=data.root_link_pos_w.dtype, device=data.device)
    root[:, :3] = data.root_link_pos_w[:1]
    root[:, 0] += dx
    root[:, 1] += dy
    w, x, y, z = data.root_link_quat_w[0].tolist()
    c, s = cos(dyaw / 2), sin(dyaw / 2)
    root[:, 3:7] = root.new_tensor(
        [[c * w - s * z, c * x - s * y, c * y + s * x, c * z + s * w]]
    )
    robot_ent.write_root_state_to_sim(
        root, env_ids=torch.tensor([0], device=data.device)
    )
    native.sim.forward()
    native.sim.sense()


def run_episode(
    env,
    actor,
    scenario,
    *,
    planner_enabled=True,
    occupancy_mode="predicted",
    stop_profile="step",
    episode_seed=None,
    pose_offset=(0.0, 0.0, 0.0),
):
    if occupancy_mode not in ("predicted", "instant"):
        raise ValueError(f"Unsupported occupancy_mode: {occupancy_mode}")
    if stop_profile not in ("step", "ramp"):
        raise ValueError(f"Unsupported stop_profile: {stop_profile}")
    native = env.unwrapped
    state = env.cat_state
    robot = native.scene["robot"].data
    tracker = CorridorTracker(
        lateral_only=True,
        estimate_velocity=(occupancy_mode == "predicted"),
    )
    lidar = ForwardLidar(native)
    entity = native.scene["obstacle_0_2"]
    env_id = torch.tensor([0], device=env.device)
    waypoints = state.goals.new_tensor(state.manifest.scenes[0].goals)
    envelope = CollisionEnvelope.from_model(native.sim.mj_model, env.device)
    model = native.sim.mj_model
    fixture_ids = [
        i
        for i in range(model.ngeom)
        if model.geom(i).name.startswith("obstacle_0_2/")
    ]
    fixture_sizes = torch.tensor(model.geom_size[fixture_ids], device=env.device)
    targets = {Motion.LEFT: (1, 2, 0), Motion.RIGHT: (3, 4, 0)}
    active_route = None
    motion = Motion.CONTINUE
    gain = 1.0
    refresh = state.refresh
    prev_corridor = state.traversal_safety.corridor
    start_pos = None
    stop_step = None
    stop_start_gain = 0.68
    braking_deadline_x = None
    zero_command_step = None
    goal_idx = 0

    def follow(payload, controller, steps, common):
        state.goal_ids.fill_(goal_idx)
        state.goals.copy_(waypoints[goal_idx][None])
        refresh(payload, controller, steps, common)

    def command_for_route(command, root, scene_ids):
        cmd = command.clone()
        cmd[:, 1:] *= gain
        return (cmd if gain else torch.zeros_like(cmd)), cmd.new_zeros(len(cmd))

    state.refresh = follow
    state.traversal_safety.corridor = command_for_route
    try:
        state.options["noise_level"] = 0.0
        if episode_seed is not None:
            native.cfg.seed = int(episode_seed)
        seed_val = int(native.cfg.seed)
        torch.manual_seed(seed_val)
        env.reset_slots(env_id)
        hidden_pose = waypoints.new_tensor([(BLOCKER_X, 0.0, -100.0, 1, 0, 0, 0)])
        hidden_pose[:, :3] += native.scene.env_origins
        entity.write_mocap_pose_to_sim(hidden_pose, env_ids=env_id)
        state.push_interval.fill_(100000)
        native.cat_controller.kp_scale.fill_(1)
        native.cat_controller.kd_scale.fill_(1)
        native.cat_controller.rfi_scale.zero_()
        official = isinstance(actor, UnitreeCorridorActor)
        if official:
            if episode_seed is not None:
                actor.actor.rng.manual_seed(seed_val + 100_000_000)
            actor.start()
        _apply_pose_offset(native, pose_offset)
        init_pos = robot.root_link_pos_w[0] - native.scene.env_origins[0]
        initial_root_xy = tuple(float(v) for v in init_pos[:2].tolist())
        iw, ix, iy, iz = robot.root_link_quat_w[0].tolist()
        initial_root_yaw = float(
            atan2(2 * (iw * iz + ix * iy), 1 - 2 * (iy * iy + iz * iz))
        )
        trace, events, scans = [], [], []
        detection_step = None
        first_decision_step = None
        last_measured_bounds = None
        quiet = 0
        longest_quiet = 0
        clear_scans = 0
        recovered = False
        stopped_recovered = False
        min_clearance = float("inf")
        collision = fall = arrived = parked = False
        obs = env.get_observations()
        appearance = scenario.appearance_step
        for step in range(1, 1001):
            if step == appearance or step > appearance and scenario.lateral_speed:
                pose = waypoints.new_tensor(
                    [(*scenario.fixture_pose(step), 1, 0, 0, 0)]
                )
                pose[:, :3] += native.scene.env_origins
                entity.write_mocap_pose_to_sim(pose, env_ids=env_id)
            now_s = (step - 1) * DT
            position = robot.root_link_pos_w[0] - native.scene.env_origins[0]
            xy = tuple(position[:2].tolist())
            speed = float(robot.root_link_lin_vel_w[0, :2].norm())
            angular = float(robot.root_link_ang_vel_w[0].norm())
            if step > appearance:
                data = native.sim.data
                centers = envelope.world_centers(
                    data.geom_xpos,
                    data.geom_xmat.reshape(1, -1, 3, 3),
                    native.scene.env_origins,
                )[0]
                boxes = data.geom_xpos[0, fixture_ids] - native.scene.env_origins[0]
                gaps = (
                    (centers[:, None] - boxes).abs() - fixture_sizes
                ).clamp_min(0)
                min_clearance = min(
                    min_clearance,
                    float((gaps.norm(dim=-1) - envelope.radii[:, None]).min()),
                )
            if active_route is not None:
                goal_idx = active_route.advance(xy, in_corridor=abs(xy[1]) > 0.80)
            if step % 5 == 0:
                hits = lidar.scan() - native.scene.env_origins[0].cpu().numpy()
                detection = detect_corridor_obstacle(hits, scenario.width)
                track = tracker.observe(detection, now_s)
                scan = dict(
                    step=step,
                    hit=detection,
                    velocity=None if track is None else track.velocity_m_s,
                )
                scans.append(scan)
                if detection is not None and detection_step is None:
                    detection_step = step
                if detection is not None and track is not None:
                    last_measured_bounds = track.bounds
                if (
                    planner_enabled
                    and active_route is None
                    and motion
                    not in (
                        Motion.STOP,
                        Motion.UNAVAILABLE,
                    )
                ):
                    if track is None:
                        obscured_ahead = (
                            last_measured_bounds is not None
                            and xy[0]
                            < last_measured_bounds.upper[0] + ROBOT_RADIUS_M
                            and last_measured_bounds.lower[1]
                            < ROBOT_RADIUS_M + 0.12
                            and last_measured_bounds.upper[1]
                            > -ROBOT_RADIUS_M - 0.12
                        )
                        next_motion = (
                            Motion.UNAVAILABLE if obscured_ahead else Motion.CONTINUE
                        )
                    elif not tracker.has_velocity:
                        # Reduce speed for the first two detections without
                        # declaring a forecast-based maneuver prematurely.
                        next_motion = None
                    else:
                        if (
                            detection_step is not None
                            and first_decision_step is None
                        ):
                            first_decision_step = step
                        decision = decide(
                            xy,
                            scenario.width,
                            (track,),
                            now_s,
                            speed,
                            motion,
                            stop_profile=stop_profile,
                        )
                        next_motion = decision.motion
                        scan["rejected"] = {
                            mode.value: reason
                            for mode, reason in decision.rejected.items()
                        }
                    if motion is Motion.SLOW and next_motion is Motion.CONTINUE:
                        clear_scans += 1
                        if clear_scans < 2:
                            next_motion = Motion.SLOW
                    else:
                        clear_scans = 0
                    if next_motion is not None and next_motion is not motion:
                        events.append(
                            dict(
                                step=step,
                                motion=next_motion.value,
                                xy=xy,
                                speed_m_s=speed,
                            )
                        )
                        motion = next_motion
                        if motion in targets:
                            active_route = StaticRoute(
                                targets[motion], tuple(p[:2] for p in GOALS)
                            )
                            goal_idx = active_route.goal
                        if motion in (Motion.STOP, Motion.UNAVAILABLE):
                            start_pos = xy
                            stop_step = step
                            stop_start_gain = min(gain, 0.68)
                            if motion is Motion.STOP:
                                braking_deadline_x = track.bounds.lower[0] - 0.95
                    if next_motion is None:
                        gain = 0.68
                    elif stop_profile == "ramp" and motion is Motion.STOP:
                        gain = stop_start_gain
                    else:
                        gain = {
                            Motion.SLOW: 0.38,
                            Motion.STOP: 0.46,
                            Motion.UNAVAILABLE: 0.0,
                        }.get(motion, 1.0)
                elif (
                    planner_enabled
                    and active_route is None
                    and motion in (Motion.STOP, Motion.UNAVAILABLE)
                ):
                    if track is None:
                        obscured_ahead = (
                            last_measured_bounds is not None
                            and xy[0]
                            < last_measured_bounds.upper[0] + ROBOT_RADIUS_M
                            and last_measured_bounds.lower[1]
                            < ROBOT_RADIUS_M + 0.12
                            and last_measured_bounds.upper[1]
                            > -ROBOT_RADIUS_M - 0.12
                        )
                        clear_now = not obscured_ahead
                    elif tracker.has_velocity:
                        check = decide(
                            xy,
                            scenario.width,
                            (track,),
                            now_s,
                            speed,
                            Motion.CONTINUE,
                            stop_profile=stop_profile,
                        )
                        clear_now = check.motion is Motion.CONTINUE
                    else:
                        clear_now = False
                    if clear_now:
                        clear_scans += 1
                        if clear_scans >= 2:
                            events.append(
                                dict(
                                    step=step,
                                    motion=Motion.CONTINUE.value,
                                    xy=xy,
                                    speed_m_s=speed,
                                )
                            )
                            motion = Motion.CONTINUE
                            gain = 1.0
                            stop_step = None
                            zero_command_step = None
                            braking_deadline_x = None
                            clear_scans = 0
                            quiet = 0
                    else:
                        clear_scans = 0
            both = all(
                bool(native.scene[f"cat_{side}_ground"].data.found.any())
                for side in ("left", "right")
            )
            tilt = float(robot.projected_gravity_b[0, :2].norm())
            if motion is Motion.STOP and zero_command_step is None:
                if stop_profile == "ramp":
                    elapsed = step - stop_step
                    gain = max(0.0, stop_start_gain * (1.0 - elapsed / 40.0))
                    settled = both and speed < 0.15 and angular < 0.45
                    if elapsed >= 40 or xy[0] >= braking_deadline_x or settled:
                        gain = 0.0
                        zero_command_step = step
                else:
                    settled_approach = both and speed < 0.26 and angular < 0.65
                    at_limit = (
                        xy[0] >= braking_deadline_x or step - stop_step >= 85
                    )
                    if settled_approach or at_limit:
                        gain = 0.0
                        zero_command_step = step
            if motion is Motion.UNAVAILABLE and zero_command_step is None:
                zero_command_step = step
            steady = (
                gain == 0
                and speed < 0.10
                and angular < 0.20
                and both
                and tilt < 0.20
            )
            quiet = quiet + 1 if steady else 0
            longest_quiet = max(longest_quiet, quiet)
            parked = quiet >= 100
            arrived = hypot(xy[0] - 3.0, xy[1]) < 0.1
            recovered |= (
                any(e["motion"] == Motion.SLOW.value for e in events)
                and motion is Motion.CONTINUE
            )
            stopped_recovered |= (
                any(
                    e["motion"]
                    in (Motion.STOP.value, Motion.UNAVAILABLE.value)
                    for e in events
                )
                and motion is Motion.CONTINUE
            )
            trace.append(
                dict(
                    step=step,
                    xy=xy,
                    speed=speed,
                    angular=angular,
                    gain=gain,
                    goal_id=goal_idx,
                    fixture_xyz=scenario.fixture_pose(step),
                    mode=motion.value,
                    quiet=quiet,
                )
            )
            if official:
                trace[-1].update(both_feet_supported=both, tilt=tilt)
            persistent_parked = (
                parked
                and motion in (Motion.STOP, Motion.UNAVAILABLE)
                and stop_step is not None
                and step - stop_step >= 200
            )
            if persistent_parked or arrived:
                break
            if official:
                actor.set_waypoint(xy, waypoints[goal_idx].tolist(), gain, step)
                trace[-1]["unitree_body_command"] = actor.commands[0].tolist()
            obs, _, done, extras = env.step(actor.predict(obs))
            flags = extras["field_outcomes"]
            collision |= bool(flags["physical_collision"][0])
            fall |= bool(flags["fall"][0])
            if done[0]:
                break
    finally:
        state.refresh = refresh
        state.traversal_safety.corridor = prev_corridor

    post_zero_metrics = None
    if zero_command_step is not None:
        post = [t for t in trace if t["step"] >= zero_command_step + 50]
        if post:
            angs = sorted(t["angular"] for t in post)
            p95_idx = int(0.95 * (len(angs) - 1))
            ds_vals = [
                t["both_feet_supported"]
                for t in post
                if "both_feet_supported" in t
            ]
            post_zero_metrics = dict(
                steps=len(post),
                median_speed_m_s=median(t["speed"] for t in post),
                p95_angular_rad_s=angs[p95_idx],
                max_angular_rad_s=angs[-1],
                max_tilt=max(t["tilt"] for t in post if "tilt" in t)
                if ds_vals
                else None,
                double_support_ratio=(sum(ds_vals) / len(ds_vals))
                if ds_vals
                else None,
                drift_m=hypot(
                    post[-1]["xy"][0] - post[0]["xy"][0],
                    post[-1]["xy"][1] - post[0]["xy"][1],
                ),
            )

    det_to_dec = (
        None
        if detection_step is None or first_decision_step is None
        else (first_decision_step - detection_step) * DT
    )
    return dict(
        expected=scenario.expected.value,
        occupancy_mode=occupancy_mode,
        stop_profile=stop_profile,
        initial_root_xy=initial_root_xy,
        initial_root_yaw=initial_root_yaw,
        first_detection_step=detection_step,
        first_decision_step=first_decision_step,
        detection_to_decision_s=det_to_dec,
        appearance_step=appearance,
        events=events,
        arrived=arrived,
        parked_2s=(
            longest_quiet >= 100
            and not arrived
            and motion in (Motion.STOP, Motion.UNAVAILABLE)
        ),
        longest_quiet_s=longest_quiet * DT,
        collision=collision,
        fall=fall,
        slow_then_resumed=recovered,
        stopped_then_resumed=stopped_recovered,
        stop_root_travel_m=None
        if start_pos is None
        else hypot(xy[0] - start_pos[0], xy[1] - start_pos[1]),
        final_step=step,
        zero_command_step=zero_command_step,
        post_zero_metrics=post_zero_metrics,
        sim_settings=dict(
            noise_level=0.0,
            kp_scale=1.0,
            kd_scale=1.0,
            rfi_scale=0.0,
            external_push=False,
        ),
        scans=scans,
        min_robot_fixture_envelope_clearance_m=min_clearance
        if min_clearance != float("inf")
        else None,
        trace=trace,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--scenario", choices=SCENARIOS, required=True)
    parser.add_argument("--appearance-step", type=int, default=APPEAR_STEP)
    parser.add_argument("--seed", type=int, default=20261125)
    parser.add_argument("--report-tag", default="closed-loop")
    parser.add_argument("--prepare-only", action="store_true")
    parser.add_argument("--unitree-policy-dir", type=Path)
    parser.add_argument(
        "--direct-baseline",
        action="store_true",
        help="Follow the final waypoint with Unitree and no avoidance.",
    )
    parser.add_argument(
        "--occupancy-mode",
        choices=("predicted", "instant"),
        default="predicted",
        help="Use velocity prediction or current occupancy only.",
    )
    parser.add_argument(
        "--stop-profile",
        choices=("step", "ramp"),
        default="step",
        help="Braking command schedule before zero-velocity standing.",
    )
    parser.add_argument(
        "--device",
        default="cpu",
        help="Simulation device (for example cpu or cuda:0).",
    )
    args = parser.parse_args()
    if args.direct_baseline and args.unitree_policy_dir is None:
        parser.error("--direct-baseline requires --unitree-policy-dir.")
    args.archive, args.output = args.archive.resolve(), args.output.resolve()
    if not 1 <= args.appearance_step < 1000:
        parser.error("--appearance-step must be between 1 and 999.")
    scenario = replace(
        SCENARIOS[args.scenario], appearance_step=args.appearance_step
    )
    root = args.output / f"corridor-{scenario.width:.2f}"
    if not args.report_tag.replace("-", "").isalnum():
        parser.error("Report tag must contain letters, digits, or hyphens.")
    report = args.output / f"{args.report_tag}-{args.scenario}-{args.seed}.json"
    if report.exists() and not args.prepare_only:
        parser.error("Report already exists.")
    torch.set_num_threads(2)
    prepare_fixture(args.archive, root, scenario.width)
    if args.prepare_only:
        return
    protocol = json.loads((root / "protocol.json").read_text())
    with patch.object(native_cat, "_box_spec", robot_fixture):
        env = make_env(
            root,
            9,
            num_envs=1,
            seed=args.seed,
            device=args.device,
            training_disturbance_profile=protocol["training_disturbance_profile"],
        )
    try:
        if args.unitree_policy_dir is None:
            checkpoint = args.archive / "inputs/latest.pt"
            saved = torch.load(checkpoint, map_location="cpu", weights_only=False)
            expected = contract(env, config(protocol, 1)).to_dict()
            expected["schema"]["scene_names"] = saved["field_contract"]["schema"][
                "scene_names"
            ]
            validate_transfer(
                saved["field_contract"],
                expected,
                saved["curriculum"],
                dict(
                    env.curriculum_metadata,
                    stage=20,
                    experiment=protocol["experiment"],
                ),
                evaluation=True,
            )
            actor = load_teacher(
                checkpoint,
                expected_contract=PolicyContract.from_dict(saved["field_contract"]),
                device=args.device,
            )
        else:
            checkpoint = args.unitree_policy_dir / "policy.onnx"
            actor = UnitreeCorridorActor(env, args.unitree_policy_dir, args.seed)
        if args.direct_baseline:
            result = run_episode(
                env,
                actor,
                scenario,
                planner_enabled=False,
                occupancy_mode=args.occupancy_mode,
                stop_profile=args.stop_profile,
            )
        else:
            result = run_episode(
                env,
                actor,
                scenario,
                occupancy_mode=args.occupancy_mode,
                stop_profile=args.stop_profile,
            )
        if args.unitree_policy_dir is not None:
            result.update(
                locomotion_policy="unitree_rl_lab_g1_29dof_velocity_v0",
                unitree_revision=UNITREE_REVISION,
                warmup_steps=25,
                planner_enabled=not args.direct_baseline,
            )
        result.update(
            scenario=args.scenario,
            seed=args.seed,
            checkpoint_sha256=sha256(checkpoint),
        )
        write_json(report, result)
        print(
            json.dumps(
                {k: v for k, v in result.items() if k not in ("trace", "scans")}
            ),
            flush=True,
        )
    finally:
        env.close()


if __name__ == "__main__":
    main()
