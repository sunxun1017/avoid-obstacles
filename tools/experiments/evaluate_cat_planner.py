"""Select and evaluate an upper-level route in the archived G1 mixed scene."""

import argparse
import json
from pathlib import Path
from statistics import mean

from embodied_learning.tasks.cat_high_level_planner import (
    Passage,
    PassageCalibration,
    StaticRoute,
    plan_static_route,
)


def read_calibration(artifact):
    """Read the paired geometry benchmark this evaluator is defined for."""
    path = artifact / "seed-20261120-n32" / "summary.json"
    report = json.loads(path.read_text())
    if (
        report["width_m"] != 1.50
        or report["bar_height_m"] != 0.12
        or not report["initial_state_matched"]
        or not report["use_full_geometry"]
        or report["external_push"]
    ):
        raise ValueError("Expected the paired complete-geometry 1.50 m mixed scene.")
    graph = []
    for name, mode, goal_ids in (
        ("cross", "cross", (0,)),
        ("left", "duck", (1, 2, 0)),
        ("right", "right", (3, 4, 0)),
    ):
        arm = report["results"][name]
        times = [row["route_time_s"] for row in arm["records"] if row["success"]]
        if len(times) != arm["success"] or len(arm["records"]) != arm["episodes"]:
            raise ValueError(f"Mismatched reported outcomes for {name}.")
        fit = PassageCalibration(
            arm["episodes"], len(times), mean(times) if times else None
        )
        graph.append(Passage(name, "start", "goal", mode, goal_ids, True, fit))
    return path, report, tuple(graph)


def install_route(env, route, active):
    """Use normal cached CAT fields and keep the final-goal metric independent."""
    import torch

    state = env.cat_state
    (scene,) = state.manifest.scenes
    if route.goal_ids[-1] != 0:
        raise ValueError(
            "The archived scene reserves goal 0 for the task destination."
        )
    points = tuple(goal[:2] for goal in scene.goals)
    waypoints = torch.tensor(scene.goals, dtype=state.goals.dtype, device=env.device)
    followers = [StaticRoute(route.goal_ids, points) for _ in range(env.num_envs)]
    refresh, record_goal = state.refresh, state.record_goal
    lane_sign = 1 if points[route.goal_ids[0]][1] > 0 else -1
    events = []
    trajectories = [[] for _ in followers]
    final_distance = waypoints[0, :2].new_full((env.num_envs,), float("inf"))

    def track_final_goal(_distance, safe):
        record_goal(final_distance, safe)

    def follow(payload, controller, steps, common):
        root = payload["root_position"]
        if state._key != (common, state.generation):
            ids = []
            fresh = state._last_common != common
            for slot, (follower, initial, xy, running) in enumerate(
                zip(
                    followers,
                    state.initial.tolist(),
                    root[:, :2].tolist(),
                    active.tolist(),
                    strict=True,
                )
            ):
                old = follower.goal
                if initial:
                    follower.reset()
                else:
                    follower.advance(
                        tuple(xy),
                        is_fresh=fresh,
                        in_corridor=lane_sign * xy[1] > 0.95,
                    )
                    if running and fresh:
                        trajectories[slot].append(xy)
                    if running and follower.goal != old:
                        events.append(
                            dict(slot=slot, step=common, old=old, new=follower.goal)
                        )
                ids.append(follower.goal)
            state.goal_ids.copy_(torch.as_tensor(ids, device=env.device))
            state.goals.copy_(waypoints[state.goal_ids])
            final_distance.copy_((root[:, :2] - waypoints[0, :2]).norm(dim=-1))
        refresh(payload, controller, steps, common)

    state.refresh = follow
    state.record_goal = track_final_goal
    if len(route.goal_ids) > 1:
        center_bias = state.traversal_safety.corridor

        def follow_side(command, root, scene_ids):
            adjusted, cost = center_bias(command, root, scene_ids)
            side = (state.goal_ids != 0) | (lane_sign * root[:, 1] > 0.87)
            return torch.where(side[:, None], command, adjusted), cost

        state.traversal_safety.corridor = follow_side
    return events, trajectories


def cross_section_positions(trajectory):
    """Interpolate first forward crossings of the archived route's three gates."""
    cursor = 0
    positions = []
    for gate in (-1.25, 0.0, 1.25):
        lateral = None
        for idx in range(cursor, len(trajectory) - 1):
            (x0, y0), (x1, y1) = trajectory[idx : idx + 2]
            if x0 < gate <= x1:
                lateral = y0 + (y1 - y0) * (gate - x0) / (x1 - x0)
                cursor = idx
                break
        positions.append(lateral)
        if lateral is None:
            return positions + [None] * (3 - len(positions))
    return positions


def run_closed_loop(args, route, checkpoint_hash):
    """Roll out the unchanged teacher in MJLab and report actual route outcomes."""
    import torch
    from train_cat_curriculum import config, contract, make_env, sha256

    from embodied_learning.policies.field_policy import load_teacher
    from embodied_learning.protocols.imitation import PolicyContract
    from embodied_learning.tasks.cat_curriculum import validate_transfer

    torch.set_num_threads(2)
    root = args.artifact / "experiment"
    checkpoint = args.artifact / "inputs" / "latest.pt"
    if sha256(checkpoint) != checkpoint_hash:
        raise ValueError(
            "Calibration checkpoint hash does not match the frozen CAT."
        )
    protocol = json.loads((root / "protocol.json").read_text())
    saved = torch.load(checkpoint, map_location="cpu", weights_only=False)
    model_contract = PolicyContract.from_dict(saved["field_contract"])
    env = make_env(
        root,
        9,
        num_envs=args.episodes,
        seed=args.seed,
        device=args.device,
        training_disturbance_profile=protocol["training_disturbance_profile"],
    )
    try:
        expected = contract(env, config(protocol, 1)).to_dict()
        if expected["schema"]["scene_names"] != ["hurdle_crouch"]:
            raise ValueError("Unexpected scenes in the paired evaluation.")
        expected["schema"]["scene_names"] = model_contract.schema["scene_names"]
        source = saved["curriculum"]
        evaluation = dict(env.curriculum_metadata, stage=20)
        changes = validate_transfer(
            saved["field_contract"], expected, source, evaluation, evaluation=True
        )
        actor = load_teacher(
            checkpoint, expected_contract=model_contract, device=args.device
        )
        active = torch.ones(args.episodes, dtype=torch.bool, device=env.device)
        events, trajectories = install_route(env, route, active)
        torch.manual_seed(args.seed)
        env.reset_slots(torch.arange(args.episodes, device=env.device))
        env.cat_state.push_interval.fill_(100000)
        outcomes = {
            name: torch.zeros_like(active)
            for name in (
                "success",
                "collision",
                "physical_collision",
                "fall",
                "timeout",
                "invalid",
            )
        }
        obs = env.get_observations()
        for _tick in range(1, args.steps + 1):
            obs, _, done, info = env.step(actor.predict(obs))
            flags = info["field_outcomes"]
            for name, seen in outcomes.items():
                seen.logical_or_(flags[name] & active)
            active &= ~done.bool() & ~flags["success"]
            if not active.any():
                break
        return dict(
            device=args.device,
            seed=args.seed,
            episodes=args.episodes,
            steps=_tick,
            contract_changes=changes,
            **{name: int(flags.sum()) for name, flags in outcomes.items()},
            unfinished=int(active.sum()),
            goal_switches=events,
            lateral_at_gates_m=[
                cross_section_positions(trace) for trace in trajectories
            ],
        )
    finally:
        env.close()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--artifact", required=True, type=Path)
    parser.add_argument("--replay-only", action="store_true")
    parser.add_argument(
        "--baseline-direct",
        action="store_true",
        help="Run CAT toward the final goal.",
    )
    parser.add_argument("--min-success-rate", default=0.75, type=float)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--seed", default=20261125, type=int)
    parser.add_argument("--episodes", default=1, type=int)
    parser.add_argument("--steps", default=1000, type=int)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.episodes < 1 or args.steps < 1:
        parser.error("--episodes and --steps must be positive")
    if args.baseline_direct and args.replay_only:
        parser.error("--baseline-direct requires a closed-loop run")
    if args.output is not None and args.output.exists():
        parser.error("--output already exists")
    path, report, graph = read_calibration(args.artifact)
    plan = plan_static_route(
        graph, "start", "goal", min_success_rate=args.min_success_rate
    )
    result = dict(
        calibration=str(path),
        checkpoint_sha256=report["checkpoint_sha256"],
        min_success_rate=args.min_success_rate,
        selected=None if plan.route is None else [edge.name for edge in plan.route],
        cost_s=plan.total_cost_s,
        rejected=plan.rejected,
    )
    if args.baseline_direct:
        (edge,) = (edge for edge in graph if edge.goal_ids == (0,))
        result["execution"] = "direct_goal_baseline"
        result["closed_loop"] = run_closed_loop(
            args, edge, report["checkpoint_sha256"]
        )
    elif not args.replay_only and plan.route:
        (edge,) = plan.route  # This benchmark has one edge per complete route.
        result["execution"] = "planned_route"
        result["closed_loop"] = run_closed_loop(
            args, edge, report["checkpoint_sha256"]
        )
    output = json.dumps(result, indent=2)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open("x") as file:
            file.write(output + "\n")
    print(output)
    return 0 if plan.route is not None or args.baseline_direct else 2


if __name__ == "__main__":
    raise SystemExit(main())
