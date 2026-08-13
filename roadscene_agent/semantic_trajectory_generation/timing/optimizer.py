"""Timing optimizer for interaction-anchor alignment."""

from __future__ import annotations

import hashlib

from roadscene_agent.semantic_trajectory_generation.geometry.polyline import compute_polyline_length, point_distance, project_point_to_polyline
from roadscene_agent.semantic_trajectory_generation.schemas import (
    AnchorPlan,
    InteractionTimingPolicy,
    TimedActorTrajectory,
    TimedTrajectory,
    TrajectoryPoint,
    XYActorPath,
    XYPoint,
    XYPath,
)


def build_timed_trajectory(
    scenario_type: str,
    xy_path: XYPath,
    anchor_plan: AnchorPlan,
    dt: float = 0.1,
    arrival_delta: float = 0.2,
    timing_policy: InteractionTimingPolicy | None = None,
) -> TimedTrajectory:
    start_times = optimize_start_times(xy_path, anchor_plan, arrival_delta, timing_policy)
    actors = [
        actor_path_to_timed(actor, start_times.get(actor.actor_id, 0.0), dt)
        for actor in xy_path.actors
    ]
    result = TimedTrajectory(
        scenario_id=xy_path.scenario_id,
        scenario_type=scenario_type,
        map_id=xy_path.map_id,
        dt=dt,
        actors=actors,
    )
    result.risk_metrics["timing_policy"] = timing_policy.model_dump(mode="json") if timing_policy else {}
    return result


def optimize_start_times(
    xy_path: XYPath,
    anchor_plan: AnchorPlan,
    arrival_delta: float,
    timing_policy: InteractionTimingPolicy | None = None,
) -> dict[str, float]:
    reference_actor_id = timing_policy.reference_actor_id if timing_policy else anchor_plan.interaction.ego_actor_id
    risk_actor_id = timing_policy.risk_actor_id if timing_policy else anchor_plan.interaction.target_actor_id
    delta_t = timing_policy.delta_t if timing_policy else arrival_delta
    reference = get_actor_path(xy_path, reference_actor_id)
    risk_actor = get_actor_path(xy_path, risk_actor_id)
    reference_distance = distance_to_xy_point(reference, xy_path.interaction_point)
    risk_distance = distance_to_xy_point(risk_actor, xy_path.interaction_point)
    reference_arrival = reference_distance / max(reference.target_speed, 0.1)
    risk_travel = risk_distance / max(risk_actor.target_speed, 0.1)
    risk_start = reference_arrival - risk_travel + delta_t
    start_times = {actor.actor_id: 0.0 for actor in xy_path.actors}
    start_times[reference_actor_id] = 0.0
    start_times[risk_actor_id] = round(risk_start, 3)
    support_actors = sorted(
        (actor for actor in xy_path.actors if _is_support_actor(actor)),
        key=lambda actor: actor.actor_id,
    )
    for index, actor in enumerate(support_actors):
        jitter = _stable_fraction(f"support:{xy_path.scenario_id}:{actor.actor_id}") * 0.2
        start_times[actor.actor_id] = round(0.55 + index * 0.35 + jitter, 3)
    background_actors = sorted(
        (actor for actor in xy_path.actors if _is_background_actor(actor)),
        key=lambda actor: actor.actor_id,
    )
    for index, actor in enumerate(background_actors):
        jitter = _stable_fraction(f"{xy_path.scenario_id}:{actor.actor_id}") * 0.35
        start_times[actor.actor_id] = round(0.75 + index * 0.85 + jitter, 3)
    min_start = min(start_times.values(), default=0.0)
    if min_start < 0.0:
        shift = -min_start
        start_times = {actor_id: round(start_time + shift, 3) for actor_id, start_time in start_times.items()}
    return start_times


def _is_background_actor(actor: XYActorPath) -> bool:
    return "background" in actor.role.lower()


def _is_support_actor(actor: XYActorPath) -> bool:
    role = actor.role.lower()
    return "support" in role or "follow_vehicle" in role


def _stable_fraction(value: str) -> float:
    digest = hashlib.sha256(value.encode("utf-8")).digest()
    return int.from_bytes(digest[:4], "big") / float(2**32 - 1)


def get_actor_path(xy_path: XYPath, actor_id: str) -> XYActorPath:
    for actor in xy_path.actors:
        if actor.actor_id == actor_id:
            return actor
    raise ValueError(f"Actor {actor_id!r} not found in XYPath.")


def distance_to_xy_point(actor: XYActorPath, target: tuple[float, float]) -> float:
    points = [(point.x, point.y) for point in actor.points]
    distance, _projection, _offset = project_point_to_polyline(target, points)
    return distance


def actor_path_to_timed(actor: XYActorPath, start_time: float, dt: float) -> TimedActorTrajectory:
    points = [(point.x, point.y) for point in actor.points]
    total = compute_polyline_length(points)
    step_distance = max(actor.target_speed * dt, 0.05)
    count = max(2, int(total / step_distance) + 2)
    trajectory: list[TrajectoryPoint] = []
    for index in range(count):
        distance = min(total, index * step_distance)
        point = sample_actor_xy_by_distance(actor, distance)
        trajectory.append(
            TrajectoryPoint(
                t=round(start_time + index * dt, 3),
                x=round(point.x, 3),
                y=round(point.y, 3),
                yaw=round(point.yaw, 6),
                v=round(actor.target_speed, 3),
                curvature=round(point.curvature, 6),
            )
        )
    return TimedActorTrajectory(
        actor_id=actor.actor_id,
        role=actor.role,
        route_lanes=actor.route_lanes,
        start_time=round(start_time, 3),
        trajectory=trajectory,
    )


def sample_actor_xy_by_distance(actor: XYActorPath, distance: float):
    if distance <= 0.0:
        return actor.points[0]
    traversed = 0.0
    for first, second in zip(actor.points, actor.points[1:]):
        segment = point_distance((first.x, first.y), (second.x, second.y))
        if traversed + segment >= distance:
            ratio = 0.0 if segment == 0.0 else (distance - traversed) / segment
            return XYPoint(
                x=round(first.x + (second.x - first.x) * ratio, 6),
                y=round(first.y + (second.y - first.y) * ratio, 6),
                yaw=second.yaw,
                curvature=first.curvature + (second.curvature - first.curvature) * ratio,
                s=first.s + (second.s - first.s) * ratio,
                l=first.l + (second.l - first.l) * ratio,
                lane_id=second.lane_id,
                phase=second.phase,
            )
        traversed += segment
    return actor.points[-1]
