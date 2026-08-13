"""Validation and risk metrics for generated trajectories."""

from __future__ import annotations

import math

from shapely.geometry import Point as ShapelyPoint

from roadscene_agent.map_builder.bev_renderer import road_surface_geometry
from roadscene_agent.road_rag.schemas import MapInfo
from roadscene_agent.scenario_generation.geometry import point_to_polyline_distance
from roadscene_agent.scenario_generation.schemas import ActorTrajectory, ExecutableScenario, RiskMetrics


def validate_executable_scenario(
    executable: ExecutableScenario,
    map_info: MapInfo,
    lane_tolerance_m: float = 1.2,
    collision_distance_m: float = 1.0,
) -> ExecutableScenario:
    drivable_surface = _buffered_road_surface(map_info, lane_tolerance_m)
    min_distance = compute_min_distance(executable.actors, executable.dt)
    max_curvature = max(
        (abs(point.curvature) for actor in executable.actors for point in actor.trajectory),
        default=0.0,
    )
    lane_departure = any(
        not point_is_on_drivable_lane((point.x, point.y), map_info, lane_tolerance_m, drivable_surface)
        for actor in executable.actors
        for point in actor.trajectory
    )
    target_min_distance = executable.risk_metrics.target_min_distance
    actual_min_ttc = None
    if min_distance is not None:
        actual_min_ttc = estimate_interaction_ttc(executable.actors, executable.dt, target_min_distance or 1.5)

    executable.risk_metrics = RiskMetrics(
        target_ttc=executable.risk_metrics.target_ttc,
        actual_min_ttc=actual_min_ttc,
        target_min_distance=target_min_distance,
        min_distance=round(min_distance, 3) if min_distance is not None else None,
        collision=bool(min_distance is not None and min_distance < collision_distance_m),
        lane_departure=lane_departure,
        max_curvature=round(max_curvature, 6),
    )
    return executable


def point_is_on_drivable_lane(
    point: tuple[float, float],
    map_info: MapInfo,
    tolerance_m: float,
    drivable_surface=None,
) -> bool:
    if drivable_surface is not None and not drivable_surface.is_empty:
        if drivable_surface.covers(ShapelyPoint(point)):
            return True

    for lane in map_info.lanes:
        distance = point_to_polyline_distance(point, lane.centerline)
        if distance <= 1.6 + tolerance_m:
            return True
    if _point_is_in_intersection_core(point, map_info):
        return True
    return False


def _buffered_road_surface(map_info: MapInfo, tolerance_m: float):
    try:
        surface = road_surface_geometry(map_info)
    except Exception:
        return None
    if surface.is_empty:
        return None
    return surface.buffer(max(0.0, tolerance_m))


def _point_is_in_intersection_core(point: tuple[float, float], map_info: MapInfo) -> bool:
    if "intersection" not in set(map_info.tags):
        return False
    all_points = [point for lane in map_info.lanes for point in lane.centerline]
    if not all_points:
        return False
    xs = [point[0] for point in all_points]
    ys = [point[1] for point in all_points]
    center = ((min(xs) + max(xs)) / 2.0, (min(ys) + max(ys)) / 2.0)
    span = max(max(xs) - min(xs), max(ys) - min(ys))
    radius = max(12.0, span * 0.16)
    return math.hypot(point[0] - center[0], point[1] - center[1]) <= radius


def compute_min_distance(actors: list[ActorTrajectory], dt: float) -> float | None:
    if len(actors) < 2:
        return None
    start = min(actor.trajectory[0].t for actor in actors if actor.trajectory)
    end = max(actor.trajectory[-1].t for actor in actors if actor.trajectory)
    if end <= start:
        return None
    min_distance = float("inf")
    steps = int(math.ceil((end - start) / dt)) + 1
    for step in range(steps):
        t = start + step * dt
        positions = [interpolate_actor_position(actor, t) for actor in actors]
        valid_positions = [position for position in positions if position is not None]
        for first_index, first in enumerate(valid_positions):
            for second in valid_positions[first_index + 1 :]:
                min_distance = min(min_distance, math.hypot(second[0] - first[0], second[1] - first[1]))
    return min_distance if min_distance != float("inf") else None


def estimate_interaction_ttc(
    actors: list[ActorTrajectory],
    dt: float,
    distance_threshold: float,
) -> float | None:
    if len(actors) < 2:
        return None
    start = min(actor.trajectory[0].t for actor in actors if actor.trajectory)
    end = max(actor.trajectory[-1].t for actor in actors if actor.trajectory)
    steps = int(math.ceil((end - start) / dt)) + 1
    min_ttc = float("inf")
    for step in range(steps):
        t = start + step * dt
        p0 = interpolate_actor_position(actors[0], t)
        p1 = interpolate_actor_position(actors[1], t)
        n0 = interpolate_actor_position(actors[0], t + dt)
        n1 = interpolate_actor_position(actors[1], t + dt)
        if p0 is None or p1 is None or n0 is None or n1 is None:
            continue
        rel_x = p1[0] - p0[0]
        rel_y = p1[1] - p0[1]
        distance = math.hypot(rel_x, rel_y)
        if distance <= 1e-6:
            return 0.0
        v0 = ((n0[0] - p0[0]) / dt, (n0[1] - p0[1]) / dt)
        v1 = ((n1[0] - p1[0]) / dt, (n1[1] - p1[1]) / dt)
        rel_v = (v1[0] - v0[0], v1[1] - v0[1])
        closing_rate = -((rel_x * rel_v[0] + rel_y * rel_v[1]) / distance)
        if closing_rate <= 1e-6:
            continue
        if distance_threshold and distance > max(distance_threshold * 12.0, 20.0):
            continue
        min_ttc = min(min_ttc, distance / closing_rate)
    if min_ttc == float("inf"):
        return None
    return round(min_ttc, 3)


def interpolate_actor_position(actor: ActorTrajectory, t: float) -> tuple[float, float] | None:
    points = actor.trajectory
    if not points or t < points[0].t or t > points[-1].t:
        return None
    for first, second in zip(points, points[1:]):
        if first.t <= t <= second.t:
            span = second.t - first.t
            ratio = 0.0 if span == 0 else (t - first.t) / span
            return (
                first.x + (second.x - first.x) * ratio,
                first.y + (second.y - first.y) * ratio,
            )
    last = points[-1]
    return (last.x, last.y)
