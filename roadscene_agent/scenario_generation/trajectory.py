"""Trajectory smoothing, timing, and export helpers."""

from __future__ import annotations

import json
import math
from functools import lru_cache
from pathlib import Path

import numpy as np
from scipy.interpolate import PchipInterpolator

from roadscene_agent.map_builder.sumo_net_parser import SumoConnection, SumoLane, SumoNetwork, parse_sumo_net
from roadscene_agent.road_rag.schemas import MapInfo
from roadscene_agent.scenario_generation.geometry import (
    cumulative_lengths,
    interpolate_points,
    offset_from_heading,
    point_distance,
    polyline_length,
    project_point_to_polyline,
    sample_polyline_by_s,
)
from roadscene_agent.scenario_generation.schemas import (
    ActorSketch,
    ActorTrajectory,
    ExecutableScenario,
    RiskMetrics,
    ScenarioSketch,
    TrajectoryPoint,
)

Point = tuple[float, float]
PROJECT_ROOT = Path(__file__).resolve().parents[2]


def smooth_control_points(control_points: list[Point], samples: int = 160) -> list[Point]:
    if len(control_points) < 3:
        return control_points

    distances = cumulative_lengths(control_points)
    unique_points: list[Point] = []
    unique_distances: list[float] = []
    for distance, point in zip(distances, control_points):
        if unique_distances and abs(distance - unique_distances[-1]) < 1e-6:
            continue
        unique_distances.append(distance)
        unique_points.append(point)

    if len(unique_points) < 3:
        return unique_points

    total = unique_distances[-1]
    xs = [point[0] for point in unique_points]
    ys = [point[1] for point in unique_points]
    spline_x = PchipInterpolator(unique_distances, xs)
    spline_y = PchipInterpolator(unique_distances, ys)
    sample_distances = np.linspace(0.0, total, max(samples, len(unique_points)))
    return [(round(float(spline_x(s)), 3), round(float(spline_y(s)), 3)) for s in sample_distances]


def build_lane_aware_path(
    actor: ActorSketch,
    map_info: MapInfo | None,
    samples: int = 160,
    anchor_tolerance_m: float = 0.35,
) -> list[Point]:
    """Build a dense path that follows route geometry when control points are lane-anchored.

    Plain cubic interpolation can overshoot on curves. This function keeps normal
    lane-following segments on the route centerline and only interpolates the
    intentionally off-center segments, such as an oncoming intrusion point.
    """

    if map_info is None or not actor.route_lanes:
        return smooth_control_points(actor.control_points, samples=samples)

    lanes = map_info.lane_by_id()
    if any(lane_id not in lanes for lane_id in actor.route_lanes):
        return smooth_control_points(actor.control_points, samples=samples)
    route_centerline = _route_centerline(map_info, actor.route_lanes)
    if len(route_centerline) < 2:
        return smooth_control_points(actor.control_points, samples=samples)

    projections = [
        project_point_to_polyline(point, route_centerline)
        for point in actor.control_points
    ]
    if all(distance <= anchor_tolerance_m for _s, _projection, distance in projections):
        start_s = projections[0][0]
        end_s = projections[-1][0]
        return _sample_lane_between(route_centerline, start_s, end_s, samples)

    dense: list[Point] = []
    for index, (start, end) in enumerate(zip(actor.control_points, actor.control_points[1:])):
        start_s, _start_projection, start_distance = projections[index]
        end_s, _end_projection, end_distance = projections[index + 1]
        segment_length = max(point_distance(start, end), 1.0)
        segment_samples = max(6, int(samples * segment_length / max(polyline_length(actor.control_points), 1.0)))
        if start_distance <= anchor_tolerance_m and end_distance <= anchor_tolerance_m:
            segment = _sample_lane_between(route_centerline, start_s, end_s, segment_samples)
        else:
            segment = _sample_lane_offset_between(route_centerline, start, end, start_s, end_s, segment_samples)
        if dense and segment:
            segment = segment[1:]
        dense.extend(segment)

    return dense or smooth_control_points(actor.control_points, samples=samples)


def _route_centerline(map_info: MapInfo, lane_sequence: list[str]) -> list[Point]:
    network = _load_sumo_network(map_info)
    if network is not None:
        route = _sumo_route_centerline(network, lane_sequence)
        if len(route) >= 2:
            return route

    lanes = map_info.lane_by_id()
    points: list[Point] = []
    for lane_id in lane_sequence:
        for point in lanes[lane_id].centerline:
            point_tuple = (float(point[0]), float(point[1]))
            if not points or point_tuple != points[-1]:
                points.append(point_tuple)
    return points


def _load_sumo_network(map_info: MapInfo) -> SumoNetwork | None:
    files = getattr(map_info, "files", None)
    sumo_net = getattr(files, "sumo_net", None)
    if not sumo_net:
        return None

    path = Path(sumo_net)
    candidates = [path] if path.is_absolute() else [PROJECT_ROOT / path, Path.cwd() / path, path]
    for candidate in candidates:
        if candidate.exists():
            return _parse_sumo_network_cached(str(candidate.resolve()))
    return None


@lru_cache(maxsize=32)
def _parse_sumo_network_cached(path: str) -> SumoNetwork:
    return parse_sumo_net(path)


def _sumo_route_centerline(network: SumoNetwork, lane_sequence: list[str]) -> list[Point]:
    points: list[Point] = []
    previous_lane: SumoLane | None = None

    for lane_id in lane_sequence:
        lane = network.lanes.get(lane_id)
        if lane is None or len(lane.shape) < 2:
            return []

        if previous_lane is not None:
            connection = _find_connection(network, previous_lane, lane)
            if connection and connection.via:
                via_lane = network.lanes.get(connection.via)
                if via_lane is not None and len(via_lane.shape) >= 2:
                    _extend_route_points(points, via_lane.shape)

        _extend_route_points(points, lane.shape)
        previous_lane = lane

    return points


def _find_connection(network: SumoNetwork, from_lane: SumoLane, to_lane: SumoLane) -> SumoConnection | None:
    for connection in network.connections:
        if connection.from_lane_id == from_lane.lane_id and connection.to_lane_id == to_lane.lane_id:
            return connection
    return None


def _extend_route_points(points: list[Point], segment: list[Point]) -> None:
    for point in segment:
        point_tuple = (float(point[0]), float(point[1]))
        if not points or point_distance(points[-1], point_tuple) > 1e-6:
            points.append(point_tuple)


def _sample_lane_between(centerline: list[Point], start_s: float, end_s: float, samples: int) -> list[Point]:
    count = max(2, samples)
    distances = np.linspace(start_s, end_s, count)
    return [sample_polyline_by_s(centerline, float(distance))[0] for distance in distances]


def _sample_linear_between(start: Point, end: Point, samples: int) -> list[Point]:
    count = max(2, samples)
    return [interpolate_points(start, end, index / (count - 1)) for index in range(count)]


def _sample_lane_offset_between(
    centerline: list[Point],
    start: Point,
    end: Point,
    start_s: float,
    end_s: float,
    samples: int,
) -> list[Point]:
    """Sample along lane arc length while interpolating lateral offset.

    This prevents curve segments from becoming straight chords that cut through
    the road boundary. It is especially important for intrusion and lane-change
    phases: the vehicle should advance along the road, then gradually move
    laterally, not jump through Euclidean space.
    """

    count = max(2, samples)
    start_offset = _signed_lateral_offset(centerline, start, start_s)
    end_offset = _signed_lateral_offset(centerline, end, end_s)
    distances = np.linspace(start_s, end_s, count)
    points: list[Point] = []
    for index, distance in enumerate(distances):
        ratio = index / (count - 1)
        eased = _smoothstep(ratio)
        lateral_offset = start_offset + (end_offset - start_offset) * eased
        lane_point, yaw = sample_polyline_by_s(centerline, float(distance))
        points.append(offset_from_heading(lane_point, yaw, lateral_offset))
    return points


def _signed_lateral_offset(centerline: list[Point], point: Point, s: float) -> float:
    lane_point, yaw = sample_polyline_by_s(centerline, s)
    dx = point[0] - lane_point[0]
    dy = point[1] - lane_point[1]
    left_normal = (-math.sin(yaw), math.cos(yaw))
    return dx * left_normal[0] + dy * left_normal[1]


def _smoothstep(ratio: float) -> float:
    clamped = max(0.0, min(1.0, ratio))
    return clamped * clamped * (3.0 - 2.0 * clamped)


def trajectory_from_path(
    actor: ActorSketch,
    path: list[Point],
    start_time: float,
    dt: float,
) -> ActorTrajectory:
    speed = max(actor.target_speed, 0.1)
    total = polyline_length(path)
    if total == 0:
        raise ValueError(f"Actor {actor.id} has a zero-length path.")
    step_distance = speed * dt
    count = max(2, int(math.ceil(total / step_distance)) + 1)
    trajectory: list[TrajectoryPoint] = []
    sampled: list[Point] = []
    for index in range(count):
        s = min(total, index * step_distance)
        sampled.append(sample_polyline_by_s(path, s)[0])

    curvatures = estimate_curvatures(sampled)
    for index, point in enumerate(sampled):
        if index < len(sampled) - 1:
            next_point = sampled[index + 1]
            yaw = math.atan2(next_point[1] - point[1], next_point[0] - point[0])
        else:
            prev_point = sampled[index - 1]
            yaw = math.atan2(point[1] - prev_point[1], point[0] - prev_point[0])
        trajectory.append(
            TrajectoryPoint(
                t=round(start_time + index * dt, 3),
                x=round(point[0], 3),
                y=round(point[1], 3),
                yaw=round(yaw, 6),
                v=round(speed, 3),
                curvature=round(curvatures[index], 6),
            )
        )

    return ActorTrajectory(
        id=actor.id,
        type=actor.type,
        role=actor.role,
        start_time=round(start_time, 3),
        route_lanes=actor.route_lanes,
        trajectory=trajectory,
    )


def estimate_curvatures(points: list[Point]) -> list[float]:
    if len(points) < 3:
        return [0.0 for _ in points]
    curvatures = [0.0]
    for prev_point, point, next_point in zip(points, points[1:], points[2:]):
        a = point_distance(prev_point, point)
        b = point_distance(point, next_point)
        c = point_distance(prev_point, next_point)
        if a == 0 or b == 0 or c == 0:
            curvatures.append(0.0)
            continue
        area = abs(
            (point[0] - prev_point[0]) * (next_point[1] - prev_point[1])
            - (point[1] - prev_point[1]) * (next_point[0] - prev_point[0])
        ) / 2.0
        curvatures.append(4.0 * area / (a * b * c))
    curvatures.append(0.0)
    return curvatures


def optimize_start_times(sketch: ScenarioSketch, smoothed_paths: dict[str, list[Point]]) -> dict[str, float]:
    start_times = {actor.id: (actor.start_time if actor.start_time is not None else 0.0) for actor in sketch.actors}
    if len(sketch.actors) < 2 or not sketch.interaction_points:
        return start_times

    ego = sketch.actors[0]
    npc = sketch.actors[1]
    interaction = sketch.interaction_points[0].location
    ego_distance = distance_to_point(smoothed_paths[ego.id], interaction)
    npc_distance = distance_to_point(smoothed_paths[npc.id], interaction)
    target_delta = float(sketch.constraints.get("arrival_delta", 0.15))
    ego_arrival = start_times[ego.id] + ego_distance / max(ego.target_speed, 0.1)
    npc_travel_time = npc_distance / max(npc.target_speed, 0.1)
    npc_start = ego_arrival - npc_travel_time + target_delta
    if npc_start < 0:
        start_times[ego.id] = round(-npc_start, 3)
        start_times[npc.id] = 0.0
    else:
        start_times[npc.id] = round(npc_start, 3)
    return start_times


def distance_to_point(path: list[Point], target: Point) -> float:
    distances = cumulative_lengths(path)
    best_index = min(range(len(path)), key=lambda index: point_distance(path[index], target))
    return distances[best_index]


def build_executable_scenario(
    sketch: ScenarioSketch,
    dt: float = 0.1,
    map_info: MapInfo | None = None,
) -> tuple[ExecutableScenario, dict[str, list[Point]]]:
    smoothed_paths = {
        actor.id: build_lane_aware_path(actor, map_info)
        for actor in sketch.actors
    }
    start_times = optimize_start_times(sketch, smoothed_paths)
    actor_trajectories = [
        trajectory_from_path(actor, smoothed_paths[actor.id], start_times[actor.id], dt)
        for actor in sketch.actors
    ]
    return (
        ExecutableScenario(
            scenario_id=sketch.scenario_id,
            scenario_type=sketch.scenario_type,
            map_id=sketch.map_id,
            dt=dt,
            actors=actor_trajectories,
            risk_metrics=RiskMetrics(
                target_ttc=sketch.constraints.get("target_ttc"),
                target_min_distance=sketch.constraints.get("target_min_distance"),
            ),
        ),
        smoothed_paths,
    )


def write_json_model(model, path: str | Path) -> Path:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("w", encoding="utf-8") as fh:
        json.dump(model.model_dump(mode="json"), fh, ensure_ascii=False, indent=2)
    return target
