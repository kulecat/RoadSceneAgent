"""Geometry helpers for movement-level signal control."""

from __future__ import annotations

import math

from roadscene_agent.road_rag.schemas import Lane, MapInfo, RouteTemplate
from roadscene_agent.semantic_trajectory_generation.geometry.polyline import (
    compute_polyline_length,
    point_distance,
    resample_polyline_by_spacing,
    sample_polyline_by_s,
)
from roadscene_agent.semantic_trajectory_generation.schemas import TimedActorTrajectory
from roadscene_agent.semantic_trajectory_generation.traffic_control.schemas import ConflictZone, StopLine


def build_stop_line(lane: Lane, distance_before_junction_m: float = 2.0) -> StopLine:
    if len(lane.centerline) < 2:
        raise ValueError(f"Lane {lane.lane_id!r} has no usable centerline.")
    total = compute_polyline_length(lane.centerline)
    center, yaw = sample_polyline_by_s(lane.centerline, max(0.0, total - distance_before_junction_m))
    width = _lane_width(lane)
    normal = (-math.sin(yaw), math.cos(yaw))
    half = width / 2.0
    endpoints = (
        (center[0] - normal[0] * half, center[1] - normal[1] * half),
        (center[0] + normal[0] * half, center[1] + normal[1] * half),
    )
    return StopLine(
        lane_id=lane.lane_id,
        endpoints=endpoints,
        center=center,
        forward_direction=(math.cos(yaw), math.sin(yaw)),
        distance_before_junction_m=distance_before_junction_m,
    )


def movement_id(route: RouteTemplate) -> str:
    if not route.lane_sequence:
        raise ValueError(f"Route {route.name!r} has no lanes.")
    return f"{route.lane_sequence[0]}->{route.lane_sequence[-1]}"


def first_forward_stop_line_crossing(
    actor: TimedActorTrajectory,
    stop_line: StopLine,
) -> tuple[int, float] | None:
    if len(actor.trajectory) < 2:
        return None
    fx, fy = stop_line.forward_direction
    ex = stop_line.endpoints[1][0] - stop_line.endpoints[0][0]
    ey = stop_line.endpoints[1][1] - stop_line.endpoints[0][1]
    line_length = math.hypot(ex, ey)
    if line_length <= 1e-9:
        return None
    lx, ly = ex / line_length, ey / line_length
    for index, (first, second) in enumerate(zip(actor.trajectory, actor.trajectory[1:])):
        first_side = (first.x - stop_line.center[0]) * fx + (first.y - stop_line.center[1]) * fy
        second_side = (second.x - stop_line.center[0]) * fx + (second.y - stop_line.center[1]) * fy
        if not (first_side <= 0.0 < second_side):
            continue
        ratio = -first_side / max(second_side - first_side, 1e-9)
        x = first.x + ratio * (second.x - first.x)
        y = first.y + ratio * (second.y - first.y)
        lateral = abs((x - stop_line.center[0]) * lx + (y - stop_line.center[1]) * ly)
        if lateral <= line_length / 2.0 + 1e-6:
            return index, first.t + ratio * (second.t - first.t)
    return None


def derive_conflict_zone(
    map_info: MapInfo,
    reference_route: RouteTemplate,
    risk_route: RouteTemplate,
    radius_m: float = 3.0,
) -> ConflictZone:
    reference = resample_polyline_by_spacing(_route_polyline(map_info, reference_route), 0.5)
    risk = resample_polyline_by_spacing(_route_polyline(map_info, risk_route), 0.5)
    if not reference or not risk:
        raise ValueError("Core routes do not contain usable geometry.")
    distance, first, second = min(
        (point_distance(a, b), a, b)
        for a in reference
        for b in risk
    )
    if not math.isfinite(distance):
        raise ValueError("Could not derive a finite route conflict point.")
    return ConflictZone(
        center=((first[0] + second[0]) / 2.0, (first[1] + second[1]) / 2.0),
        radius_m=radius_m,
    )


def occupancy_interval(actor: TimedActorTrajectory, zone: ConflictZone) -> tuple[float, float] | None:
    inside = [
        point.t
        for point in actor.trajectory
        if math.hypot(point.x - zone.center[0], point.y - zone.center[1]) <= zone.radius_m
    ]
    return (min(inside), max(inside)) if inside else None


def _route_polyline(map_info: MapInfo, route: RouteTemplate) -> list[tuple[float, float]]:
    lanes = map_info.lane_by_id()
    points: list[tuple[float, float]] = []
    for lane_id in route.lane_sequence:
        lane = lanes.get(lane_id)
        if lane is None:
            continue
        segment = lane.centerline
        if points and segment and point_distance(points[-1], segment[0]) <= 1e-6:
            segment = segment[1:]
        points.extend(segment)
    return points


def _lane_width(lane: Lane) -> float:
    if lane.boundary_left and lane.boundary_right:
        return point_distance(lane.boundary_left[-1], lane.boundary_right[-1])
    return 3.5
