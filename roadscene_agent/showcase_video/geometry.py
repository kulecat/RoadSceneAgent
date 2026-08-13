"""Oriented-box event geometry for showcase trajectories."""

from __future__ import annotations

import bisect
import math
from dataclasses import dataclass

from roadscene_agent.semantic_trajectory_generation.schemas import (
    TimedActorTrajectory,
    TimedTrajectory,
    TrajectoryPoint,
)


Point = tuple[float, float]


@dataclass(frozen=True)
class Pose2D:
    x: float
    y: float
    yaw: float


@dataclass(frozen=True)
class ContactSample:
    t: float
    first_point: Point
    second_point: Point
    center_distance_m: float
    clearance_m: float
    intersects: bool


def vehicle_corners(pose: Pose2D, length: float = 4.6, width: float = 2.0) -> list[Point]:
    half_length = length / 2.0
    half_width = width / 2.0
    cos_yaw = math.cos(pose.yaw)
    sin_yaw = math.sin(pose.yaw)
    return [
        (
            pose.x + local_x * cos_yaw - local_y * sin_yaw,
            pose.y + local_x * sin_yaw + local_y * cos_yaw,
        )
        for local_x, local_y in (
            (half_length, half_width),
            (half_length, -half_width),
            (-half_length, -half_width),
            (-half_length, half_width),
        )
    ]


def _axes(polygon: list[Point]) -> list[Point]:
    axes: list[Point] = []
    for first, second in zip(polygon, polygon[1:] + polygon[:1]):
        edge_x = second[0] - first[0]
        edge_y = second[1] - first[1]
        length = math.hypot(edge_x, edge_y)
        if length > 1e-12:
            axes.append((-edge_y / length, edge_x / length))
    return axes


def _projection(polygon: list[Point], axis: Point) -> tuple[float, float]:
    values = [point[0] * axis[0] + point[1] * axis[1] for point in polygon]
    return min(values), max(values)


def polygons_intersect(first: list[Point], second: list[Point], eps: float = 1e-9) -> bool:
    for axis in [*_axes(first), *_axes(second)]:
        first_min, first_max = _projection(first, axis)
        second_min, second_max = _projection(second, axis)
        if first_max < second_min - eps or second_max < first_min - eps:
            return False
    return True


def _point_segment_distance(point: Point, start: Point, end: Point) -> float:
    delta_x = end[0] - start[0]
    delta_y = end[1] - start[1]
    denominator = delta_x * delta_x + delta_y * delta_y
    if denominator <= 1e-18:
        return math.hypot(point[0] - start[0], point[1] - start[1])
    ratio = ((point[0] - start[0]) * delta_x + (point[1] - start[1]) * delta_y) / denominator
    ratio = max(0.0, min(1.0, ratio))
    projected = (start[0] + ratio * delta_x, start[1] + ratio * delta_y)
    return math.hypot(point[0] - projected[0], point[1] - projected[1])


def polygon_clearance(first: list[Point], second: list[Point]) -> float:
    if polygons_intersect(first, second):
        return 0.0
    distances: list[float] = []
    for point in first:
        distances.extend(
            _point_segment_distance(point, start, end)
            for start, end in zip(second, second[1:] + second[:1])
        )
    for point in second:
        distances.extend(
            _point_segment_distance(point, start, end)
            for start, end in zip(first, first[1:] + first[:1])
        )
    return min(distances)


def _interpolate(actor: TimedActorTrajectory, t: float) -> TrajectoryPoint | None:
    points = actor.trajectory
    if not points or t < points[0].t or t > points[-1].t:
        return None
    if t == points[-1].t:
        return points[-1]
    times = [point.t for point in points]
    right_index = bisect.bisect_right(times, t)
    left = points[right_index - 1]
    right = points[right_index]
    span = max(right.t - left.t, 1e-12)
    ratio = (t - left.t) / span
    yaw_delta = math.atan2(math.sin(right.yaw - left.yaw), math.cos(right.yaw - left.yaw))
    return TrajectoryPoint(
        t=t,
        x=left.x + (right.x - left.x) * ratio,
        y=left.y + (right.y - left.y) * ratio,
        yaw=left.yaw + yaw_delta * ratio,
        v=left.v + (right.v - left.v) * ratio,
        curvature=left.curvature + (right.curvature - left.curvature) * ratio,
    )


def sample_core_contact(timed: TimedTrajectory, sample_dt: float = 0.02) -> list[ContactSample]:
    by_id = {actor.actor_id: actor for actor in timed.actors}
    if "ego" not in by_id or "npc_attack" not in by_id:
        return []
    first_actor = by_id["ego"]
    second_actor = by_id["npc_attack"]
    start = max(first_actor.trajectory[0].t, second_actor.trajectory[0].t)
    end = min(first_actor.trajectory[-1].t, second_actor.trajectory[-1].t)
    if end < start:
        return []
    count = max(1, int(math.ceil((end - start) / sample_dt)))
    times = [min(end, start + index * sample_dt) for index in range(count + 1)]
    samples: list[ContactSample] = []
    for t in times:
        first_pose = _interpolate(first_actor, t)
        second_pose = _interpolate(second_actor, t)
        if first_pose is None or second_pose is None:
            continue
        first_box = vehicle_corners(Pose2D(first_pose.x, first_pose.y, first_pose.yaw))
        second_box = vehicle_corners(Pose2D(second_pose.x, second_pose.y, second_pose.yaw))
        intersects = polygons_intersect(first_box, second_box)
        samples.append(
            ContactSample(
                t=t,
                first_point=(first_pose.x, first_pose.y),
                second_point=(second_pose.x, second_pose.y),
                center_distance_m=math.hypot(first_pose.x - second_pose.x, first_pose.y - second_pose.y),
                clearance_m=0.0 if intersects else polygon_clearance(first_box, second_box),
                intersects=intersects,
            )
        )
    return samples


def first_contact(samples: list[ContactSample]) -> ContactSample | None:
    return next((sample for sample in samples if sample.intersects), None)


def closest_clearance(samples: list[ContactSample]) -> ContactSample | None:
    if not samples:
        return None
    return min(samples, key=lambda sample: (sample.clearance_m, sample.center_distance_m, sample.t))
