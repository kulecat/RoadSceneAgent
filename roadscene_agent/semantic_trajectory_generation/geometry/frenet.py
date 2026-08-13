"""Frenet/cartesian conversion helpers."""

from __future__ import annotations

import math

from roadscene_agent.semantic_trajectory_generation.geometry.polyline import Point, sample_polyline_by_s


def frenet_to_cartesian(centerline: list[Point], s: float, l: float) -> tuple[Point, float]:
    point, yaw = sample_polyline_by_s(centerline, s)
    x = point[0] - math.sin(yaw) * l
    y = point[1] + math.cos(yaw) * l
    return (round(x, 6), round(y, 6)), yaw


def signed_lateral_offset(reference_centerline: list[Point], point: Point, s: float) -> float:
    center, yaw = sample_polyline_by_s(reference_centerline, s)
    dx = point[0] - center[0]
    dy = point[1] - center[1]
    left_normal = (-math.sin(yaw), math.cos(yaw))
    return dx * left_normal[0] + dy * left_normal[1]


def signed_lane_offset_at_s(reference_centerline: list[Point], target_centerline: list[Point], s: float) -> float:
    target_point, _target_yaw = sample_polyline_by_s(target_centerline, s)
    return signed_lateral_offset(reference_centerline, target_point, s)


def quintic_smoothstep(ratio: float) -> float:
    r = max(0.0, min(1.0, ratio))
    return 10.0 * r**3 - 15.0 * r**4 + 6.0 * r**5


def quintic_smoothstep_derivative(ratio: float) -> float:
    r = max(0.0, min(1.0, ratio))
    return 30.0 * r**2 - 60.0 * r**3 + 30.0 * r**4


def quintic_smoothstep_second_derivative(ratio: float) -> float:
    r = max(0.0, min(1.0, ratio))
    return 60.0 * r - 180.0 * r**2 + 120.0 * r**3
