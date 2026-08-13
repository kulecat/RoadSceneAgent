"""Curvature and trajectory geometry metrics."""

from __future__ import annotations

import math

from roadscene_agent.semantic_trajectory_generation.geometry.polyline import Point, point_distance


def compute_curvatures(points: list[Point]) -> list[float]:
    if len(points) < 3:
        return [0.0 for _ in points]
    curvatures = [0.0]
    for prev_point, point, next_point in zip(points, points[1:], points[2:]):
        a = point_distance(prev_point, point)
        b = point_distance(point, next_point)
        c = point_distance(prev_point, next_point)
        if a == 0.0 or b == 0.0 or c == 0.0:
            curvatures.append(0.0)
            continue
        area = abs(
            (point[0] - prev_point[0]) * (next_point[1] - prev_point[1])
            - (point[1] - prev_point[1]) * (next_point[0] - prev_point[0])
        ) / 2.0
        curvatures.append(4.0 * area / (a * b * c))
    curvatures.append(0.0)
    return curvatures


def max_heading_delta(yaws: list[float]) -> float:
    if len(yaws) < 2:
        return 0.0
    return max(abs(normalize_angle(second - first)) for first, second in zip(yaws, yaws[1:]))


def normalize_angle(angle: float) -> float:
    while angle <= -math.pi:
        angle += 2.0 * math.pi
    while angle > math.pi:
        angle -= 2.0 * math.pi
    return angle
