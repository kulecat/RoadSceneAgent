"""Polyline sampling and projection utilities."""

from __future__ import annotations

import math

Point = tuple[float, float]


def point_distance(first: Point, second: Point) -> float:
    return math.hypot(second[0] - first[0], second[1] - first[1])


def compute_polyline_length(points: list[Point]) -> float:
    return sum(point_distance(first, second) for first, second in zip(points, points[1:]))


def cumulative_lengths(points: list[Point]) -> list[float]:
    distances = [0.0]
    for first, second in zip(points, points[1:]):
        distances.append(distances[-1] + point_distance(first, second))
    return distances


def sample_polyline_by_s(points: list[Point], s: float) -> tuple[Point, float]:
    if len(points) < 2:
        raise ValueError("Polyline must contain at least two points.")

    distances = cumulative_lengths(points)
    total = distances[-1]
    target = max(0.0, min(total, s))
    for index, (start_distance, end_distance) in enumerate(zip(distances, distances[1:])):
        if end_distance < target and index < len(distances) - 2:
            continue
        start = points[index]
        end = points[index + 1]
        segment_length = end_distance - start_distance
        ratio = 0.0 if segment_length == 0.0 else (target - start_distance) / segment_length
        x = start[0] + (end[0] - start[0]) * ratio
        y = start[1] + (end[1] - start[1]) * ratio
        yaw = math.atan2(end[1] - start[1], end[0] - start[0])
        return (round(x, 6), round(y, 6)), yaw

    end = points[-1]
    prev = points[-2]
    return (round(end[0], 6), round(end[1], 6)), math.atan2(end[1] - prev[1], end[0] - prev[0])


def compute_heading_by_s(points: list[Point], s: float) -> float:
    return sample_polyline_by_s(points, s)[1]


def resample_polyline_by_spacing(points: list[Point], spacing: float) -> list[Point]:
    total = compute_polyline_length(points)
    if total == 0.0:
        return points
    count = max(2, int(math.ceil(total / max(spacing, 1e-6))) + 1)
    return [sample_polyline_by_s(points, total * index / (count - 1))[0] for index in range(count)]


def point_to_segment_distance(point: Point, start: Point, end: Point) -> float:
    dx = end[0] - start[0]
    dy = end[1] - start[1]
    if dx == 0.0 and dy == 0.0:
        return point_distance(point, start)
    ratio = ((point[0] - start[0]) * dx + (point[1] - start[1]) * dy) / (dx * dx + dy * dy)
    ratio = max(0.0, min(1.0, ratio))
    projection = (start[0] + ratio * dx, start[1] + ratio * dy)
    return point_distance(point, projection)


def point_to_polyline_distance(point: Point, polyline: list[Point]) -> float:
    return min(point_to_segment_distance(point, first, second) for first, second in zip(polyline, polyline[1:]))


def project_point_to_polyline(point: Point, polyline: list[Point]) -> tuple[float, Point, float]:
    if len(polyline) < 2:
        raise ValueError("Polyline must contain at least two points.")

    best_s = 0.0
    best_projection = polyline[0]
    best_distance = float("inf")
    traversed = 0.0
    for start, end in zip(polyline, polyline[1:]):
        dx = end[0] - start[0]
        dy = end[1] - start[1]
        segment_length = math.hypot(dx, dy)
        if segment_length == 0.0:
            projection = start
            distance = point_distance(point, start)
            ratio = 0.0
        else:
            ratio = ((point[0] - start[0]) * dx + (point[1] - start[1]) * dy) / (segment_length * segment_length)
            ratio = max(0.0, min(1.0, ratio))
            projection = (start[0] + ratio * dx, start[1] + ratio * dy)
            distance = point_distance(point, projection)
        if distance < best_distance:
            best_distance = distance
            best_projection = projection
            best_s = traversed + ratio * segment_length
        traversed += segment_length
    return round(best_s, 6), (round(best_projection[0], 6), round(best_projection[1], 6)), best_distance


def direction_vector(points: list[Point]) -> tuple[float, float]:
    if len(points) < 2:
        return (0.0, 0.0)
    start = points[0]
    end = points[-1]
    dx = end[0] - start[0]
    dy = end[1] - start[1]
    length = math.hypot(dx, dy)
    if length == 0.0:
        return (0.0, 0.0)
    return (dx / length, dy / length)
