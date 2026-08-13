"""Lane-change corridor helpers."""

from __future__ import annotations

from roadscene_agent.semantic_trajectory_generation.geometry.frenet import signed_lane_offset_at_s
from roadscene_agent.semantic_trajectory_generation.geometry.polyline import Point


def lane_change_lateral_offset(
    from_centerline: list[Point],
    to_centerline: list[Point],
    s: float,
) -> float:
    return signed_lane_offset_at_s(from_centerline, to_centerline, s)


def mean_lane_width(from_centerline: list[Point], to_centerline: list[Point], samples: list[float]) -> float:
    offsets = [abs(lane_change_lateral_offset(from_centerline, to_centerline, s)) for s in samples]
    return sum(offsets) / len(offsets) if offsets else 3.2
