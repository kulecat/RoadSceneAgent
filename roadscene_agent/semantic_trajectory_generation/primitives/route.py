"""Route and connector motion primitives."""

from __future__ import annotations

from roadscene_agent.road_rag.schemas import Lane
from roadscene_agent.semantic_trajectory_generation.primitives.lane_change import lane_change_points
from roadscene_agent.semantic_trajectory_generation.primitives.lane_keep import lane_keep_points
from roadscene_agent.semantic_trajectory_generation.schemas import FrenetPoint

RouteSegment = tuple[str, float, float]


def route_follow_points(
    actor_id: str,
    route_segments: list[RouteSegment],
    phase: str = "route_follow",
    spacing: float = 1.0,
) -> list[FrenetPoint]:
    points: list[FrenetPoint] = []
    for lane_id, s_start, s_end in route_segments:
        segment_points = lane_keep_points(actor_id, lane_id, s_start, s_end, phase=phase, spacing=spacing)
        points.extend(segment_points if not points else segment_points[1:])
    return points


def merge_points(
    actor_id: str,
    from_lane: Lane,
    target_lane: Lane,
    s_start: float,
    s_end: float,
    spacing: float = 0.75,
) -> list[FrenetPoint]:
    return lane_change_points(actor_id, from_lane, target_lane, s_start, s_end, spacing=spacing, phase="merge")


def turn_left_points(actor_id: str, route_segments: list[RouteSegment], spacing: float = 0.75) -> list[FrenetPoint]:
    return route_follow_points(actor_id, route_segments, phase="turn_left", spacing=spacing)


def turn_right_points(actor_id: str, route_segments: list[RouteSegment], spacing: float = 0.75) -> list[FrenetPoint]:
    return route_follow_points(actor_id, route_segments, phase="turn_right", spacing=spacing)


def roundabout_enter_points(actor_id: str, route_segments: list[RouteSegment], spacing: float = 0.75) -> list[FrenetPoint]:
    return route_follow_points(actor_id, route_segments, phase="roundabout_enter", spacing=spacing)


def roundabout_circulate_points(actor_id: str, route_segments: list[RouteSegment], spacing: float = 0.75) -> list[FrenetPoint]:
    return route_follow_points(actor_id, route_segments, phase="roundabout_circulate", spacing=spacing)


def roundabout_exit_points(actor_id: str, route_segments: list[RouteSegment], spacing: float = 0.75) -> list[FrenetPoint]:
    return route_follow_points(actor_id, route_segments, phase="roundabout_exit", spacing=spacing)
