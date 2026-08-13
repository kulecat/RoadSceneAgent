"""Longitudinal motion primitives.

These primitives do not solve detailed speed profiles. They produce the
lane-local spatial skeleton and preserve phase labels so the timing layer can
assign speeds and timestamps later.
"""

from __future__ import annotations

from roadscene_agent.semantic_trajectory_generation.primitives.lane_keep import lane_keep_points
from roadscene_agent.semantic_trajectory_generation.schemas import FrenetPoint


def accelerate_points(
    actor_id: str,
    lane_id: str,
    s_start: float,
    s_end: float,
    spacing: float = 1.0,
) -> list[FrenetPoint]:
    return lane_keep_points(actor_id, lane_id, s_start, s_end, phase="accelerate", spacing=spacing)


def decelerate_points(
    actor_id: str,
    lane_id: str,
    s_start: float,
    s_end: float,
    spacing: float = 1.0,
) -> list[FrenetPoint]:
    return lane_keep_points(actor_id, lane_id, s_start, s_end, phase="decelerate", spacing=spacing)


def stop_or_yield_points(
    actor_id: str,
    lane_id: str,
    s_start: float,
    s_stop: float,
    spacing: float = 0.75,
) -> list[FrenetPoint]:
    return lane_keep_points(actor_id, lane_id, s_start, s_stop, phase="stop_or_yield", spacing=spacing)
