"""Lane keeping primitive."""

from __future__ import annotations

import math

from roadscene_agent.semantic_trajectory_generation.primitives.base import normalize_s_range
from roadscene_agent.semantic_trajectory_generation.primitives.style import PrimitiveStyleConfig, apply_lateral_style
from roadscene_agent.semantic_trajectory_generation.schemas import FrenetPoint


def lane_keep_points(
    actor_id: str,
    lane_id: str,
    s_start: float,
    s_end: float,
    phase: str,
    spacing: float = 1.0,
    style: PrimitiveStyleConfig | None = None,
    lane_width: float = 3.5,
    vehicle_width: float = 2.0,
    margin: float = 0.3,
) -> list[FrenetPoint]:
    s_start, s_end = normalize_s_range(s_start, s_end)
    count = max(2, int(math.ceil((s_end - s_start) / max(spacing, 1e-6))) + 1)
    points = [
        FrenetPoint(
            actor_id=actor_id,
            lane_id=lane_id,
            s=round(s_start + (s_end - s_start) * index / (count - 1), 3),
            l=0.0,
            phase=phase,
        )
        for index in range(count)
    ]
    return apply_lateral_style(points, style, lane_width, vehicle_width, margin)
