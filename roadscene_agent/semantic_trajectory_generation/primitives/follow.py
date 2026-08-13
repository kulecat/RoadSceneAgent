"""Follow primitive.

The first MVP models following as lane keeping with an anchor relationship
to the slow front vehicle. The semantic relationship is checked by validation.
"""

from __future__ import annotations

from roadscene_agent.semantic_trajectory_generation.primitives.lane_keep import lane_keep_points
from roadscene_agent.semantic_trajectory_generation.primitives.style import PrimitiveStyleConfig, clamp_lateral_offset
from roadscene_agent.semantic_trajectory_generation.schemas import FrenetPoint


def follow_points(
    actor_id: str,
    lane_id: str,
    s_start: float,
    s_end: float,
    spacing: float = 1.0,
    target_lane_side_bias: float = 0.0,
    style: PrimitiveStyleConfig | None = None,
    lane_width: float = 3.5,
    vehicle_width: float = 2.0,
    margin: float = 0.3,
) -> list[FrenetPoint]:
    points = lane_keep_points(
        actor_id,
        lane_id,
        s_start,
        s_end,
        phase="follow_front_vehicle",
        spacing=spacing,
        style=style,
        lane_width=lane_width,
        vehicle_width=vehicle_width,
        margin=margin,
    )
    if target_lane_side_bias == 0.0:
        return points
    count = max(len(points) - 1, 1)
    adjusted: list[FrenetPoint] = []
    for index, point in enumerate(points):
        ratio = index / count
        l = clamp_lateral_offset(point.l + target_lane_side_bias * ratio, lane_width, vehicle_width, margin)
        adjusted.append(point.model_copy(update={"l": round(l, 3)}))
    return adjusted
