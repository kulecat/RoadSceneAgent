"""Fast approach primitive."""

from __future__ import annotations

from roadscene_agent.semantic_trajectory_generation.primitives.lane_keep import lane_keep_points
from roadscene_agent.semantic_trajectory_generation.primitives.style import PrimitiveStyleConfig, clamp_lateral_offset
from roadscene_agent.semantic_trajectory_generation.schemas import FrenetPoint


def fast_approach_points(
    actor_id: str,
    lane_id: str,
    s_start: float,
    s_end: float,
    spacing: float = 1.0,
    target_s: float | None = None,
    target_l: float | None = None,
    side_bias: float = 0.0,
    aggressiveness: float | None = None,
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
        phase="fast_approach",
        spacing=spacing,
        style=style,
        lane_width=lane_width,
        vehicle_width=vehicle_width,
        margin=margin,
    )
    if target_l is None and side_bias == 0.0:
        return points

    strength = style.aggressiveness if aggressiveness is None and style is not None else aggressiveness
    strength = 0.5 if strength is None else max(0.0, min(1.0, strength))
    target_offset = (target_l or 0.0) * strength + side_bias
    if target_s is None:
        target_s = (s_start + s_end) / 2.0
    span = max(abs(s_end - s_start), 1e-6)
    adjusted: list[FrenetPoint] = []
    for point in points:
        influence = max(0.0, 1.0 - abs(point.s - target_s) / span)
        l = clamp_lateral_offset(point.l + target_offset * influence, lane_width, vehicle_width, margin)
        adjusted.append(point.model_copy(update={"l": round(l, 3)}))
    return adjusted
