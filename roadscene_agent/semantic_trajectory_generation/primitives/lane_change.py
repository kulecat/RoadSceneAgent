"""Lane-change primitive using a quintic lateral profile."""

from __future__ import annotations

import math

from roadscene_agent.road_rag.schemas import Lane
from roadscene_agent.semantic_trajectory_generation.geometry.frenet import quintic_smoothstep, signed_lane_offset_at_s
from roadscene_agent.semantic_trajectory_generation.primitives.base import normalize_s_range
from roadscene_agent.semantic_trajectory_generation.primitives.style import (
    PrimitiveStyleConfig,
    smooth_lateral_drift,
)
from roadscene_agent.semantic_trajectory_generation.schemas import FrenetPoint


def lane_change_points(
    actor_id: str,
    from_lane: Lane,
    to_lane: Lane,
    s_start: float,
    s_end: float,
    spacing: float = 1.0,
    phase: str = "lane_change",
    final_offset_scale: float = 1.0,
    profile_type: str = "normal",
    pre_shift: float = 0.0,
    style: PrimitiveStyleConfig | None = None,
    lane_width: float = 3.5,
    vehicle_width: float = 2.0,
    margin: float = 0.3,
) -> list[FrenetPoint]:
    s_start, s_end = normalize_s_range(s_start, s_end)
    count = max(2, int(math.ceil((s_end - s_start) / max(spacing, 1e-6))) + 1)
    points: list[FrenetPoint] = []
    for index in range(count):
        ratio = index / (count - 1)
        profiled_ratio = _profile_ratio(ratio, profile_type)
        s = s_start + (s_end - s_start) * ratio
        target_offset = signed_lane_offset_at_s(from_lane.centerline, to_lane.centerline, s) * final_offset_scale
        l = pre_shift * (1.0 - quintic_smoothstep(profiled_ratio)) + target_offset * quintic_smoothstep(profiled_ratio)
        if style is not None:
            l += smooth_lateral_drift(s, style) * math.sin(math.pi * ratio)
            l = _clamp_lane_change_corridor(l, target_offset, lane_width, vehicle_width, margin)
        points.append(
            FrenetPoint(
                actor_id=actor_id,
                lane_id=from_lane.lane_id,
                s=round(s, 3),
                l=round(l, 3),
                phase=phase,
            )
        )
    return points


def quintic_lane_change_profile(ratio: float, lane_width: float) -> float:
    return lane_width * quintic_smoothstep(ratio)


def _profile_ratio(ratio: float, profile_type: str) -> float:
    ratio = max(0.0, min(1.0, ratio))
    if profile_type == "normal":
        return ratio
    if profile_type == "aggressive_late_cut":
        return ratio**1.4
    if profile_type == "cautious_early_drift":
        return ratio**0.7
    raise ValueError(f"Unknown lane_change profile_type {profile_type!r}.")


def _clamp_lane_change_corridor(
    l: float,
    target_offset: float,
    lane_width: float,
    vehicle_width: float,
    margin: float,
) -> float:
    center_limit = max(0.0, lane_width / 2.0 - vehicle_width / 2.0 - margin)
    lower, upper = sorted((0.0, target_offset))
    return max(lower - center_limit, min(upper + center_limit, l))
