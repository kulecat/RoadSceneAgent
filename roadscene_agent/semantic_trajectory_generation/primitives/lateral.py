"""Lateral and interaction-oriented motion primitives."""

from __future__ import annotations

import math

from roadscene_agent.road_rag.schemas import Lane
from roadscene_agent.semantic_trajectory_generation.geometry.frenet import quintic_smoothstep, signed_lane_offset_at_s
from roadscene_agent.semantic_trajectory_generation.primitives.base import clamp, normalize_s_range
from roadscene_agent.semantic_trajectory_generation.primitives.lane_change import lane_change_points
from roadscene_agent.semantic_trajectory_generation.schemas import FrenetPoint


def cut_in_points(
    actor_id: str,
    from_lane: Lane,
    to_lane: Lane,
    s_start: float,
    s_end: float,
    spacing: float = 0.75,
) -> list[FrenetPoint]:
    return lane_change_points(actor_id, from_lane, to_lane, s_start, s_end, spacing=spacing, phase="cut_in")


def intrusion_points(
    actor_id: str,
    from_lane: Lane,
    toward_lane: Lane,
    s_start: float,
    s_peak: float,
    s_end: float,
    intrusion_ratio: float = 0.45,
    spacing: float = 0.75,
) -> list[FrenetPoint]:
    s_start, s_end = normalize_s_range(s_start, s_end)
    s_peak = clamp(s_peak, s_start, s_end)
    intrusion_ratio = clamp(intrusion_ratio, 0.0, 1.0)
    count = max(3, int(math.ceil((s_end - s_start) / max(spacing, 1e-6))) + 1)
    points: list[FrenetPoint] = []
    for index in range(count):
        ratio = index / (count - 1)
        s = s_start + (s_end - s_start) * ratio
        target_offset = signed_lane_offset_at_s(from_lane.centerline, toward_lane.centerline, s) * intrusion_ratio
        if s <= s_peak:
            local = 0.0 if s_peak == s_start else (s - s_start) / (s_peak - s_start)
            l = target_offset * quintic_smoothstep(local)
            phase = "intrusion"
        else:
            local = 0.0 if s_end == s_peak else (s - s_peak) / (s_end - s_peak)
            l = target_offset * (1.0 - quintic_smoothstep(local))
            phase = "recover_after_intrusion"
        points.append(FrenetPoint(actor_id=actor_id, lane_id=from_lane.lane_id, s=round(s, 3), l=round(l, 3), phase=phase))
    return points


def recover_to_lane_center_points(
    actor_id: str,
    lane_id: str,
    s_start: float,
    s_end: float,
    l_start: float,
    spacing: float = 0.75,
) -> list[FrenetPoint]:
    s_start, s_end = normalize_s_range(s_start, s_end)
    count = max(2, int(math.ceil((s_end - s_start) / max(spacing, 1e-6))) + 1)
    points: list[FrenetPoint] = []
    for index in range(count):
        ratio = index / (count - 1)
        s = s_start + (s_end - s_start) * ratio
        l = l_start * (1.0 - quintic_smoothstep(ratio))
        points.append(FrenetPoint(actor_id=actor_id, lane_id=lane_id, s=round(s, 3), l=round(l, 3), phase="recover_to_lane_center"))
    return points
