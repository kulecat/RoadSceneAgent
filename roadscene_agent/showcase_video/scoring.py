"""Deterministic visual scoring for showcase render variants."""

from __future__ import annotations

import math

from pydantic import BaseModel, Field

from roadscene_agent.semantic_trajectory_generation.visualization.plot import (
    find_closest_pair_with_time,
    publication_view_points,
)

from .catalog import ShowcaseCaseBundle
from .models import RenderVariant
from .renderer import interpolate_actor_pose


class VariantScore(BaseModel):
    variant_id: str
    total: float
    components: dict[str, float] = Field(default_factory=dict)


def _clamp(value: float) -> float:
    return max(0.0, min(1.0, value))


def _view_bounds(bundle: ShowcaseCaseBundle, zoom: float) -> tuple[float, float, float, float]:
    points = publication_view_points(bundle.map_info, bundle.xy_path, bundle.anchor_plan)
    xs = [point[0] for point in points]
    ys = [point[1] for point in points]
    center_x = (min(xs) + max(xs)) / 2.0
    center_y = (min(ys) + max(ys)) / 2.0
    half_x = (max(xs) - min(xs)) / (2.0 * max(zoom, 0.1))
    half_y = (max(ys) - min(ys)) / (2.0 * max(zoom, 0.1))
    return center_x - half_x, center_y - half_y, center_x + half_x, center_y + half_y


def _inside(point: tuple[float, float], bounds: tuple[float, float, float, float]) -> bool:
    return bounds[0] <= point[0] <= bounds[2] and bounds[1] <= point[1] <= bounds[3]


def _trail_continuity(bundle: ShowcaseCaseBundle) -> float:
    scores = []
    for actor in bundle.timed.actors:
        lengths = [
            math.hypot(second.x - first.x, second.y - first.y)
            for first, second in zip(actor.trajectory, actor.trajectory[1:])
            if math.hypot(second.x - first.x, second.y - first.y) > 1e-6
        ]
        if not lengths:
            continue
        ordered = sorted(lengths)
        median = ordered[len(ordered) // 2]
        scores.append(_clamp(1.0 - max(0.0, max(lengths) / max(median, 1e-6) - 3.0) / 6.0))
    return sum(scores) / len(scores) if scores else 1.0


def score_variant(bundle: ShowcaseCaseBundle, variant: RenderVariant) -> VariantScore:
    bounds = _view_bounds(bundle, variant.zoom)
    view_area = max((bounds[2] - bounds[0]) * (bounds[3] - bounds[1]), 1e-6)
    lane_points = [point for lane in bundle.map_info.lanes for point in lane.centerline]
    lane_x = [point[0] for point in lane_points]
    lane_y = [point[1] for point in lane_points]
    road_area = max((max(lane_x) - min(lane_x)) * (max(lane_y) - min(lane_y)), 1e-6)
    utilization = road_area / view_area
    road_utilization = _clamp(1.0 - abs(utilization - 0.58) / 0.58)

    core = [actor for actor in bundle.timed.actors if actor.actor_id in {"ego", "npc_attack"}]
    start = min(actor.trajectory[0].t for actor in core)
    end = max(actor.trajectory[-1].t for actor in core)
    sample_times = [start + (end - start) * ratio for ratio in (0.15, 0.4, 0.65, 0.9)]
    visible = 0
    possible = 0
    for actor in core:
        for sample_t in sample_times:
            pose = interpolate_actor_pose(actor, sample_t)
            if pose is None:
                continue
            possible += 1
            visible += int(_inside((pose.x, pose.y), bounds))
    core_visibility = visible / possible if possible else 0.0

    closest = find_closest_pair_with_time(bundle.timed)
    interaction_visibility = 0.0
    if closest is not None:
        interaction_visibility = float(_inside(closest.first_point, bounds) and _inside(closest.second_point, bounds))

    components = {
        "road_utilization": road_utilization,
        "core_visibility": core_visibility,
        "interaction_visibility": interaction_visibility,
        "trail_continuity": _trail_continuity(bundle),
        "annotation_clearance": 1.0,
    }
    total = sum(components.values()) / len(components)
    return VariantScore(variant_id=variant.variant_id, total=round(total, 6), components=components)


def select_best_variant(scores: list[VariantScore]) -> VariantScore:
    if not scores:
        raise ValueError("at least one variant score is required")
    return max(scores, key=lambda score: (score.total, score.variant_id == "balanced"))
