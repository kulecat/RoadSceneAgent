"""Auditable quality gates and ranking for paper-showcase candidates."""

from __future__ import annotations

import json
import math
from pathlib import Path

from roadscene_agent.paper_showcase.models import (
    CandidateMetrics,
    HardGateResult,
    ScoreBreakdown,
    ShowcaseSearchConfig,
)
from roadscene_agent.road_rag.schemas import MapInfo
from roadscene_agent.semantic_trajectory_generation.geometry.polyline import project_point_to_polyline
from roadscene_agent.semantic_trajectory_generation.schemas import TimedTrajectory
from roadscene_agent.semantic_trajectory_generation.validation.validator import (
    compute_min_distance,
    interpolate_actor,
)


def _center_score(value: float, low: float, high: float) -> float:
    center = (low + high) / 2.0
    half = max((high - low) / 2.0, 1e-6)
    return max(0.0, 1.0 - abs(value - center) / half)


def evaluate_hard_gate(metrics: CandidateMetrics, config: ShowcaseSearchConfig) -> HardGateResult:
    reasons: list[str] = []
    if not metrics.validation_passed:
        reasons.append("validation_failed")
    if metrics.collision:
        reasons.append("collision")
    if not config.min_distance_range_m[0] <= metrics.min_distance_m <= config.min_distance_range_m[1]:
        reasons.append("min_distance_out_of_range")
    if not config.display_ttc_range_s[0] <= metrics.display_ttc_s <= config.display_ttc_range_s[1]:
        reasons.append("display_ttc_out_of_range")
    if metrics.lane_departure:
        reasons.append("lane_departure")
    if not metrics.core_routes_forward:
        reasons.append("reverse_or_non_forward_route")
    if not metrics.all_routes_forward:
        reasons.append("background_reverse_or_non_forward_route")
    if not metrics.distinct_core_approaches:
        reasons.append("same_core_approach")
    if metrics.closest_to_anchor_m > 3.0:
        reasons.append("risk_not_at_interaction_anchor")
    if metrics.max_speed_jump_mps > 2.0:
        reasons.append("speed_discontinuity")
    if metrics.max_position_jump_m > 3.0:
        reasons.append("trajectory_jump")
    if metrics.background_collision_count:
        reasons.append("unexpected_background_collision")
    if metrics.background_maneuver_count < 2:
        reasons.append("insufficient_background_diversity")
    return HardGateResult(passed=not reasons, reasons=reasons)


def score_candidate(
    metrics: CandidateMetrics,
    *,
    label_overlap_count: int,
    path_margin_px: float,
) -> ScoreBreakdown:
    interaction = 50.0 * (
        0.55 * _center_score(metrics.min_distance_m, 0.8, 1.5)
        + 0.45 * _center_score(metrics.display_ttc_s, 0.8, 1.2)
    )
    composition = 25.0 * max(0.0, min(1.0, path_margin_px / 60.0))
    semantic = 15.0 if metrics.core_routes_forward and metrics.distinct_core_approaches else 0.0
    background = 10.0 * min(metrics.background_maneuver_count / 3.0, 1.0)
    overlap_penalty = min(label_overlap_count * 2.5, 15.0)
    total = max(0.0, interaction + composition + semantic + background - overlap_penalty)
    return ScoreBreakdown(
        interaction_quality=round(interaction, 3),
        composition_quality=round(composition, 3),
        semantic_clarity=round(semantic, 3),
        background_quality=round(background, 3),
        total=round(total, 3),
    )


def estimate_composition_inputs(xy_path_path: str, map_info_path: str) -> tuple[int, float]:
    xy_path = json.loads(Path(xy_path_path).read_text(encoding="utf-8"))
    map_info = MapInfo.model_validate_json(Path(map_info_path).read_text(encoding="utf-8"))
    starts = [(actor["points"][0]["x"], actor["points"][0]["y"]) for actor in xy_path["actors"]]
    label_overlap_count = sum(
        math.dist(first, second) < 6.0
        for index, first in enumerate(starts)
        for second in starts[index + 1 :]
    )
    map_points = [point for lane in map_info.lanes for point in lane.centerline]
    min_x = min(point[0] for point in map_points)
    max_x = max(point[0] for point in map_points)
    min_y = min(point[1] for point in map_points)
    max_y = max(point[1] for point in map_points)
    interaction_x, interaction_y = xy_path["interaction_point"]
    scale = min(1400.0 / max(max_x - min_x, 1.0), 900.0 / max(max_y - min_y, 1.0))
    interaction_margin_px = scale * min(
        interaction_x - min_x,
        max_x - interaction_x,
        interaction_y - min_y,
        max_y - interaction_y,
    )
    return int(label_overlap_count), max(0.0, interaction_margin_px)


def _actor(trajectory: TimedTrajectory, actor_id: str):
    return next(item for item in trajectory.actors if item.actor_id == actor_id)


def _closest_core_time(trajectory: TimedTrajectory) -> float:
    ego = _actor(trajectory, "ego")
    risk = _actor(trajectory, "npc_attack")
    start = max(ego.trajectory[0].t, risk.trajectory[0].t)
    end = min(ego.trajectory[-1].t, risk.trajectory[-1].t)
    sample_dt = min(trajectory.dt / 10.0, 0.05)
    steps = max(0, int(math.floor((end - start) / sample_dt)))
    pairs: list[tuple[float, float]] = []
    for step in range(steps + 1):
        t = start + step * sample_dt
        first = interpolate_actor(ego, t)
        second = interpolate_actor(risk, t)
        if first is not None and second is not None:
            pairs.append((math.dist(first, second), t))
    return min(pairs)[1] if pairs else 0.0


def estimate_display_ttc(
    trajectory: dict,
    reference_actor_id: str = "ego",
    risk_actor_id: str = "npc_attack",
) -> float:
    timed = TimedTrajectory.model_validate(trajectory)
    first = _actor(timed, reference_actor_id)
    second = _actor(timed, risk_actor_id)
    start = max(first.trajectory[0].t, second.trajectory[0].t)
    end = min(first.trajectory[-1].t, second.trajectory[-1].t)
    if end - start <= timed.dt:
        return 999.0
    closest_t = _closest_core_time(timed)
    t0 = min(max(start, closest_t - 1.0), end - timed.dt)
    t1 = t0 + timed.dt
    p0 = interpolate_actor(first, t0)
    p1 = interpolate_actor(first, t1)
    q0 = interpolate_actor(second, t0)
    q1 = interpolate_actor(second, t1)
    if p0 is None or p1 is None or q0 is None or q1 is None:
        return 999.0
    rx, ry = q0[0] - p0[0], q0[1] - p0[1]
    vx = (q1[0] - q0[0] - (p1[0] - p0[0])) / timed.dt
    vy = (q1[1] - q0[1] - (p1[1] - p0[1])) / timed.dt
    speed_sq = vx * vx + vy * vy
    if speed_sq <= 1e-9:
        return 999.0
    projected = -(rx * vx + ry * vy) / speed_sq
    return round(projected, 3) if projected > 0.0 else 999.0


def _route_progress_is_forward(actor, route: dict, map_info: MapInfo) -> bool:
    lanes = map_info.lane_by_id()
    polyline: list[tuple[float, float]] = []
    for lane_id in route.get("lane_sequence", []):
        if lane_id not in lanes:
            return False
        for point in lanes[lane_id].centerline:
            if not polyline or math.dist(polyline[-1], point) > 1e-6:
                polyline.append(point)
    if len(polyline) < 2:
        return False
    progress = [project_point_to_polyline((point.x, point.y), polyline)[0] for point in actor.trajectory]
    return all(current + 0.5 >= previous for previous, current in zip(progress, progress[1:]))


def collect_candidate_metrics(
    *,
    trajectory_path: str,
    xy_path_path: str,
    validation_path: str,
    composer_report_path: str,
    map_info_path: str,
    requested_arrival_delta: float,
) -> CandidateMetrics:
    trajectory_data = json.loads(Path(trajectory_path).read_text(encoding="utf-8"))
    xy_path = json.loads(Path(xy_path_path).read_text(encoding="utf-8"))
    validation = json.loads(Path(validation_path).read_text(encoding="utf-8"))
    composer = json.loads(Path(composer_report_path).read_text(encoding="utf-8"))
    map_info = MapInfo.model_validate_json(Path(map_info_path).read_text(encoding="utf-8"))
    timed = TimedTrajectory.model_validate(trajectory_data)
    bindings = composer.get("route_bindings", {})
    ego = _actor(timed, "ego")
    risk_actor = _actor(timed, "npc_attack")
    backgrounds = [actor for actor in timed.actors if actor.actor_id.startswith("npc_bg_")]
    background_ids = {actor.actor_id for actor in backgrounds}

    unexpected_collisions = 0
    for index, first in enumerate(timed.actors):
        for second in timed.actors[index + 1 :]:
            if not ({first.actor_id, second.actor_id} & background_ids):
                continue
            distance = compute_min_distance(first, second, timed.dt)
            unexpected_collisions += int(distance is not None and distance < 1.0)

    ego_route = bindings.get("ego", {})
    risk_route = bindings.get("npc_attack", {})
    first_lane = str(ego_route.get("lane_sequence", [""])[0])
    second_lane = str(risk_route.get("lane_sequence", [""])[0])
    first_approach = "_".join(first_lane.split("_")[:2])
    second_approach = "_".join(second_lane.split("_")[:2])
    background_maneuvers = {
        bindings.get(actor.actor_id, {}).get("maneuver", "") for actor in backgrounds
    } - {""}
    risk_report = validation.get("risk", {})
    geometry = validation.get("geometry", {})
    all_forward = all(
        _route_progress_is_forward(actor, bindings.get(actor.actor_id, {}), map_info)
        for actor in timed.actors
    )
    speed_jumps = [
        abs(current.v - previous.v)
        for actor in timed.actors
        for previous, current in zip(actor.trajectory, actor.trajectory[1:])
    ]
    position_jumps = [
        math.hypot(current.x - previous.x, current.y - previous.y)
        for actor in timed.actors
        for previous, current in zip(actor.trajectory, actor.trajectory[1:])
    ]
    closest_time = _closest_core_time(timed)
    ego_closest = min(ego.trajectory, key=lambda point: abs(point.t - closest_time))
    risk_closest = min(risk_actor.trajectory, key=lambda point: abs(point.t - closest_time))
    closest_midpoint = (
        (ego_closest.x + risk_closest.x) / 2.0,
        (ego_closest.y + risk_closest.y) / 2.0,
    )
    interaction_anchor = tuple(xy_path["interaction_point"])

    return CandidateMetrics(
        validation_passed=bool(validation.get("passed")),
        collision=bool(risk_report.get("collision")),
        min_distance_m=float(risk_report.get("min_distance", 999.0)),
        display_ttc_s=estimate_display_ttc(trajectory_data),
        closest_time_s=round(closest_time, 3),
        arrival_delta_s=requested_arrival_delta,
        lane_departure=not bool(geometry.get("lane_constraint_pass")),
        max_curvature=float(geometry.get("max_curvature", 0.0)),
        max_lateral_acc=float(geometry.get("max_lateral_acc", 0.0)),
        core_routes_forward=(
            _route_progress_is_forward(ego, ego_route, map_info)
            and _route_progress_is_forward(risk_actor, risk_route, map_info)
        ),
        all_routes_forward=all_forward,
        distinct_core_approaches=bool(
            first_approach and second_approach and first_approach != second_approach
        ),
        closest_to_anchor_m=round(math.dist(closest_midpoint, interaction_anchor), 3),
        max_speed_jump_mps=round(max(speed_jumps, default=0.0), 3),
        max_position_jump_m=round(max(position_jumps, default=0.0), 3),
        background_collision_count=unexpected_collisions,
        background_maneuver_count=len(background_maneuvers),
    )
