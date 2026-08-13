"""Validation for semantic generated trajectories."""

from __future__ import annotations

import math

from roadscene_agent.road_rag.schemas import MapInfo
from roadscene_agent.semantic_trajectory_generation.geometry.curvature import max_heading_delta
from roadscene_agent.semantic_trajectory_generation.geometry.polyline import point_to_polyline_distance
from roadscene_agent.semantic_trajectory_generation.schemas import AnchorPlan, TimedActorTrajectory, TimedTrajectory, ValidationReport


def validate_lane_change_overtake(
    timed: TimedTrajectory,
    map_info: MapInfo,
    anchor_plan: AnchorPlan,
    lane_tolerance: float = 1.2,
    max_curvature_threshold: float = 0.18,
    max_lateral_acc_threshold: float = 4.0,
) -> tuple[TimedTrajectory, ValidationReport]:
    geometry = validate_geometry(timed, map_info, lane_tolerance, max_curvature_threshold, max_lateral_acc_threshold)
    behavior = validate_behavior(anchor_plan)
    risk = validate_risk(timed, anchor_plan)
    repair_suggestions = repair_suggestions_for(geometry, behavior, risk)
    passed = bool(geometry["passed"] and behavior["passed"] and risk["passed"])
    timing_policy = timed.risk_metrics.get("timing_policy", {})
    report = ValidationReport(
        scenario_id=timed.scenario_id,
        passed=passed,
        geometry=geometry,
        behavior=behavior,
        risk=risk,
        repair_suggestions=repair_suggestions,
    )
    timed.risk_metrics = {
        "target_ttc": anchor_plan.interaction.target_ttc,
        "actual_min_ttc": risk["actual_min_ttc"],
        "target_min_distance": anchor_plan.interaction.target_min_distance,
        "min_distance": risk["min_distance"],
        "collision": risk["collision"],
        "lane_departure": not geometry["lane_constraint_pass"],
        "max_curvature": geometry["max_curvature"],
        "max_lateral_acc": geometry["max_lateral_acc"],
        "timing_policy": timing_policy,
    }
    return timed, report


def validate_geometry(
    timed: TimedTrajectory,
    map_info: MapInfo,
    lane_tolerance: float,
    max_curvature_threshold: float,
    max_lateral_acc_threshold: float,
) -> dict[str, object]:
    lane_width = estimate_lane_width(map_info)
    allowed_distance = lane_width / 2.0 + lane_tolerance
    max_curvature = 0.0
    max_lateral_acc = 0.0
    lane_departures = []
    heading_deltas = []
    for actor in timed.actors:
        yaws = [point.yaw for point in actor.trajectory]
        if yaws:
            heading_deltas.append(max_heading_delta(yaws))
        for point in actor.trajectory:
            max_curvature = max(max_curvature, abs(point.curvature))
            max_lateral_acc = max(max_lateral_acc, point.v * point.v * abs(point.curvature))
            if not point_is_near_any_lane((point.x, point.y), map_info, allowed_distance):
                lane_departures.append({"actor_id": actor.actor_id, "t": point.t, "x": point.x, "y": point.y})
                if len(lane_departures) >= 5:
                    break
    max_heading_jump = max(heading_deltas, default=0.0)
    return {
        "passed": not lane_departures and max_curvature <= max_curvature_threshold and max_lateral_acc <= max_lateral_acc_threshold,
        "lane_constraint_pass": not lane_departures,
        "lane_departure_samples": lane_departures,
        "max_curvature": round(max_curvature, 6),
        "max_curvature_threshold": max_curvature_threshold,
        "max_lateral_acc": round(max_lateral_acc, 6),
        "max_lateral_acc_threshold": max_lateral_acc_threshold,
        "max_heading_delta": round(max_heading_jump, 6),
    }


def point_is_near_any_lane(point: tuple[float, float], map_info: MapInfo, allowed_distance: float) -> bool:
    return any(point_to_polyline_distance(point, lane.centerline) <= allowed_distance for lane in map_info.lanes)


def estimate_lane_width(map_info: MapInfo) -> float:
    widths = []
    for lane in map_info.lanes:
        if lane.boundary_left and lane.boundary_right:
            count = min(len(lane.boundary_left), len(lane.boundary_right), 5)
            for index in range(count):
                left = lane.boundary_left[index]
                right = lane.boundary_right[index]
                widths.append(math.hypot(left[0] - right[0], left[1] - right[1]))
    return sum(widths) / len(widths) if widths else 3.2


def validate_behavior(anchor_plan: AnchorPlan) -> dict[str, object]:
    ego = {anchor.name: anchor for anchor in anchor_plan.anchors["ego"]}
    front = {anchor.name: anchor for anchor in anchor_plan.anchors["npc_front"]}
    attack = {anchor.name: anchor for anchor in anchor_plan.anchors["npc_attack"]}
    front_ahead = front["start"].s > ego["start"].s
    lane_change_contains_risk = ego["lane_change_start"].s <= anchor_plan.interaction.s <= ego["lane_change_end"].s
    attack_rear_to_interaction = attack["start"].s < anchor_plan.interaction.s
    return {
        "passed": front_ahead and lane_change_contains_risk and attack_rear_to_interaction,
        "front_vehicle_ahead": front_ahead,
        "risk_occurs_during_lane_change": lane_change_contains_risk,
        "attack_vehicle_rear_to_interaction": attack_rear_to_interaction,
    }


def validate_risk(timed: TimedTrajectory, anchor_plan: AnchorPlan) -> dict[str, object]:
    ego = get_actor(timed, anchor_plan.interaction.ego_actor_id)
    attack = get_actor(timed, anchor_plan.interaction.target_actor_id)
    min_distance = compute_min_distance(ego, attack, timed.dt)
    actual_ttc = estimate_ttc(ego, attack, timed.dt, anchor_plan.interaction.target_min_distance)
    collision = min_distance is not None and min_distance < 1.0
    collision_ok = collision if anchor_plan.interaction.collision_expected else not collision
    target_ttc = anchor_plan.interaction.target_ttc
    target_min_distance = anchor_plan.interaction.target_min_distance
    min_distance_ok = min_distance is not None and min_distance <= target_min_distance + 1.5
    ttc_ok = actual_ttc is not None and actual_ttc <= target_ttc + 1.0
    return {
        "passed": bool(min_distance_ok and ttc_ok and collision_ok),
        "target_ttc": target_ttc,
        "actual_min_ttc": actual_ttc,
        "target_min_distance": target_min_distance,
        "min_distance": round(min_distance, 3) if min_distance is not None else None,
        "collision": collision,
        "collision_expected": anchor_plan.interaction.collision_expected,
    }


def get_actor(timed: TimedTrajectory, actor_id: str) -> TimedActorTrajectory:
    for actor in timed.actors:
        if actor.actor_id == actor_id:
            return actor
    raise ValueError(f"Actor {actor_id!r} not found.")


def compute_min_distance(first: TimedActorTrajectory, second: TimedActorTrajectory, dt: float) -> float | None:
    start = max(first.trajectory[0].t, second.trajectory[0].t)
    end = min(first.trajectory[-1].t, second.trajectory[-1].t)
    if end <= start:
        return None
    min_distance = float("inf")
    steps = int(math.ceil((end - start) / dt)) + 1
    for step in range(steps):
        t = start + step * dt
        p0 = interpolate_actor(first, t)
        p1 = interpolate_actor(second, t)
        if p0 is None or p1 is None:
            continue
        min_distance = min(min_distance, math.hypot(p1[0] - p0[0], p1[1] - p0[1]))
    return min_distance if min_distance != float("inf") else None


def estimate_ttc(first: TimedActorTrajectory, second: TimedActorTrajectory, dt: float, distance_threshold: float) -> float | None:
    start = max(first.trajectory[0].t, second.trajectory[0].t)
    end = min(first.trajectory[-1].t, second.trajectory[-1].t)
    min_ttc = float("inf")
    steps = int(math.ceil((end - start) / dt)) + 1
    for step in range(steps):
        t = start + step * dt
        p0 = interpolate_actor(first, t)
        p1 = interpolate_actor(second, t)
        n0 = interpolate_actor(first, t + dt)
        n1 = interpolate_actor(second, t + dt)
        if p0 is None or p1 is None or n0 is None or n1 is None:
            continue
        rel = (p1[0] - p0[0], p1[1] - p0[1])
        distance = math.hypot(rel[0], rel[1])
        if distance > max(20.0, distance_threshold * 12.0):
            continue
        v0 = ((n0[0] - p0[0]) / dt, (n0[1] - p0[1]) / dt)
        v1 = ((n1[0] - p1[0]) / dt, (n1[1] - p1[1]) / dt)
        rel_v = (v1[0] - v0[0], v1[1] - v0[1])
        closing = -((rel[0] * rel_v[0] + rel[1] * rel_v[1]) / max(distance, 1e-6))
        if closing > 1e-6:
            min_ttc = min(min_ttc, distance / closing)
    return round(min_ttc, 3) if min_ttc != float("inf") else None


def interpolate_actor(actor: TimedActorTrajectory, t: float) -> tuple[float, float] | None:
    points = actor.trajectory
    if not points or t < points[0].t or t > points[-1].t:
        return None
    for first, second in zip(points, points[1:]):
        if first.t <= t <= second.t:
            span = second.t - first.t
            ratio = 0.0 if span == 0.0 else (t - first.t) / span
            return (first.x + (second.x - first.x) * ratio, first.y + (second.y - first.y) * ratio)
    last = points[-1]
    return (last.x, last.y)


def repair_suggestions_for(geometry: dict[str, object], behavior: dict[str, object], risk: dict[str, object]) -> list[str]:
    suggestions = []
    if not geometry["lane_constraint_pass"]:
        suggestions.append("recompute lane-change corridor or reduce lateral offset")
    if float(geometry["max_curvature"]) > float(geometry["max_curvature_threshold"]):
        suggestions.append("increase lane_change_length")
    if float(geometry["max_lateral_acc"]) > float(geometry["max_lateral_acc_threshold"]):
        suggestions.append("increase lane_change_length or reduce ego_speed")
    if not behavior["front_vehicle_ahead"]:
        suggestions.append("increase front_vehicle_distance")
    if risk["actual_min_ttc"] is None or not risk["passed"]:
        suggestions.append("adjust npc_attack_start_time or attack_speed")
    return suggestions
