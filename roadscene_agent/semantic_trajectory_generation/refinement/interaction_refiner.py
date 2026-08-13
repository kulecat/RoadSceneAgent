"""Interaction-aware trajectory refinement.

The first implementation keeps the refiner intentionally conservative. It
does not create unconstrained shortcuts. Instead, it biases the risk actor
toward the reference actor's lane side inside a local interaction window.
"""

from __future__ import annotations

import math

from roadscene_agent.road_rag.schemas import MapInfo
from roadscene_agent.semantic_trajectory_generation.geometry.curvature import compute_curvatures
from roadscene_agent.semantic_trajectory_generation.geometry.frenet import frenet_to_cartesian, signed_lane_offset_at_s
from roadscene_agent.semantic_trajectory_generation.schemas import (
    AnchorPlan,
    InteractionTimingPolicy,
    RefinementPlan,
    RefinementReport,
    TimedTrajectory,
    XYActorPath,
    XYPath,
    XYPoint,
)


def refine_interaction_xy_path(
    xy_path: XYPath,
    initial_timed: TimedTrajectory,
    map_info: MapInfo,
    anchor_plan: AnchorPlan,
    timing_policy: InteractionTimingPolicy,
    before_risk: dict[str, object] | None = None,
    aggressiveness: float = 0.5,
) -> tuple[XYPath, RefinementReport]:
    aggressiveness = max(0.0, min(1.0, aggressiveness))
    if aggressiveness <= 0.0:
        return xy_path, RefinementReport(
            scenario_id=xy_path.scenario_id,
            interaction_id=timing_policy.interaction_id,
            applied=False,
            aggressiveness=aggressiveness,
            before_risk=before_risk or {},
            notes=["aggressiveness is zero; no refinement applied"],
        )

    risk_actor = _get_xy_actor(xy_path, timing_policy.risk_actor_id)
    if not any(point.phase in {"fast_approach", "cut_in", "intrusion", "merge"} for point in risk_actor.points):
        return xy_path, RefinementReport(
            scenario_id=xy_path.scenario_id,
            interaction_id=timing_policy.interaction_id,
            applied=False,
            aggressiveness=aggressiveness,
            before_risk=before_risk or {},
            notes=["risk actor has no adjustable primitive phase"],
        )

    refined_actor = _refine_risk_actor(risk_actor, map_info, anchor_plan, aggressiveness)
    refined_actors = [refined_actor if actor.actor_id == refined_actor.actor_id else actor for actor in xy_path.actors]
    report = RefinementReport(
        scenario_id=xy_path.scenario_id,
        interaction_id=timing_policy.interaction_id,
        applied=True,
        aggressiveness=aggressiveness,
        before_risk=before_risk or {},
        plans=[
            RefinementPlan(
                actor_id=timing_policy.risk_actor_id,
                primitive_phase="fast_approach",
                reason="bias risk actor toward ego-side corridor near the interaction anchor",
                actions=["local_lateral_bias", "curvature_recomputed", "timing_policy_preserved"],
                parameter_changes={
                    "max_lateral_bias_m": round(anchor_plan.derived_parameters.get("lane_width", 3.2) * 0.28 * aggressiveness, 3)
                    if "lane_width" in anchor_plan.derived_parameters
                    else round(_estimate_lane_width(map_info) * 0.28 * aggressiveness, 3),
                    "interaction_s": anchor_plan.interaction.s,
                },
            )
        ],
        constraints={
            "corridor": "risk actor remains inside lane-local lateral bias limit",
            "speed": "speed profile unchanged in this refinement pass",
            "geometry": "yaw and curvature recomputed after local lateral bias",
            "trajectory_count": len(initial_timed.actors),
        },
    )
    return XYPath(
        scenario_id=xy_path.scenario_id,
        map_id=xy_path.map_id,
        actors=refined_actors,
        interaction_point=xy_path.interaction_point,
    ), report


def _refine_risk_actor(
    actor: XYActorPath,
    map_info: MapInfo,
    anchor_plan: AnchorPlan,
    aggressiveness: float,
) -> XYActorPath:
    lanes = map_info.lane_by_id()
    risk_lane = lanes[anchor_plan.interaction.target_lane_id]
    reference_lane = lanes[anchor_plan.interaction.ego_lane_id]
    lane_width = _estimate_lane_width(map_info)
    max_bias = lane_width * 0.28 * aggressiveness
    interaction_s = anchor_plan.interaction.s
    window_s = max(15.0, actor.target_speed * 2.2)

    adjusted_frenet: list[tuple[XYPoint, float]] = []
    raw_points: list[tuple[float, float]] = []
    yaws: list[float] = []
    for point in actor.points:
        if point.phase in {"fast_approach", "cut_in", "intrusion", "merge"}:
            distance = abs(point.s - interaction_s)
            weight = max(0.0, 1.0 - distance / window_s)
            toward_reference_lane = signed_lane_offset_at_s(risk_lane.centerline, reference_lane.centerline, point.s)
            bias = _clamp(toward_reference_lane, -max_bias, max_bias) * _smooth_weight(weight)
            l = point.l + bias
        else:
            l = point.l
        xy, yaw = frenet_to_cartesian(lanes[point.lane_id].centerline, point.s, l)
        adjusted_frenet.append((point, l))
        raw_points.append(xy)
        yaws.append(yaw)

    curvatures = compute_curvatures(raw_points)
    refined_points = [
        XYPoint(
            x=round(xy[0], 3),
            y=round(xy[1], 3),
            yaw=round(yaw, 6),
            curvature=round(curvature, 6),
            s=source.s,
            l=round(l, 3),
            lane_id=source.lane_id,
            phase=source.phase,
        )
        for (source, l), xy, yaw, curvature in zip(adjusted_frenet, raw_points, yaws, curvatures)
    ]
    return XYActorPath(
        actor_id=actor.actor_id,
        role=actor.role,
        route_lanes=actor.route_lanes,
        target_speed=actor.target_speed,
        points=refined_points,
        control_points=_sample_control_points(refined_points),
    )


def _get_xy_actor(xy_path: XYPath, actor_id: str) -> XYActorPath:
    for actor in xy_path.actors:
        if actor.actor_id == actor_id:
            return actor
    raise ValueError(f"Actor {actor_id!r} not found.")


def _smooth_weight(value: float) -> float:
    value = max(0.0, min(1.0, value))
    return 0.5 - 0.5 * math.cos(math.pi * value)


def _clamp(value: float, lower: float, upper: float) -> float:
    return max(lower, min(upper, value))


def _estimate_lane_width(map_info: MapInfo) -> float:
    widths = []
    for lane in map_info.lanes:
        if lane.boundary_left and lane.boundary_right:
            count = min(len(lane.boundary_left), len(lane.boundary_right), 5)
            for index in range(count):
                left = lane.boundary_left[index]
                right = lane.boundary_right[index]
                widths.append(math.hypot(left[0] - right[0], left[1] - right[1]))
    return sum(widths) / len(widths) if widths else 3.2


def _sample_control_points(points: list[XYPoint]) -> list[tuple[float, float]]:
    if len(points) <= 6:
        return [(point.x, point.y) for point in points]
    indices = sorted({0, len(points) // 4, len(points) // 2, 3 * len(points) // 4, len(points) - 1})
    return [(points[index].x, points[index].y) for index in indices]
