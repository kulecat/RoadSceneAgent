"""Generic primitive-composition executor for scenarios without a dedicated skill."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field

from roadscene_agent.llm.schemas import BackgroundActorSpec, PrimitiveActorPlan, PrimitiveCompositionPlan
from roadscene_agent.road_rag.schemas import MapInfo, RetrievalResult, RouteTemplate
from roadscene_agent.semantic_trajectory_generation.export.writer import write_json_data, write_json_model
from roadscene_agent.semantic_trajectory_generation.geometry.curvature import compute_curvatures
from roadscene_agent.semantic_trajectory_generation.geometry.frenet import frenet_to_cartesian, signed_lateral_offset
from roadscene_agent.semantic_trajectory_generation.geometry.polyline import (
    compute_polyline_length,
    point_distance,
    point_to_polyline_distance,
    project_point_to_polyline,
    resample_polyline_by_spacing,
)
from roadscene_agent.semantic_trajectory_generation.primitives import (
    PrimitiveStyleConfig,
    cut_in_points,
    fast_approach_points,
    get_default_style,
    intrusion_points,
    roundabout_circulate_points,
    roundabout_enter_points,
    roundabout_exit_points,
    route_follow_points,
    style_report_entry,
    turn_left_points,
    turn_right_points,
)
from roadscene_agent.semantic_trajectory_generation.schemas import (
    Anchor,
    AnchorPlan,
    FrenetActorPath,
    FrenetPoint,
    InteractionPlan,
    InteractionTimingPolicy,
    TimedActorTrajectory,
    TimedTrajectory,
    TrajectoryPoint,
    ValidationReport,
    XYActorPath,
    XYPath,
    XYPoint,
)
from roadscene_agent.semantic_trajectory_generation.timing.optimizer import build_timed_trajectory
from roadscene_agent.semantic_trajectory_generation.validation.validator import (
    compute_min_distance,
    estimate_ttc,
    get_actor,
    validate_geometry,
)
from roadscene_agent.semantic_trajectory_generation.visualization.plot import plot_semantic_scenario, plot_temporal_scenario


class PrimitiveComposerResult(BaseModel):
    scenario_id: str
    output_dir: str
    primitive_composition_plan_path: str
    primitive_composer_report_path: str
    primitive_style_report_path: str
    anchor_plan_path: str
    frenet_path_path: str
    xy_path_path: str
    interaction_timing_policy_path: str
    trajectory_path: str
    validation_report_path: str
    visualization_path: str
    temporal_visualization_path: str
    composer_report: dict[str, Any] = Field(default_factory=dict)


def compose_primitive_scenario(
    scenario_id: str,
    output_dir: str | Path,
    map_info: MapInfo,
    retrieval_result: RetrievalResult,
    plan: PrimitiveCompositionPlan,
    dt: float = 0.1,
) -> PrimitiveComposerResult:
    if not plan.supported:
        raise ValueError(plan.unsupported_reason or "PrimitiveCompositionPlan is not supported.")
    if not plan.interactions:
        raise ValueError("PrimitiveCompositionPlan must include at least one interaction.")

    target_dir = Path(output_dir)
    target_dir.mkdir(parents=True, exist_ok=True)

    interaction = plan.interactions[0]
    route_bindings = _bind_routes(map_info, retrieval_result, plan)
    conflict_point, conflict_source = _choose_conflict_point(
        map_info,
        route_bindings[interaction.reference_actor_id],
        route_bindings[interaction.risk_actor_id],
        retrieval_result.conflict_points,
    )
    actor_plans = _expand_background_actor_plans(plan, route_bindings)
    frenet_paths = [
        _build_actor_frenet_path(
            map_info,
            actor_plan,
            route_bindings[actor_plan.actor_id],
            interaction_point=conflict_point,
            interaction_target_route=(
                route_bindings[interaction.reference_actor_id]
                if actor_plan.actor_id == interaction.risk_actor_id
                else None
            ),
        )
        for actor_plan in actor_plans
    ]
    primitive_style_report = _build_primitive_style_report(scenario_id, map_info.map_id, actor_plans, frenet_paths)
    xy_path = _convert_frenet_paths_to_xy(scenario_id, map_info, frenet_paths, conflict_point)
    if interaction.interaction_type == "rear_end_risk":
        reference_path = _xy_actor(xy_path, interaction.reference_actor_id)
        conflict_point = _rear_end_interaction_point(reference_path)
        xy_path.interaction_point = conflict_point
    elif interaction.interaction_type in {
        "left_turn_vs_straight_conflict",
        "turn_vs_straight_collision",
        "merge_conflict",
    }:
        reference_path = _xy_actor(xy_path, interaction.reference_actor_id)
        risk_path = _xy_actor(xy_path, interaction.risk_actor_id)
        conflict_point = _refine_path_interaction_point(reference_path, risk_path, conflict_point)
        xy_path.interaction_point = conflict_point
    anchor_plan = _build_anchor_plan(
        scenario_id=scenario_id,
        map_info=map_info,
        frenet_paths=frenet_paths,
        route_bindings=route_bindings,
        conflict_point=conflict_point,
        interaction_type=interaction.interaction_type,
        reference_actor_id=interaction.reference_actor_id,
        risk_actor_id=interaction.risk_actor_id,
        target_ttc=interaction.target_ttc,
        target_min_distance=interaction.target_min_distance,
        collision_expected=interaction.collision_expected,
    )
    timing_policy = InteractionTimingPolicy(
        interaction_id=anchor_plan.interaction.id,
        interaction_type=interaction.interaction_type,
        reference_actor_id=interaction.reference_actor_id,
        risk_actor_id=interaction.risk_actor_id,
        arrival_order=interaction.arrival_order,
        delta_t=interaction.delta_t,
        delta_t_range=(interaction.delta_t - 0.5, interaction.delta_t + 0.5),
        risk_window=(-1.0, 1.0),
        target_ttc=interaction.target_ttc,
        target_min_distance=interaction.target_min_distance,
        collision_expected=interaction.collision_expected,
        notes=["generic primitive composition timing policy"],
    )
    timed = build_timed_trajectory(
        scenario_type=plan.scenario_type,
        xy_path=xy_path,
        anchor_plan=anchor_plan,
        dt=dt,
        timing_policy=timing_policy,
    )
    if _should_calibrate_core_interaction(interaction.interaction_type):
        timed = _calibrate_interaction_start_time(
            timed,
            anchor_plan,
            interaction_point=xy_path.interaction_point,
            timing_policy=timing_policy,
        )
    if interaction.interaction_type == "rear_end_risk" and not interaction.collision_expected:
        timed = _stabilize_rear_end_near_miss(
            timed,
            interaction.reference_actor_id,
            interaction.risk_actor_id,
            target_gap=interaction.target_min_distance,
        )
    if interaction.interaction_type == "background_flow":
        timed = _schedule_background_flow_safely(timed)
    timed = _calibrate_additional_interaction_start_times(timed, plan.interactions[1:])
    timed, validation_report = _validate_generic_scenario(
        timed,
        map_info,
        anchor_plan,
        route_bindings,
        plan.interactions[1:],
    )

    composer_report = _build_composer_report(plan, route_bindings, conflict_point, conflict_source, validation_report)

    plan_path = write_json_model(plan, target_dir / "primitive_composition_plan.json")
    composer_report_path = write_json_data(composer_report, target_dir / "primitive_composer_report.json")
    style_report_path = write_json_data(primitive_style_report, target_dir / "primitive_style_report.json")
    anchor_path = write_json_model(anchor_plan, target_dir / "AnchorPlan.json")
    frenet_path = write_json_data(
        {
            "scenario_id": scenario_id,
            "map_id": map_info.map_id,
            "actors": [actor.model_dump(mode="json") for actor in frenet_paths],
        },
        target_dir / "FrenetPath.json",
    )
    xy_path_file = write_json_model(xy_path, target_dir / "XYPath.json")
    timing_policy_path = write_json_model(timing_policy, target_dir / "interaction_timing_policy.json")
    trajectory_path = write_json_model(timed, target_dir / "trajectory.json")
    validation_path = write_json_model(validation_report, target_dir / "validation_report.json")
    visualization_path = plot_semantic_scenario(map_info, xy_path, timed, anchor_plan, target_dir / "visualization.png")
    temporal_visualization_path = plot_temporal_scenario(map_info, xy_path, timed, anchor_plan, target_dir / "temporal_visualization.png")

    return PrimitiveComposerResult(
        scenario_id=scenario_id,
        output_dir=str(target_dir),
        primitive_composition_plan_path=str(plan_path),
        primitive_composer_report_path=str(composer_report_path),
        primitive_style_report_path=str(style_report_path),
        anchor_plan_path=str(anchor_path),
        frenet_path_path=str(frenet_path),
        xy_path_path=str(xy_path_file),
        interaction_timing_policy_path=str(timing_policy_path),
        trajectory_path=str(trajectory_path),
        validation_report_path=str(validation_path),
        visualization_path=str(visualization_path),
        temporal_visualization_path=str(temporal_visualization_path),
        composer_report=composer_report,
    )


def _bind_routes(
    map_info: MapInfo,
    retrieval_result: RetrievalResult,
    plan: PrimitiveCompositionPlan,
) -> dict[str, RouteTemplate]:
    used: set[str] = set()
    bindings: dict[str, RouteTemplate] = {}
    for actor in plan.actors:
        route = _select_route(actor.route_source, map_info, retrieval_result, used)
        bindings[actor.actor_id] = route
        used.add(route.name)

    # Dangerous actors own route resources first. Repair their direction and
    # conflict geometry before background traffic consumes alternative routes.
    _repair_core_interaction_route_bindings(map_info, retrieval_result, plan, bindings)
    _repair_opposite_intrusion_route_bindings(map_info, retrieval_result, plan, bindings)

    used = {route.name for route in bindings.values()}
    for background in plan.background_actors:
        if background.actor_id in bindings:
            continue
        route = _select_route(background.route_source, map_info, retrieval_result, used)
        bindings[background.actor_id] = route
        used.add(route.name)

    _repair_cut_in_route_bindings(map_info, retrieval_result, plan, bindings)
    return bindings


def _repair_cut_in_route_bindings(
    map_info: MapInfo,
    retrieval_result: RetrievalResult,
    plan: PrimitiveCompositionPlan,
    bindings: dict[str, RouteTemplate],
) -> None:
    for interaction in plan.interactions:
        if interaction.interaction_type not in {"cut_in_risk", "roundabout_merge_conflict"}:
            continue
        reference_route = bindings.get(interaction.reference_actor_id)
        if reference_route is None:
            continue
        if interaction.interaction_type == "roundabout_merge_conflict":
            adjacent_route = _roundabout_exit_cut_in_route(map_info, retrieval_result, reference_route)
        else:
            adjacent_route = _closest_straight_route_to(
                map_info=map_info,
                retrieval_result=retrieval_result,
                reference_route=reference_route,
                excluded_names={reference_route.name},
            )
        if adjacent_route is not None:
            bindings[interaction.risk_actor_id] = adjacent_route
        if interaction.interaction_type != "roundabout_merge_conflict" and map_info.road_type != "roundabout":
            _redistribute_background_straight_routes(map_info, retrieval_result, interaction, bindings)


def _roundabout_exit_cut_in_route(
    map_info: MapInfo,
    retrieval_result: RetrievalResult,
    reference_route: RouteTemplate,
) -> RouteTemplate | None:
    if not _route_is_roundabout_exit(reference_route):
        return _closest_straight_route_to(
            map_info,
            retrieval_result,
            reference_route,
            excluded_names={reference_route.name},
            prefer_same_corridor=True,
        )
    reference_ring_corridors = _roundabout_ring_corridors(reference_route)
    candidates = [
        route
        for route in _unique_routes([*(retrieval_result.route_candidates or []), *map_info.route_templates])
        if _route_is_roundabout_circulate(route)
        and reference_ring_corridors & _roundabout_ring_corridors(route)
        and not _route_has_missing_lanes(map_info, route)
    ]
    if not candidates:
        return None

    def lane_index(route: RouteTemplate) -> int:
        first_lane = route.lane_sequence[0]
        suffix = first_lane.rpartition("_")[2]
        return int(suffix) if suffix.isdigit() else 0

    ring_route = min(candidates, key=lambda route: (abs(lane_index(route) - 2), lane_index(route)))
    exit_lane = reference_route.lane_sequence[-1]
    return RouteTemplate(
        name=f"{ring_route.name}_cut_in_to_{reference_route.name}",
        maneuver="right_turn",
        lane_sequence=[*ring_route.lane_sequence, exit_lane],
        actor_role="risk_actor",
        relation="roundabout_exit_cut_in",
        tags=["roundabout", "cut_in", "exit"],
    )


def _closest_straight_route_to(
    map_info: MapInfo,
    retrieval_result: RetrievalResult,
    reference_route: RouteTemplate,
    excluded_names: set[str],
    prefer_same_corridor: bool = False,
) -> RouteTemplate | None:
    candidates = _unique_routes([*(retrieval_result.route_candidates or []), *map_info.route_templates])
    candidates = [
        route
        for route in candidates
        if route.maneuver == "straight" and route.name not in excluded_names and not _route_has_missing_lanes(map_info, route)
    ]
    reference_lanes = set(reference_route.lane_sequence)
    non_overlapping = [route for route in candidates if not reference_lanes & set(route.lane_sequence)]
    if non_overlapping:
        candidates = non_overlapping
    if not candidates:
        return None
    if prefer_same_corridor and map_info.road_type == "roundabout":
        reference_corridors = _roundabout_ring_corridors(reference_route)
        same_corridor = [
            route
            for route in candidates
            if reference_corridors & _roundabout_ring_corridors(route)
        ]
        if same_corridor:
            candidates = same_corridor
    reference_polyline = _route_polyline(map_info, reference_route)
    scored = [
        (route, _closest_route_midpoint(reference_polyline, _route_polyline(map_info, route))[1])
        for route in candidates
    ]
    near_miss_candidates = [item for item in scored if item[1] >= 1.0]
    return min(near_miss_candidates or scored, key=lambda item: item[1])[0]


def _redistribute_background_straight_routes(
    map_info: MapInfo,
    retrieval_result: RetrievalResult,
    interaction,
    bindings: dict[str, RouteTemplate],
) -> None:
    core_actor_ids = {interaction.reference_actor_id, interaction.risk_actor_id}
    background_actor_ids = sorted(actor_id for actor_id in bindings if actor_id not in core_actor_ids)
    if not background_actor_ids:
        return
    routes = [
        route
        for route in _unique_routes([*(retrieval_result.route_candidates or []), *map_info.route_templates])
        if route.maneuver == "straight" and not _route_has_missing_lanes(map_info, route)
    ]
    if not routes:
        return
    core_names = {
        bindings.get(interaction.reference_actor_id).name if bindings.get(interaction.reference_actor_id) else "",
        bindings.get(interaction.risk_actor_id).name if bindings.get(interaction.risk_actor_id) else "",
    }
    preferred = [route for route in routes if route.name not in core_names]
    ordered = [*preferred, *[route for route in routes if route.name not in {item.name for item in preferred}]]
    for index, actor_id in enumerate(background_actor_ids):
        bindings[actor_id] = ordered[index % len(ordered)]


def _route_corridor_signature(route: RouteTemplate) -> tuple[str, ...]:
    signature: list[str] = []
    for lane_id in route.lane_sequence:
        prefix, separator, suffix = lane_id.rpartition("_")
        signature.append(prefix if separator and suffix.isdigit() else lane_id)
    return tuple(signature)


def _is_pure_roundabout_ring_route(route: RouteTemplate) -> bool:
    return bool(route.lane_sequence) and all(lane_id.startswith("ring_") for lane_id in route.lane_sequence)


def _roundabout_ring_corridors(route: RouteTemplate) -> set[str]:
    return {
        prefix
        for lane_id in route.lane_sequence
        if lane_id.startswith("ring_")
        for prefix, separator, suffix in [lane_id.rpartition("_")]
        if separator and suffix.isdigit()
    }


def _repair_opposite_intrusion_route_bindings(
    map_info: MapInfo,
    retrieval_result: RetrievalResult,
    plan: PrimitiveCompositionPlan,
    bindings: dict[str, RouteTemplate],
) -> None:
    for interaction in plan.interactions:
        if interaction.interaction_type != "opposite_intrusion":
            continue
        best_pair = _closest_opposite_straight_pair(map_info, retrieval_result)
        if best_pair is None:
            continue
        reference_route, risk_route = best_pair
        bindings[interaction.reference_actor_id] = reference_route
        bindings[interaction.risk_actor_id] = risk_route


def _closest_opposite_straight_pair(
    map_info: MapInfo,
    retrieval_result: RetrievalResult,
) -> tuple[RouteTemplate, RouteTemplate] | None:
    routes = _unique_routes([*(retrieval_result.route_candidates or []), *map_info.route_templates])
    routes = [route for route in routes if route.maneuver == "straight" and not _route_has_missing_lanes(map_info, route)]
    best: tuple[RouteTemplate, RouteTemplate] | None = None
    best_distance = float("inf")
    for first in routes:
        for second in routes:
            if first.name == second.name:
                continue
            if _route_direction_group(first) == _route_direction_group(second):
                continue
            try:
                _midpoint, distance = _closest_route_midpoint(_route_polyline(map_info, first), _route_polyline(map_info, second))
            except ValueError:
                continue
            if distance < best_distance:
                best_distance = distance
                best = (first, second)
    return best


def _route_direction_group(route: RouteTemplate) -> str:
    if not route.lane_sequence:
        return ""
    lane_id = route.lane_sequence[0]
    if "_" in lane_id:
        return lane_id.split("_", 1)[0]
    return route.relation or route.actor_role or lane_id


def _repair_core_interaction_route_bindings(
    map_info: MapInfo,
    retrieval_result: RetrievalResult,
    plan: PrimitiveCompositionPlan,
    bindings: dict[str, RouteTemplate],
) -> None:
    actor_route_sources = {actor.actor_id: actor.route_source for actor in plan.actors}
    conflict_types = {
        "turn_vs_straight_collision",
        "left_turn_vs_straight_conflict",
        "left_turn_conflict",
        "right_turn_conflict",
        "crossing_conflict",
    }
    for interaction in plan.interactions:
        if interaction.interaction_type not in conflict_types:
            continue
        reference_route = bindings.get(interaction.reference_actor_id)
        risk_route = bindings.get(interaction.risk_actor_id)
        if reference_route is None or risk_route is None:
            continue
        if not _routes_share_start_approach(reference_route, risk_route) and _routes_have_close_interaction(map_info, reference_route, risk_route):
            continue
        replacement = _find_alternative_core_risk_route(
            map_info=map_info,
            retrieval_result=retrieval_result,
            reference_route=reference_route,
            current_route=risk_route,
            route_source=actor_route_sources.get(interaction.risk_actor_id, "retrieved_straight_route"),
            used_route_names={
                route.name
                for actor_id, route in bindings.items()
                if actor_id != interaction.risk_actor_id
            },
        )
        if replacement is None:
            raise ValueError(
                "Core intersection routes share the same start approach "
                f"{_route_start_approach(reference_route)!r}; no valid alternative route was found for "
                f"{interaction.risk_actor_id!r}."
            )
        bindings[interaction.risk_actor_id] = replacement


def _find_alternative_core_risk_route(
    map_info: MapInfo,
    retrieval_result: RetrievalResult,
    reference_route: RouteTemplate,
    current_route: RouteTemplate,
    route_source: str,
    used_route_names: set[str],
) -> RouteTemplate | None:
    ordered_candidates = _unique_routes([*(retrieval_result.route_candidates or []), *map_info.route_templates])
    for candidate in ordered_candidates:
        if candidate.name == current_route.name or candidate.name in used_route_names:
            continue
        if not _route_matches_source(route_source, candidate, map_info):
            continue
        if _routes_share_start_approach(reference_route, candidate):
            continue
        if _route_has_missing_lanes(map_info, candidate):
            continue
        if not _routes_have_close_interaction(map_info, reference_route, candidate):
            continue
        return candidate
    return None


def _unique_routes(routes: list[RouteTemplate]) -> list[RouteTemplate]:
    seen: set[str] = set()
    unique: list[RouteTemplate] = []
    for route in routes:
        if route.name in seen:
            continue
        seen.add(route.name)
        unique.append(route)
    return unique


def _route_matches_source(route_source: str, route: RouteTemplate, map_info: MapInfo) -> bool:
    if route_source == route.name:
        return True
    if route_source in {"retrieved_turn_route", "unused_turn_route"}:
        return route.maneuver in {"left_turn", "right_turn"}
    if route_source == "retrieved_left_turn_route":
        return route.maneuver == "left_turn"
    if route_source == "retrieved_right_turn_route":
        return route.maneuver == "right_turn"
    if route_source in {"retrieved_straight_route", "unused_straight_route"}:
        if route.maneuver == "straight":
            return True
        has_straight = any(candidate.maneuver == "straight" for candidate in map_info.route_templates)
        return map_info.road_type == "t_intersection" and not has_straight and route.maneuver in {"left_turn", "right_turn"}
    if route_source == "retrieved_opposite_route":
        return route.relation == "opposite_direction" or route.maneuver == "straight"
    if route_source == "retrieved_merge_route":
        return _route_uses_ramp(route)
    if route_source == "unused_merge_route":
        return _route_uses_ramp(route)
    if route_source == "retrieved_mainline_route":
        return route.maneuver == "straight" and not _route_uses_ramp(route)
    if route_source == "unused_roundabout_enter_route":
        return _route_is_roundabout_enter(route)
    if route_source == "unused_roundabout_exit_route":
        return _route_is_roundabout_exit(route)
    if route_source == "unused_roundabout_circulate_route":
        return _route_is_roundabout_circulate(route)
    if route_source.startswith("roundabout_exit_bearing:"):
        return _route_is_roundabout_exit(route)
    if route_source.startswith("roundabout_exit_follow_bearing:"):
        return _route_is_roundabout_exit(route)
    return False


def _routes_share_start_lane(first: RouteTemplate, second: RouteTemplate) -> bool:
    return bool(first.lane_sequence and second.lane_sequence and first.lane_sequence[0] == second.lane_sequence[0])


def _routes_share_start_approach(first: RouteTemplate, second: RouteTemplate) -> bool:
    first_approach = _route_start_approach(first)
    second_approach = _route_start_approach(second)
    return bool(first_approach and second_approach and first_approach == second_approach)


def _route_start_approach(route: RouteTemplate) -> str:
    if not route.lane_sequence:
        return ""
    lane_id = route.lane_sequence[0]
    parts = lane_id.split("_")
    if len(parts) >= 2 and parts[0] == "arm":
        return "_".join(parts[:2])
    return lane_id


def _route_has_missing_lanes(map_info: MapInfo, route: RouteTemplate) -> bool:
    lanes = map_info.lane_by_id()
    return any(lane_id not in lanes for lane_id in route.lane_sequence)


def _routes_have_close_interaction(map_info: MapInfo, first: RouteTemplate, second: RouteTemplate) -> bool:
    try:
        first_polyline = _route_polyline(map_info, first)
        second_polyline = _route_polyline(map_info, second)
        midpoint, distance = _closest_route_midpoint(first_polyline, second_polyline)
    except ValueError:
        return False
    if distance > 2.5:
        return False
    return _point_is_forward_on_route(midpoint, first_polyline) and _point_is_forward_on_route(midpoint, second_polyline)


def _point_is_forward_on_route(point: tuple[float, float], route_polyline: list[tuple[float, float]]) -> bool:
    route_length = compute_polyline_length(route_polyline)
    if route_length <= 0.0:
        return False
    s, _projection, _distance = project_point_to_polyline(point, route_polyline)
    min_progress = min(2.0, max(0.2, route_length * 0.05))
    return min_progress <= s <= route_length + 1e-3


def _select_route(
    route_source: str,
    map_info: MapInfo,
    retrieval_result: RetrievalResult,
    used: set[str],
) -> RouteTemplate:
    candidates = retrieval_result.route_candidates or map_info.route_templates

    def first_matching(maneuvers: set[str], prefer_unused: bool = False) -> RouteTemplate | None:
        pool = [route for route in candidates if route.maneuver in maneuvers]
        if prefer_unused:
            unused = [route for route in pool if route.name not in used]
            if unused:
                return unused[0]
            all_unused = [
                route
                for route in map_info.route_templates
                if route.maneuver in maneuvers and route.name not in used
            ]
            if all_unused:
                return all_unused[0]
        if not pool:
            pool = [route for route in map_info.route_templates if route.maneuver in maneuvers]
        if prefer_unused:
            unused = [route for route in pool if route.name not in used]
            if unused:
                return unused[0]
        return pool[0] if pool else None

    if route_source in {"retrieved_turn_route", "unused_turn_route"}:
        route = first_matching({"left_turn", "right_turn"}, prefer_unused=route_source.startswith("unused"))
    elif route_source == "retrieved_left_turn_route":
        route = first_matching({"left_turn"})
    elif route_source == "retrieved_right_turn_route":
        route = first_matching({"right_turn"})
    elif route_source in {"retrieved_straight_route", "unused_straight_route"}:
        route = first_matching({"straight"}, prefer_unused=route_source.startswith("unused"))
        if route is None and map_info.road_type == "t_intersection":
            route = first_matching({"left_turn", "right_turn"}, prefer_unused=True)
    elif route_source == "retrieved_opposite_route":
        route = _select_opposite_route(map_info, candidates, used)
    elif route_source in {"retrieved_merge_route", "unused_merge_route"}:
        route = _select_merge_route(map_info, candidates, used)
    elif route_source == "retrieved_mainline_route":
        route = _select_mainline_route(map_info, candidates, used)
    elif route_source == "unused_roundabout_enter_route":
        route = _select_roundabout_route(map_info, candidates, used, "enter")
    elif route_source == "unused_roundabout_exit_route":
        route = _select_roundabout_route(map_info, candidates, used, "exit")
    elif route_source == "unused_roundabout_circulate_route":
        route = _select_roundabout_route(map_info, candidates, used, "circulate")
    elif route_source.startswith("roundabout_exit_bearing:"):
        target_bearing = float(route_source.split(":", 1)[1])
        route = _select_roundabout_route(map_info, candidates, used, "exit", target_bearing=target_bearing)
    elif route_source.startswith("roundabout_exit_follow_bearing:"):
        target_bearing = float(route_source.split(":", 1)[1])
        route = _select_roundabout_route(
            map_info,
            candidates,
            used,
            "exit",
            target_bearing=target_bearing,
            allow_used=True,
        )
    else:
        route = next((item for item in map_info.route_templates if item.name == route_source), None)

    if route is None:
        raise ValueError(f"Could not bind route source {route_source!r}.")
    missing_lanes = [lane_id for lane_id in route.lane_sequence if lane_id not in map_info.lane_by_id()]
    if missing_lanes:
        raise ValueError(f"Route {route.name!r} references missing lanes: {missing_lanes}.")
    return route


def _select_merge_route(
    map_info: MapInfo,
    candidates: list[RouteTemplate],
    used: set[str],
) -> RouteTemplate | None:
    pools = [
        [route for route in candidates if _route_uses_ramp(route) and route.name not in used],
        [route for route in map_info.route_templates if _route_uses_ramp(route) and route.name not in used],
    ]
    for pool in pools:
        if pool:
            return pool[0]
    return None


def _select_mainline_route(
    map_info: MapInfo,
    candidates: list[RouteTemplate],
    used: set[str],
) -> RouteTemplate | None:
    pools = [
        [route for route in candidates if route.maneuver == "straight" and not _route_uses_ramp(route) and len(route.lane_sequence) > 1 and route.name not in used],
        [route for route in map_info.route_templates if route.maneuver == "straight" and not _route_uses_ramp(route) and len(route.lane_sequence) > 1 and route.name not in used],
        [route for route in candidates if route.maneuver == "straight" and not _route_uses_ramp(route) and route.name not in used],
        [route for route in map_info.route_templates if route.maneuver == "straight" and not _route_uses_ramp(route) and route.name not in used],
    ]
    for pool in pools:
        if pool:
            return pool[0]
    return None


def _route_uses_ramp(route: RouteTemplate) -> bool:
    return any("ramp" in lane_id.lower() for lane_id in route.lane_sequence)


def _route_is_roundabout_enter(route: RouteTemplate) -> bool:
    lanes = [lane_id.lower() for lane_id in route.lane_sequence]
    return bool(lanes and lanes[0].startswith("approach_") and any(lane.startswith("ring_") for lane in lanes[1:]))


def _route_is_roundabout_exit(route: RouteTemplate) -> bool:
    lanes = [lane_id.lower() for lane_id in route.lane_sequence]
    return bool(lanes and lanes[0].startswith("ring_") and any("to_approach" in lane for lane in lanes[1:]))


def _route_is_roundabout_circulate(route: RouteTemplate) -> bool:
    return bool(route.lane_sequence) and all(lane_id.lower().startswith("ring_") for lane_id in route.lane_sequence)


def _select_roundabout_route(
    map_info: MapInfo,
    candidates: list[RouteTemplate],
    used: set[str],
    behavior: str,
    target_bearing: float | None = None,
    allow_used: bool = False,
) -> RouteTemplate | None:
    predicates = {
        "enter": _route_is_roundabout_enter,
        "exit": _route_is_roundabout_exit,
        "circulate": _route_is_roundabout_circulate,
    }
    predicate = predicates[behavior]
    pool = [
        route
        for route in _unique_routes([*candidates, *map_info.route_templates])
        if predicate(route) and (allow_used or route.name not in used) and not _route_has_missing_lanes(map_info, route)
    ]
    if not pool:
        return None
    if target_bearing is not None:
        center = _roundabout_center(map_info)
        return min(pool, key=lambda route: _angular_difference(_route_endpoint_bearing(map_info, route, center), target_bearing))

    used_routes = [route for route in map_info.route_templates if route.name in used]
    if not used_routes:
        return pool[0]
    used_midpoints = [_route_midpoint(map_info, route) for route in used_routes]
    return max(
        pool,
        key=lambda route: min(point_distance(_route_midpoint(map_info, route), midpoint) for midpoint in used_midpoints),
    )


def _roundabout_center(map_info: MapInfo) -> tuple[float, float]:
    points = [point for lane in map_info.lanes if lane.lane_id.startswith("ring_") for point in lane.centerline]
    if not points:
        points = [point for lane in map_info.lanes for point in lane.centerline]
    return (
        sum(point[0] for point in points) / max(len(points), 1),
        sum(point[1] for point in points) / max(len(points), 1),
    )


def _route_endpoint_bearing(map_info: MapInfo, route: RouteTemplate, center: tuple[float, float]) -> float:
    polyline = _route_polyline(map_info, route)
    endpoint = polyline[-1]
    return math.degrees(math.atan2(endpoint[1] - center[1], endpoint[0] - center[0])) % 360.0


def _angular_difference(first: float, second: float) -> float:
    return abs((first - second + 180.0) % 360.0 - 180.0)


def _route_midpoint(map_info: MapInfo, route: RouteTemplate) -> tuple[float, float]:
    polyline = _route_polyline(map_info, route)
    return polyline[len(polyline) // 2]


def _select_opposite_route(
    map_info: MapInfo,
    candidates: list[RouteTemplate],
    used: set[str],
) -> RouteTemplate | None:
    pools = [
        [route for route in candidates if route.relation == "opposite_direction" and route.name not in used],
        [route for route in map_info.route_templates if route.relation == "opposite_direction" and route.name not in used],
        [route for route in candidates if route.maneuver == "straight" and route.name not in used],
        [route for route in map_info.route_templates if route.maneuver == "straight" and route.name not in used],
    ]
    for pool in pools:
        if pool:
            return pool[0]
    return None


def _expand_background_actor_plans(
    plan: PrimitiveCompositionPlan,
    route_bindings: dict[str, RouteTemplate],
) -> list[PrimitiveActorPlan]:
    actors = list(plan.actors)
    for background in plan.background_actors:
        if background.actor_id not in route_bindings:
            continue
        actors.append(
            PrimitiveActorPlan(
                actor_id=background.actor_id,
                role="background_vehicle",
                route_source=background.route_source,
                target_speed=background.target_speed,
                primitive_sequence=[
                    {
                        "primitive": background.behavior,
                        "phase": "background_route_follow",
                        "route_source": background.route_source,
                        "target": "background_flow",
                        "parameters": {},
                    }
                ],
                is_background=True,
            )
        )
    return actors


def _build_actor_frenet_path(
    map_info: MapInfo,
    actor_plan: PrimitiveActorPlan,
    route: RouteTemplate,
    interaction_point: tuple[float, float] | None = None,
    interaction_target_route: RouteTemplate | None = None,
) -> FrenetActorPath:
    route_segments = _route_segments(map_info, route)
    primitive = actor_plan.primitive_sequence[0].primitive if actor_plan.primitive_sequence else "route_follow"
    parameters = _primitive_parameters(actor_plan)
    style = _style_from_parameters(parameters)
    lane_width = float(parameters.get("lane_width", 3.5))
    vehicle_width = float(parameters.get("vehicle_width", 2.0))
    margin = float(parameters.get("margin", 0.3))
    if primitive == "turn_left":
        points = turn_left_points(actor_plan.actor_id, route_segments, spacing=0.7)
    elif primitive == "turn_right":
        points = turn_right_points(actor_plan.actor_id, route_segments, spacing=0.7)
    elif primitive == "roundabout_enter":
        points = roundabout_enter_points(actor_plan.actor_id, route_segments, spacing=0.7)
    elif primitive == "roundabout_circulate":
        points = roundabout_circulate_points(actor_plan.actor_id, route_segments, spacing=0.7)
    elif primitive == "roundabout_exit":
        points = roundabout_exit_points(actor_plan.actor_id, route_segments, spacing=0.7)
    elif primitive == "fast_approach":
        points = []
        for lane_id, s_start, s_end in route_segments:
            segment_points = fast_approach_points(
                actor_plan.actor_id,
                lane_id,
                s_start,
                s_end,
                spacing=0.8,
                target_s=_optional_float(parameters.get("target_s")) if len(route_segments) == 1 else None,
                target_l=_optional_float(parameters.get("target_l")),
                side_bias=float(parameters.get("side_bias", 0.0)),
                aggressiveness=_optional_float(parameters.get("aggressiveness")),
                style=style,
                lane_width=lane_width,
                vehicle_width=vehicle_width,
                margin=margin,
            )
            points.extend(segment_points if not points else segment_points[1:])
    elif primitive == "cut_in":
        points = _build_cut_in_frenet_points(
            map_info,
            actor_plan,
            route_segments,
            parameters,
            interaction_point=interaction_point,
            target_route=interaction_target_route,
        )
    elif primitive == "intrusion":
        points = _build_intrusion_frenet_points(map_info, actor_plan, route_segments, parameters)
    elif primitive == "merge":
        points = route_follow_points(actor_plan.actor_id, route_segments, phase="merge", spacing=0.8)
    else:
        phase = primitive if primitive in {"fast_approach", "lane_keep", "route_follow", "merge"} else "route_follow"
        points = route_follow_points(actor_plan.actor_id, route_segments, phase=phase, spacing=0.8)

    return FrenetActorPath(
        actor_id=actor_plan.actor_id,
        role=actor_plan.role,
        route_lanes=route.lane_sequence,
        target_speed=actor_plan.target_speed,
        points=points,
    )


def _build_cut_in_frenet_points(
    map_info: MapInfo,
    actor_plan: PrimitiveActorPlan,
    route_segments: list[tuple[str, float, float]],
    parameters: dict[str, Any],
    interaction_point: tuple[float, float] | None = None,
    target_route: RouteTemplate | None = None,
) -> list[FrenetPoint]:
    if not route_segments:
        return []
    if map_info.road_type == "roundabout":
        style = _style_from_parameters(parameters)
        points: list[FrenetPoint] = []
        for lane_id, route_start, route_end in route_segments:
            segment = fast_approach_points(
                actor_plan.actor_id,
                lane_id,
                route_start,
                route_end,
                spacing=0.8,
                side_bias=float(parameters.get("side_bias", 0.0)),
                aggressiveness=_optional_float(parameters.get("aggressiveness")),
                style=style,
                lane_width=float(parameters.get("lane_width", 3.5)),
                vehicle_width=float(parameters.get("vehicle_width", 2.0)),
                margin=float(parameters.get("margin", 0.3)),
            )
            segment = [point.model_copy(update={"phase": "cut_in"}) for point in segment]
            points.extend(segment if not points else segment[1:])
        return points
    lanes = map_info.lane_by_id()
    lane_id, route_start, route_end = route_segments[0]
    source_lane = lanes[lane_id]
    target_lane = _target_lane_for_cut_in(map_info, source_lane, target_route, interaction_point)
    route_length = max(route_end - route_start, 1e-6)
    if interaction_point is not None:
        interaction_s, _projection, _distance = project_point_to_polyline(interaction_point, source_lane.centerline)
        cut_end = max(route_start, min(route_end, interaction_s))
        cut_length = max(25.0, min(45.0, actor_plan.target_speed * 4.0))
        cut_start = max(route_start, cut_end - cut_length)
    else:
        cut_start = route_start + route_length * float(parameters.get("cut_in_start_ratio", 0.25))
        cut_end = route_start + route_length * float(parameters.get("cut_in_end_ratio", 0.7))
    points = route_follow_points(
        actor_plan.actor_id,
        [(lane_id, route_start, cut_start)],
        phase="fast_approach_before_cut_in",
        spacing=0.8,
    )
    lateral = cut_in_points(
        actor_plan.actor_id,
        source_lane,
        target_lane,
        cut_start,
        cut_end,
        spacing=0.75,
    )
    points.extend(lateral[1:])
    target_end = min(route_end, compute_polyline_length(target_lane.centerline))
    if target_end > cut_end:
        post = route_follow_points(
            actor_plan.actor_id,
            [(target_lane.lane_id, cut_end, target_end)],
            phase="post_cut_in",
            spacing=0.8,
        )
        points.extend(post[1:])
    return points


def _target_lane_for_cut_in(
    map_info: MapInfo,
    source_lane,
    target_route: RouteTemplate | None,
    interaction_point: tuple[float, float] | None,
):
    lanes = map_info.lane_by_id()
    if target_route is not None:
        candidates = [lanes[lane_id] for lane_id in target_route.lane_sequence if lane_id in lanes]
        if candidates:
            reference_point = interaction_point or source_lane.centerline[len(source_lane.centerline) // 2]
            return min(candidates, key=lambda lane: point_to_polyline_distance(reference_point, lane.centerline))
    return _nearest_other_lane(map_info, source_lane.lane_id)


def _build_intrusion_frenet_points(
    map_info: MapInfo,
    actor_plan: PrimitiveActorPlan,
    route_segments: list[tuple[str, float, float]],
    parameters: dict[str, Any],
) -> list[FrenetPoint]:
    if not route_segments:
        return []
    lanes = map_info.lane_by_id()
    lane_id, s_route_start, s_route_end = route_segments[0]
    from_lane = lanes[lane_id]
    toward_lane = _nearest_other_lane(map_info, lane_id)
    route_length = max(s_route_end - s_route_start, 1e-6)
    start_ratio = float(parameters.get("intrusion_start_ratio", 0.25))
    peak_ratio = float(parameters.get("intrusion_peak_ratio", 0.52))
    end_ratio = float(parameters.get("intrusion_end_ratio", 0.78))
    s_start = s_route_start + route_length * start_ratio
    s_peak = s_route_start + route_length * peak_ratio
    s_end = s_route_start + route_length * end_ratio
    points: list[FrenetPoint] = []
    if s_start > s_route_start:
        approach = route_follow_points(
            actor_plan.actor_id,
            [(lane_id, s_route_start, s_start)],
            phase="oncoming_approach",
            spacing=0.8,
        )
        points.extend(approach)
    intrusion = intrusion_points(
        actor_plan.actor_id,
        from_lane,
        toward_lane,
        s_start,
        s_peak,
        s_end,
        intrusion_ratio=float(parameters.get("intrusion_ratio", 0.55)),
        spacing=0.75,
    )
    points.extend(intrusion if not points else intrusion[1:])
    if s_end < s_route_end:
        recover = route_follow_points(
            actor_plan.actor_id,
            [(lane_id, s_end, s_route_end)],
            phase="post_intrusion_route_follow",
            spacing=0.8,
        )
        points.extend(recover[1:])
    return points


def _nearest_other_lane(map_info: MapInfo, lane_id: str):
    lanes = map_info.lane_by_id()
    source = lanes[lane_id]
    source_mid = source.centerline[len(source.centerline) // 2]
    candidates = [lane for candidate_id, lane in lanes.items() if candidate_id != lane_id and lane.centerline]
    if not candidates:
        return source
    return min(
        candidates,
        key=lambda lane: point_to_polyline_distance(source_mid, lane.centerline),
    )


def _primitive_parameters(actor_plan: PrimitiveActorPlan) -> dict[str, Any]:
    if not actor_plan.primitive_sequence:
        return {}
    return dict(actor_plan.primitive_sequence[0].parameters or {})


def _optional_float(value: Any) -> float | None:
    if value is None or value == "":
        return None
    return float(value)


def _style_from_parameters(parameters: dict[str, Any]) -> PrimitiveStyleConfig | None:
    style_value = parameters.get("style")
    seed = parameters.get("seed")
    if isinstance(style_value, str):
        return get_default_style(style_value, seed=int(seed) if seed is not None else None)
    if isinstance(style_value, dict):
        driver_style = str(style_value.get("driver_style", parameters.get("driver_style", "normal")))
        base = get_default_style(
            driver_style,
            seed=int(style_value.get("seed", seed)) if style_value.get("seed", seed) is not None else None,
        )
        data = {**base.to_dict(), **style_value}
        return PrimitiveStyleConfig(**data)
    if parameters.get("driver_style"):
        return get_default_style(str(parameters["driver_style"]), seed=int(seed) if seed is not None else None)
    return None


def _build_primitive_style_report(
    scenario_id: str,
    map_id: str,
    actor_plans: list[PrimitiveActorPlan],
    frenet_paths: list[FrenetActorPath],
) -> dict[str, Any]:
    plan_by_actor = {actor.actor_id: actor for actor in actor_plans}
    actors = []
    for actor_path in frenet_paths:
        actor_plan = plan_by_actor.get(actor_path.actor_id)
        primitive = "route_follow"
        parameters: dict[str, Any] = {}
        if actor_plan is not None and actor_plan.primitive_sequence:
            primitive = actor_plan.primitive_sequence[0].primitive
            parameters = _primitive_parameters(actor_plan)
        style = _style_from_parameters(parameters)
        lane_width = float(parameters.get("lane_width", 3.5))
        vehicle_width = float(parameters.get("vehicle_width", 2.0))
        margin = float(parameters.get("margin", 0.3))
        limit = max(0.0, lane_width / 2.0 - vehicle_width / 2.0 - margin)
        max_lateral_offset = max((abs(point.l) for point in actor_path.points), default=0.0)
        has_interaction_offset = any(
            key in parameters
            for key in ("target_l", "side_bias", "target_lane_side_bias")
        )
        actors.append(
            style_report_entry(
                actor_id=actor_path.actor_id,
                primitive=primitive,
                points=actor_path.points,
                style=style,
                profile_type=parameters.get("profile_type"),
                lane_width=lane_width,
                vehicle_width=vehicle_width,
                margin=margin,
                clamped=bool((style is not None or has_interaction_offset) and limit > 0.0 and max_lateral_offset >= limit),
            )
        )
    return {
        "scenario_id": scenario_id,
        "map_id": map_id,
        "actors": actors,
    }


def _route_segments(map_info: MapInfo, route: RouteTemplate) -> list[tuple[str, float, float]]:
    lanes = map_info.lane_by_id()
    return [
        (lane_id, 0.0, compute_polyline_length(lanes[lane_id].centerline))
        for lane_id in route.lane_sequence
        if lane_id in lanes
    ]


def _choose_conflict_point(
    map_info: MapInfo,
    reference_route: RouteTemplate,
    risk_route: RouteTemplate,
    retrieval_conflict_points: list[tuple[float, float]],
) -> tuple[tuple[float, float], str]:
    reference_polyline = _route_polyline(map_info, reference_route)
    risk_polyline = _route_polyline(map_info, risk_route)
    for index, point in enumerate(retrieval_conflict_points):
        ref_dist = point_to_polyline_distance(point, reference_polyline)
        risk_dist = point_to_polyline_distance(point, risk_polyline)
        if max(ref_dist, risk_dist) <= 2.5:
            return (round(point[0], 3), round(point[1], 3)), f"retrieval_conflict_point_{index}"
    midpoint, distance = _closest_route_midpoint(reference_polyline, risk_polyline)
    return midpoint, f"route_closest_point_fallback(distance={distance:.3f})"


def _route_polyline(map_info: MapInfo, route: RouteTemplate) -> list[tuple[float, float]]:
    lanes = map_info.lane_by_id()
    points: list[tuple[float, float]] = []
    for lane_id in route.lane_sequence:
        lane_points = lanes[lane_id].centerline
        points.extend(lane_points if not points else lane_points[1:])
    if len(points) < 2:
        raise ValueError(f"Route {route.name!r} does not contain enough centerline points.")
    return points


def _closest_route_midpoint(
    reference_polyline: list[tuple[float, float]],
    risk_polyline: list[tuple[float, float]],
) -> tuple[tuple[float, float], float]:
    reference_points = resample_polyline_by_spacing(reference_polyline, 0.5)
    risk_points = resample_polyline_by_spacing(risk_polyline, 0.5)
    best_ref = reference_points[0]
    best_risk = risk_points[0]
    best_distance = float("inf")
    for ref_point in reference_points:
        for risk_point in risk_points:
            distance = point_distance(ref_point, risk_point)
            if distance < best_distance:
                best_distance = distance
                best_ref = ref_point
                best_risk = risk_point
    midpoint = ((best_ref[0] + best_risk[0]) / 2.0, (best_ref[1] + best_risk[1]) / 2.0)
    return (round(midpoint[0], 3), round(midpoint[1], 3)), best_distance


def _build_anchor_plan(
    scenario_id: str,
    map_info: MapInfo,
    frenet_paths: list[FrenetActorPath],
    route_bindings: dict[str, RouteTemplate],
    conflict_point: tuple[float, float],
    interaction_type: str,
    reference_actor_id: str,
    risk_actor_id: str,
    target_ttc: float,
    target_min_distance: float,
    collision_expected: bool,
) -> AnchorPlan:
    lanes = map_info.lane_by_id()
    anchors: dict[str, list[Anchor]] = {}
    for actor_path in frenet_paths:
        first = actor_path.points[0]
        last = actor_path.points[-1]
        anchors[actor_path.actor_id] = [
            Anchor(
                actor_id=actor_path.actor_id,
                name="start",
                lane_id=first.lane_id,
                s=first.s,
                l=first.l,
                phase=first.phase,
            ),
            Anchor(
                actor_id=actor_path.actor_id,
                name="end",
                lane_id=last.lane_id,
                s=last.s,
                l=last.l,
                phase=last.phase,
            ),
        ]

    reference_route = route_bindings[reference_actor_id]
    risk_route = route_bindings[risk_actor_id]
    reference_projection = _nearest_route_projection(map_info, reference_route, conflict_point)
    risk_projection = _nearest_route_projection(map_info, risk_route, conflict_point)
    ref_lane, ref_s, ref_l, _ref_dist = reference_projection
    risk_lane, risk_s, _risk_l, _risk_dist = risk_projection
    anchors.setdefault(reference_actor_id, []).append(
        Anchor(
            actor_id=reference_actor_id,
            name="interaction",
            lane_id=ref_lane,
            s=ref_s,
            l=ref_l,
            phase="interaction",
        )
    )
    anchors.setdefault(risk_actor_id, []).append(
        Anchor(
            actor_id=risk_actor_id,
            name="interaction",
            lane_id=risk_lane,
            s=risk_s,
            l=0.0,
            phase="interaction",
        )
    )
    interaction = InteractionPlan(
        id="interaction_1",
        type=_canonical_interaction_type(interaction_type),
        ego_actor_id=reference_actor_id,
        target_actor_id=risk_actor_id,
        ego_lane_id=ref_lane,
        target_lane_id=risk_lane,
        s=ref_s,
        l=ref_l,
        target_ttc=target_ttc,
        target_min_distance=target_min_distance,
        collision_expected=collision_expected,
    )
    return AnchorPlan(
        scenario_id=scenario_id,
        map_id=map_info.map_id,
        anchors=anchors,
        interaction=interaction,
        derived_parameters={
            "route_bindings": {actor_id: route.name for actor_id, route in route_bindings.items()},
            "conflict_point": conflict_point,
        },
    )


def _nearest_route_projection(
    map_info: MapInfo,
    route: RouteTemplate,
    point: tuple[float, float],
) -> tuple[str, float, float, float]:
    lanes = map_info.lane_by_id()
    best: tuple[str, float, float, float] | None = None
    for lane_id in route.lane_sequence:
        lane = lanes[lane_id]
        s, _projection, distance = project_point_to_polyline(point, lane.centerline)
        l = signed_lateral_offset(lane.centerline, point, s)
        candidate = (lane_id, s, l, distance)
        if best is None or distance < best[3]:
            best = candidate
    if best is None:
        raise ValueError(f"Route {route.name!r} has no projectable lanes.")
    return best


def _convert_frenet_paths_to_xy(
    scenario_id: str,
    map_info: MapInfo,
    frenet_paths: list[FrenetActorPath],
    interaction_point: tuple[float, float],
) -> XYPath:
    actors: list[XYActorPath] = []
    for actor_path in frenet_paths:
        xy_points = _convert_actor_frenet_to_xy(map_info, actor_path)
        actors.append(
            XYActorPath(
                actor_id=actor_path.actor_id,
                role=actor_path.role,
                route_lanes=actor_path.route_lanes,
                target_speed=actor_path.target_speed,
                points=xy_points,
                control_points=_sample_control_points(xy_points),
            )
        )

    return XYPath(
        scenario_id=scenario_id,
        map_id=map_info.map_id,
        actors=actors,
        interaction_point=(round(interaction_point[0], 3), round(interaction_point[1], 3)),
    )


def _convert_actor_frenet_to_xy(map_info: MapInfo, actor_path: FrenetActorPath) -> list[XYPoint]:
    lanes = map_info.lane_by_id()
    samples: list[dict[str, Any]] = []
    for point in actor_path.points:
        xy, yaw = frenet_to_cartesian(lanes[point.lane_id].centerline, point.s, point.l)
        samples.append(
            {
                "x": xy[0],
                "y": xy[1],
                "yaw": yaw,
                "s": point.s,
                "l": point.l,
                "lane_id": point.lane_id,
                "phase": point.phase,
            }
        )

    expanded: list[dict[str, Any]] = []
    for first, second in zip(samples, samples[1:]):
        expanded.append(first)
        distance = point_distance((first["x"], first["y"]), (second["x"], second["y"]))
        if first["lane_id"] != second["lane_id"] and distance > 1.5:
            steps = max(4, min(18, int(math.ceil(distance / 0.8))))
            expanded.extend(_hermite_connector_samples(first, second, steps))
    if samples:
        expanded.append(samples[-1])

    raw_points = [(sample["x"], sample["y"]) for sample in expanded]
    curvatures = compute_curvatures(raw_points)
    return [
        XYPoint(
            x=round(sample["x"], 3),
            y=round(sample["y"], 3),
            yaw=round(sample["yaw"], 6),
            curvature=round(curvature, 6),
            s=round(sample["s"], 3),
            l=round(sample["l"], 3),
            lane_id=sample["lane_id"],
            phase=sample["phase"],
        )
        for sample, curvature in zip(expanded, curvatures)
    ]


def _hermite_connector_samples(first: dict[str, Any], second: dict[str, Any], steps: int) -> list[dict[str, Any]]:
    p0 = (float(first["x"]), float(first["y"]))
    p1 = (float(second["x"]), float(second["y"]))
    distance = max(point_distance(p0, p1), 1e-6)
    tangent_length = min(distance * 1.05, 16.0)
    m0 = (math.cos(float(first["yaw"])) * tangent_length, math.sin(float(first["yaw"])) * tangent_length)
    m1 = (math.cos(float(second["yaw"])) * tangent_length, math.sin(float(second["yaw"])) * tangent_length)
    samples: list[dict[str, Any]] = []
    for index in range(1, steps):
        t = index / steps
        h00 = 2 * t**3 - 3 * t**2 + 1
        h10 = t**3 - 2 * t**2 + t
        h01 = -2 * t**3 + 3 * t**2
        h11 = t**3 - t**2
        x = h00 * p0[0] + h10 * m0[0] + h01 * p1[0] + h11 * m1[0]
        y = h00 * p0[1] + h10 * m0[1] + h01 * p1[1] + h11 * m1[1]
        dx = (6 * t**2 - 6 * t) * p0[0] + (3 * t**2 - 4 * t + 1) * m0[0] + (-6 * t**2 + 6 * t) * p1[0] + (3 * t**2 - 2 * t) * m1[0]
        dy = (6 * t**2 - 6 * t) * p0[1] + (3 * t**2 - 4 * t + 1) * m0[1] + (-6 * t**2 + 6 * t) * p1[1] + (3 * t**2 - 2 * t) * m1[1]
        samples.append(
            {
                "x": x,
                "y": y,
                "yaw": math.atan2(dy, dx),
                "s": float(first["s"]) + (float(second["s"]) - float(first["s"])) * t,
                "l": float(first["l"]) + (float(second["l"]) - float(first["l"])) * t,
                "lane_id": second["lane_id"],
                "phase": f"{first['phase']}_connector",
            }
        )
    return samples


def _sample_control_points(points: list[XYPoint]) -> list[tuple[float, float]]:
    if len(points) <= 6:
        return [(point.x, point.y) for point in points]
    indices = sorted({0, len(points) // 4, len(points) // 2, 3 * len(points) // 4, len(points) - 1})
    return [(points[index].x, points[index].y) for index in indices]


def _validate_generic_scenario(
    timed: TimedTrajectory,
    map_info: MapInfo,
    anchor_plan: AnchorPlan,
    route_bindings: dict[str, RouteTemplate],
    additional_interactions: list[InteractionSpec] | None = None,
) -> tuple[TimedTrajectory, ValidationReport]:
    max_curvature_threshold, max_lateral_acc_threshold = _generic_geometry_thresholds(map_info)
    geometry = validate_geometry(
        timed,
        map_info,
        lane_tolerance=1.3,
        max_curvature_threshold=max_curvature_threshold,
        max_lateral_acc_threshold=max_lateral_acc_threshold,
    )
    route_corridor = _validate_route_corridor(timed, map_info, route_bindings, tolerance=3.5)
    geometry["lane_constraint_pass"] = route_corridor["route_corridor_pass"]
    geometry["lane_departure_samples"] = route_corridor["route_departure_samples"]
    geometry["passed"] = bool(
        route_corridor["route_corridor_pass"]
        and float(geometry["max_curvature"]) <= float(geometry["max_curvature_threshold"])
        and float(geometry["max_lateral_acc"]) <= float(geometry["max_lateral_acc_threshold"])
    )
    ego = get_actor(timed, anchor_plan.interaction.ego_actor_id)
    attack = get_actor(timed, anchor_plan.interaction.target_actor_id)
    if anchor_plan.interaction.type == "background_flow":
        min_distance, actual_ttc = _background_pair_metrics(timed)
    else:
        min_distance = compute_min_distance(ego, attack, timed.dt)
        actual_ttc = estimate_ttc(ego, attack, timed.dt, anchor_plan.interaction.target_min_distance)
    collision = min_distance is not None and min_distance < 1.0
    if anchor_plan.interaction.type == "background_flow":
        risk_passed = min_distance is not None and not collision
    elif anchor_plan.interaction.collision_expected:
        risk_passed = collision or (min_distance is not None and min_distance <= anchor_plan.interaction.target_min_distance + 0.6)
    else:
        risk_passed = (
            min_distance is not None
            and min_distance <= anchor_plan.interaction.target_min_distance + 1.5
            and not collision
        )
    risk = {
        "passed": bool(risk_passed),
        "target_ttc": anchor_plan.interaction.target_ttc,
        "actual_min_ttc": actual_ttc,
        "target_min_distance": anchor_plan.interaction.target_min_distance,
        "min_distance": round(min_distance, 3) if min_distance is not None else None,
        "collision": collision,
        "collision_expected": anchor_plan.interaction.collision_expected,
    }
    auxiliary_risk = _validate_additional_interactions(timed, additional_interactions or [])
    risk["auxiliary_interactions"] = auxiliary_risk
    auxiliary_passed = all(item["passed"] for item in auxiliary_risk)
    risk["passed"] = bool(risk["passed"] and auxiliary_passed)
    behavior = {
        "passed": True,
        "reference_actor": anchor_plan.interaction.ego_actor_id,
        "risk_actor": anchor_plan.interaction.target_actor_id,
        "interaction_type": anchor_plan.interaction.type,
    }
    suggestions = []
    if not geometry["lane_constraint_pass"]:
        suggestions.append("choose routes with continuous drivable corridor or reduce route span")
    if not risk["passed"]:
        suggestions.append("adjust interaction delta_t, risk actor speed, or choose a closer conflict point")
    passed = bool(geometry["passed"] and behavior["passed"] and risk["passed"])
    timed.risk_metrics = {
        "target_ttc": anchor_plan.interaction.target_ttc,
        "actual_min_ttc": risk["actual_min_ttc"],
        "target_min_distance": anchor_plan.interaction.target_min_distance,
        "min_distance": risk["min_distance"],
        "collision": risk["collision"],
        "auxiliary_interactions": auxiliary_risk,
        "lane_departure": not geometry["lane_constraint_pass"],
        "max_curvature": geometry["max_curvature"],
        "max_lateral_acc": geometry["max_lateral_acc"],
        "timing_policy": timed.risk_metrics.get("timing_policy", {}),
    }
    return timed, ValidationReport(
        scenario_id=timed.scenario_id,
        passed=passed,
        geometry=geometry,
        behavior=behavior,
        risk=risk,
        repair_suggestions=suggestions,
    )


def _generic_geometry_thresholds(map_info: MapInfo) -> tuple[float, float]:
    if map_info.road_type == "roundabout":
        return 2.0, 80.0
    return 0.45, 12.0


def _should_calibrate_core_interaction(interaction_type: str) -> bool:
    return interaction_type != "background_flow"


def _xy_actor(xy_path: XYPath, actor_id: str) -> XYActorPath:
    for actor in xy_path.actors:
        if actor.actor_id == actor_id:
            return actor
    raise ValueError(f"Actor {actor_id!r} is missing from XYPath.")


def _refine_path_interaction_point(
    reference: XYActorPath,
    risk_actor: XYActorPath,
    original: tuple[float, float],
    distance_tolerance: float = 0.05,
) -> tuple[float, float]:
    """Move a retrieved conflict point onto the closest executable path crossing."""

    pairs = [
        (
            point_distance((reference_point.x, reference_point.y), (risk_point.x, risk_point.y)),
            reference_point,
            risk_point,
        )
        for reference_point in reference.points
        for risk_point in risk_actor.points
    ]
    if not pairs:
        return original
    minimum = min(item[0] for item in pairs)
    candidates = [item for item in pairs if item[0] <= minimum + distance_tolerance]
    _distance, reference_point, risk_point = min(
        candidates,
        key=lambda item: point_distance(
            (
                (item[1].x + item[2].x) * 0.5,
                (item[1].y + item[2].y) * 0.5,
            ),
            original,
        ),
    )
    return (
        round((reference_point.x + risk_point.x) * 0.5, 6),
        round((reference_point.y + risk_point.y) * 0.5, 6),
    )


def _rear_end_interaction_point(
    reference: XYActorPath,
    route_fraction: float = 0.35,
) -> tuple[float, float]:
    """Choose an interior route point where a rear vehicle can semantically catch the leader."""

    if not reference.points:
        raise ValueError("Rear-end interaction requires a non-empty reference path.")
    index = int(round((len(reference.points) - 1) * min(max(route_fraction, 0.0), 1.0)))
    point = reference.points[index]
    return (round(point.x, 6), round(point.y, 6))


def _calibrate_interaction_start_time(
    timed: TimedTrajectory,
    anchor_plan: AnchorPlan,
    interaction_point: tuple[float, float] | None = None,
    timing_policy: InteractionTimingPolicy | None = None,
    search_window: float = 4.0,
    step: float = 0.1,
) -> TimedTrajectory:
    return _calibrate_actor_pair_start_time(
        timed,
        reference_id=anchor_plan.interaction.ego_actor_id,
        risk_id=anchor_plan.interaction.target_actor_id,
        target_min_distance=anchor_plan.interaction.target_min_distance,
        collision_expected=anchor_plan.interaction.collision_expected,
        interaction_point=interaction_point,
        timing_policy=timing_policy,
        search_window=search_window,
        step=step,
    )


def _calibrate_additional_interaction_start_times(
    timed: TimedTrajectory,
    interactions: list[InteractionSpec],
) -> TimedTrajectory:
    result = timed
    for interaction in interactions:
        result = _calibrate_actor_pair_start_time(
            result,
            reference_id=interaction.reference_actor_id,
            risk_id=interaction.risk_actor_id,
            target_min_distance=interaction.target_min_distance,
            collision_expected=interaction.collision_expected,
        )
    return result


def _calibrate_actor_pair_start_time(
    timed: TimedTrajectory,
    reference_id: str,
    risk_id: str,
    target_min_distance: float,
    collision_expected: bool,
    interaction_point: tuple[float, float] | None = None,
    timing_policy: InteractionTimingPolicy | None = None,
    search_window: float = 4.0,
    step: float = 0.1,
) -> TimedTrajectory:
    reference = get_actor(timed, reference_id)
    risk_actor = get_actor(timed, risk_id)
    best = timed
    best_score: tuple[bool, bool, float, float] = (True, True, float("inf"), float("inf"))
    steps = int(round((search_window * 2.0) / step)) + 1
    for index in range(steps):
        offset = -search_window + index * step
        candidate = timed.model_copy(deep=True)
        _shift_actor_start_time(candidate, risk_id, risk_actor.start_time + offset)
        _normalize_timeline(candidate)
        candidate_reference = get_actor(candidate, reference_id)
        candidate_risk = get_actor(candidate, risk_id)
        min_distance = compute_min_distance(candidate_reference, candidate_risk, candidate.dt)
        if min_distance is None:
            continue
        semantic_violation = _semantic_timing_violation(
            candidate_reference,
            candidate_risk,
            interaction_point,
            timing_policy,
        )
        candidate_collision = min_distance < 1.0
        collision_mismatch = candidate_collision != collision_expected
        if collision_expected:
            risk_score = min_distance
        else:
            safe_target_distance = max(target_min_distance, 1.0)
            risk_score = abs(min_distance - safe_target_distance)
        score = (collision_mismatch, semantic_violation > 1e-6, semantic_violation, risk_score)
        if score < best_score:
            best_score = score
            best = candidate
    return best


def _semantic_timing_violation(
    reference: TimedActorTrajectory,
    risk_actor: TimedActorTrajectory,
    interaction_point: tuple[float, float] | None,
    timing_policy: InteractionTimingPolicy | None,
) -> float:
    if interaction_point is None or timing_policy is None:
        return 0.0
    reference_arrival = _timed_arrival_at_point(reference, interaction_point)
    risk_arrival = _timed_arrival_at_point(risk_actor, interaction_point)
    if reference_arrival is None or risk_arrival is None:
        return float("inf")
    delta = risk_arrival - reference_arrival
    lower, upper = timing_policy.delta_t_range
    range_violation = max(lower - delta, 0.0, delta - upper)
    order_violation = 0.0
    if timing_policy.arrival_order == "risk_before_reference":
        order_violation = max(delta, 0.0)
    elif timing_policy.arrival_order == "risk_after_reference":
        order_violation = max(-delta, 0.0)
    elif timing_policy.arrival_order == "near_simultaneous":
        order_violation = max(abs(delta) - max(abs(lower), abs(upper)), 0.0)
    return round(range_violation + order_violation, 6)


def _timed_arrival_at_point(
    actor: TimedActorTrajectory,
    point: tuple[float, float],
) -> float | None:
    if not actor.trajectory:
        return None
    nearest = min(
        actor.trajectory,
        key=lambda item: point_distance((item.x, item.y), point),
    )
    return nearest.t


def _stabilize_rear_end_near_miss(
    timed: TimedTrajectory,
    reference_id: str,
    risk_id: str,
    target_gap: float,
) -> TimedTrajectory:
    """Match the lead vehicle after a non-collision rear-end approach reaches its target gap."""

    result = timed.model_copy(deep=True)
    reference = get_actor(result, reference_id)
    risk_actor = get_actor(result, risk_id)
    transition_index: int | None = None
    for index, risk_point in enumerate(risk_actor.trajectory):
        reference_point = _sample_timed_actor(reference, risk_point.t)
        if reference_point is None:
            continue
        if point_distance((reference_point.x, reference_point.y), (risk_point.x, risk_point.y)) <= target_gap:
            transition_index = index
            break
    if transition_index is None:
        return result
    reference_speed = max(reference.trajectory[0].v if reference.trajectory else 0.1, 0.1)
    lag = target_gap / reference_speed
    for risk_point in risk_actor.trajectory[transition_index:]:
        matched = _sample_timed_actor(reference, risk_point.t - lag)
        if matched is None:
            continue
        risk_point.x = matched.x
        risk_point.y = matched.y
        risk_point.yaw = matched.yaw
        risk_point.curvature = matched.curvature
        risk_point.v = matched.v
    return result


def _schedule_background_flow_safely(
    timed: TimedTrajectory,
    minimum_separation: float = 2.0,
    delay_step: float = 0.5,
    max_extra_delay: float = 60.0,
) -> TimedTrajectory:
    """Greedily stagger background actors until every scheduled pair is separated."""

    result = timed.model_copy(deep=True)
    scheduled: list[TimedActorTrajectory] = []
    for actor in result.actors:
        original_start = actor.start_time
        steps = int(round(max_extra_delay / delay_step)) + 1
        for index in range(steps):
            _shift_actor_start_time(result, actor.actor_id, original_start + index * delay_step)
            distances = [compute_min_distance(other, actor, result.dt) for other in scheduled]
            if all(distance is None or distance >= minimum_separation for distance in distances):
                break
        scheduled.append(actor)
    return result


def _background_pair_metrics(timed: TimedTrajectory) -> tuple[float | None, float | None]:
    distances: list[float] = []
    ttc_values: list[float] = []
    for index, first in enumerate(timed.actors):
        for second in timed.actors[index + 1 :]:
            distance = compute_min_distance(first, second, timed.dt)
            if distance is not None:
                distances.append(distance)
            ttc = estimate_ttc(first, second, timed.dt, 2.0)
            if ttc is not None:
                ttc_values.append(ttc)
    return (min(distances) if distances else None, min(ttc_values) if ttc_values else None)


def _sample_timed_actor(actor: TimedActorTrajectory, time: float) -> TrajectoryPoint | None:
    points = actor.trajectory
    if not points or time < points[0].t or time > points[-1].t:
        return None
    for first, second in zip(points, points[1:]):
        if first.t <= time <= second.t:
            duration = second.t - first.t
            ratio = 0.0 if duration <= 0.0 else (time - first.t) / duration
            return TrajectoryPoint(
                t=round(time, 6),
                x=first.x + (second.x - first.x) * ratio,
                y=first.y + (second.y - first.y) * ratio,
                yaw=first.yaw + (second.yaw - first.yaw) * ratio,
                v=first.v + (second.v - first.v) * ratio,
                curvature=first.curvature + (second.curvature - first.curvature) * ratio,
            )
    return points[-1].model_copy()


def _validate_additional_interactions(
    timed: TimedTrajectory,
    interactions: list[InteractionSpec],
) -> list[dict[str, Any]]:
    reports: list[dict[str, Any]] = []
    for interaction in interactions:
        reference = get_actor(timed, interaction.reference_actor_id)
        risk_actor = get_actor(timed, interaction.risk_actor_id)
        min_distance = compute_min_distance(reference, risk_actor, timed.dt)
        actual_ttc = estimate_ttc(reference, risk_actor, timed.dt, interaction.target_min_distance)
        collision = min_distance is not None and min_distance < 1.0
        if interaction.collision_expected:
            passed = collision or (
                min_distance is not None and min_distance <= interaction.target_min_distance + 0.6
            )
        else:
            passed = min_distance is not None and min_distance <= interaction.target_min_distance + 1.5 and not collision
        reports.append(
            {
                "interaction_id": interaction.interaction_id,
                "reference_actor": interaction.reference_actor_id,
                "risk_actor": interaction.risk_actor_id,
                "passed": bool(passed),
                "target_ttc": interaction.target_ttc,
                "actual_min_ttc": actual_ttc,
                "target_min_distance": interaction.target_min_distance,
                "min_distance": round(min_distance, 3) if min_distance is not None else None,
                "collision": collision,
                "collision_expected": interaction.collision_expected,
            }
        )
    return reports


def _shift_actor_start_time(timed: TimedTrajectory, actor_id: str, new_start_time: float) -> None:
    actor = get_actor(timed, actor_id)
    delta = new_start_time - actor.start_time
    actor.start_time = round(new_start_time, 3)
    for point in actor.trajectory:
        point.t = round(point.t + delta, 3)


def _normalize_timeline(timed: TimedTrajectory) -> None:
    min_start = min((actor.start_time for actor in timed.actors), default=0.0)
    if min_start >= 0.0:
        return
    shift = -min_start
    for actor in timed.actors:
        actor.start_time = round(actor.start_time + shift, 3)
        for point in actor.trajectory:
            point.t = round(point.t + shift, 3)


def _validate_route_corridor(
    timed: TimedTrajectory,
    map_info: MapInfo,
    route_bindings: dict[str, RouteTemplate],
    tolerance: float,
) -> dict[str, Any]:
    departures: list[dict[str, Any]] = []
    route_polylines = {
        actor_id: _route_polyline(map_info, route)
        for actor_id, route in route_bindings.items()
    }
    for actor in timed.actors:
        route = route_polylines.get(actor.actor_id)
        if route is None:
            continue
        for point in actor.trajectory:
            distance = point_to_polyline_distance((point.x, point.y), route)
            if distance > tolerance:
                departures.append(
                    {
                        "actor_id": actor.actor_id,
                        "t": point.t,
                        "x": point.x,
                        "y": point.y,
                        "distance_to_route": round(distance, 3),
                    }
                )
                if len(departures) >= 8:
                    return {"route_corridor_pass": False, "route_departure_samples": departures}
    return {"route_corridor_pass": not departures, "route_departure_samples": departures}


def _build_composer_report(
    plan: PrimitiveCompositionPlan,
    route_bindings: dict[str, RouteTemplate],
    conflict_point: tuple[float, float],
    conflict_point_source: str,
    validation_report: ValidationReport,
) -> dict[str, Any]:
    return {
        "scenario_type": plan.scenario_type,
        "route_bindings": {actor_id: route.model_dump(mode="json") for actor_id, route in route_bindings.items()},
        "conflict_point": conflict_point,
        "conflict_point_source": conflict_point_source,
        "required_primitives": plan.required_primitives,
        "validation_passed": validation_report.passed,
        "risk": validation_report.risk,
        "repair_suggestions": validation_report.repair_suggestions,
    }


def _canonical_interaction_type(interaction_type: str) -> str:
    if interaction_type in {"turn_vs_straight_collision", "right_turn_conflict", "crossing_conflict"}:
        return "left_turn_conflict"
    return interaction_type
