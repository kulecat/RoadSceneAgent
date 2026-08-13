"""Retrieve executable skill fragments from metadata."""

from __future__ import annotations

from roadscene_agent.road_rag.schemas import MapInfo, RetrievalResult
from roadscene_agent.semantic_trajectory_generation.reuse.registry import default_skill_registry
from roadscene_agent.semantic_trajectory_generation.reuse.schemas import (
    InteractionGraph,
    SkillMetadata,
    SkillRetrievalItem,
    SkillRetrievalReport,
)


def retrieve_skills(
    graph: InteractionGraph,
    map_info: MapInfo,
    retrieval_result: RetrievalResult,
    registry: list[SkillMetadata] | None = None,
) -> SkillRetrievalReport:
    registry = registry or default_skill_registry()
    items: list[SkillRetrievalItem] = []
    metadata_only: list[str] = []
    unsupported: list[str] = []
    for edge in graph.edges:
        candidates = [skill for skill in registry if skill.interaction_type == edge.interaction_type]
        if not candidates and edge.priority == "background":
            candidates = [skill for skill in registry if skill.interaction_type == "route_follow_single"]
        best = _best_candidate(candidates, map_info, retrieval_result)
        if best is None:
            unsupported.append(edge.edge_id)
            items.append(
                SkillRetrievalItem(
                    edge_id=edge.edge_id,
                    executable=False,
                    reasons=[f"no skill metadata found for {edge.interaction_type}"],
                )
            )
            continue
        executable = best.status == "executable"
        missing = _missing_conditions(best, map_info, retrieval_result)
        if best.status == "metadata_only":
            metadata_only.append(best.skill_name)
        if not executable or missing:
            unsupported.append(edge.edge_id)
        items.append(
            SkillRetrievalItem(
                edge_id=edge.edge_id,
                skill_name=best.skill_name,
                skill_type=best.skill_type,
                status=best.status,
                executable=bool(executable and not missing),
                score=1.0 if executable and not missing else 0.4,
                reasons=["matched by interaction_type"],
                missing_conditions=missing,
            )
        )
    return SkillRetrievalReport(
        scenario_id=graph.scenario_id,
        items=items,
        metadata_only_skills=metadata_only,
        unsupported_edges=unsupported,
    )


def _best_candidate(
    candidates: list[SkillMetadata],
    map_info: MapInfo,
    retrieval_result: RetrievalResult,
) -> SkillMetadata | None:
    if not candidates:
        return None
    candidates = sorted(
        candidates,
        key=lambda skill: (skill.status == "executable", -len(_missing_conditions(skill, map_info, retrieval_result))),
        reverse=True,
    )
    return candidates[0]


def _missing_conditions(
    skill: SkillMetadata,
    map_info: MapInfo,
    retrieval_result: RetrievalResult,
) -> list[str]:
    conditions = skill.required_map_conditions
    missing: list[str] = []
    available = _available_route_maneuvers(map_info, retrieval_result)
    road_types = conditions.get("road_types")
    if road_types and map_info.road_type not in set(road_types):
        missing.append(f"road_type {map_info.road_type!r} not in {road_types}")
    required_tags = set(conditions.get("required_tags", []))
    if required_tags:
        absent = sorted(required_tags - set(map_info.tags))
        if absent:
            missing.append(f"missing tags {absent}")
    any_maneuvers = set(conditions.get("any_route_maneuvers", []))
    if any_maneuvers and not (any_maneuvers & available):
        missing.append(f"requires any route maneuver in {sorted(any_maneuvers)}")
    required_maneuvers = set(conditions.get("required_route_maneuvers", []))
    if required_maneuvers:
        # For turn-vs-straight a left or right turn plus straight is enough.
        if {"left_turn", "right_turn", "straight"} == required_maneuvers:
            if not _has_turn_and_through_route(map_info, retrieval_result, available):
                missing.append("requires one turn route and one straight route")
        else:
            absent = sorted(required_maneuvers - available)
            if _allows_three_way_turn_fallback(skill, map_info, retrieval_result, available, absent):
                absent = []
            if absent:
                missing.append(f"missing route maneuvers {absent}")
    if conditions.get("requires_conflict_point") and not retrieval_result.conflict_points:
        missing.append("requires conflict point")
    if conditions.get("has_adjacent_lane") and not map_info.topology.get("has_adjacent_lane", "adjacent_lane" in map_info.tags):
        missing.append("requires adjacent lane")
    return missing


def _available_route_maneuvers(
    map_info: MapInfo,
    retrieval_result: RetrievalResult,
) -> set[str]:
    return {route.maneuver for route in retrieval_result.route_candidates} | {
        route.maneuver for route in map_info.route_templates
    }


def _has_turn_and_through_route(
    map_info: MapInfo,
    retrieval_result: RetrievalResult,
    available: set[str],
) -> bool:
    has_turn = bool({"left_turn", "right_turn"} & available)
    if not has_turn:
        return False
    if "straight" in available:
        return True
    return _three_way_turn_routes_can_act_as_through_route(map_info, retrieval_result, available)


def _allows_three_way_turn_fallback(
    skill: SkillMetadata,
    map_info: MapInfo,
    retrieval_result: RetrievalResult,
    available: set[str],
    absent: list[str],
) -> bool:
    if absent != ["straight"]:
        return False
    if skill.skill_type != "dangerous_interaction":
        return False
    if skill.interaction_type not in {"left_turn_vs_straight_conflict", "turn_vs_straight_collision"}:
        return False
    return _three_way_turn_routes_can_act_as_through_route(map_info, retrieval_result, available)


def _three_way_turn_routes_can_act_as_through_route(
    map_info: MapInfo,
    retrieval_result: RetrievalResult,
    available: set[str],
) -> bool:
    """Allow equal-angle three-way maps to use another turn route as the conflict approach.

    In a synthetic 120-degree three-way intersection, every through movement is
    represented by SUMO as a left/right turn because no pair of arms is exactly
    opposite. For scenario semantics such as "left turn vs straight", the second
    vehicle can still be modeled as a crossing through-route as long as there are
    multiple turn route candidates and a geometric conflict point.
    """
    if map_info.road_type != "t_intersection":
        return False
    if "three_way" not in map_info.tags and map_info.topology.get("intersection_type") != "t_intersection":
        return False
    turn_route_count = sum(1 for route in map_info.route_templates if route.maneuver in {"left_turn", "right_turn"})
    selected_turn_count = sum(
        1 for route in retrieval_result.route_candidates if route.maneuver in {"left_turn", "right_turn"}
    )
    return (
        "straight" not in available
        and bool({"left_turn", "right_turn"} & available)
        and turn_route_count >= 2
        and selected_turn_count >= 2
        and bool(retrieval_result.conflict_points)
    )
