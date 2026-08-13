"""LLM-first primitive composition planning with deterministic fallback."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from roadscene_agent.llm.client import LLMClient, LLMClientError
from roadscene_agent.llm.json_utils import extract_json_object
from roadscene_agent.llm.prompts import primitive_composition_prompt
from roadscene_agent.llm.schemas import (
    DetailedScenarioDescription,
    InteractionSpec,
    PrimitiveActorPlan,
    PrimitiveCompositionPlan,
    PrimitiveStep,
)
from roadscene_agent.road_rag.schemas import RetrievalResult, ScenarioQuery


@dataclass
class PrimitiveCompositionMetadata:
    source: str
    reasoning_summary: str = ""
    error: str | None = None
    llm_payload: dict[str, Any] = field(default_factory=dict)


def plan_primitive_composition_with_llm_or_rules(
    request: str,
    detailed: DetailedScenarioDescription,
    query: ScenarioQuery,
    retrieval_result: RetrievalResult,
    client: LLMClient | None = None,
    use_llm: bool = True,
) -> tuple[PrimitiveCompositionPlan, PrimitiveCompositionMetadata]:
    if use_llm:
        client = client or LLMClient.from_env_or_none()
        if client is not None:
            try:
                payload = extract_json_object(
                    client.messages(
                        primitive_composition_prompt(
                            request=request,
                            detailed_description=detailed.detailed_description,
                            map_info=retrieval_result.map_info,
                            retrieval_result=retrieval_result,
                        ),
                        max_tokens=4096,
                    )
                )
                plan = PrimitiveCompositionPlan.model_validate(payload)
                return (
                    plan,
                    PrimitiveCompositionMetadata(
                        source="llm",
                        reasoning_summary=plan.reasoning_summary,
                        llm_payload=payload,
                    ),
                )
            except (LLMClientError, ValueError) as exc:
                fallback = _rule_plan(detailed, query, retrieval_result)
                return fallback, PrimitiveCompositionMetadata(source="rules_fallback", error=str(exc))

    return _rule_plan(detailed, query, retrieval_result), PrimitiveCompositionMetadata(
        source="rules",
        reasoning_summary="LLM disabled or unavailable.",
    )


def _rule_plan(
    detailed: DetailedScenarioDescription,
    query: ScenarioQuery,
    retrieval_result: RetrievalResult,
) -> PrimitiveCompositionPlan:
    map_info = retrieval_result.map_info
    has_turn_route = any(route.maneuver in {"left_turn", "right_turn"} for route in retrieval_result.route_candidates)
    has_straight_route = any(route.maneuver == "straight" for route in retrieval_result.route_candidates)
    is_turn_conflict = (
        map_info.road_type in {"t_intersection", "four_way_intersection"}
        and (query.scenario_type in {"left_turn_conflict", "right_turn_conflict", "turn_conflict"} or detailed.scenario_type == "turn_vs_straight_collision")
    )
    if not is_turn_conflict or not has_turn_route or not has_straight_route:
        return PrimitiveCompositionPlan(
            supported=False,
            scenario_type=query.scenario_type,
            road_type=map_info.road_type,
            unsupported_reason="No generic primitive composition rule matches the selected map and scenario.",
            reasoning_summary="rule fallback could not find required turn and straight routes",
        )

    turn_route = next(route for route in retrieval_result.route_candidates if route.maneuver in {"left_turn", "right_turn"})
    turn_primitive = "turn_left" if turn_route.maneuver == "left_turn" else "turn_right"
    collision_expected = (
        detailed.collision_expected
        if detailed.collision_expected is not None
        else bool(query.risk_requirements.collision_expected)
    )
    return PrimitiveCompositionPlan(
        supported=True,
        scenario_type="turn_vs_straight_collision",
        road_type=map_info.road_type,
        actors=[
            PrimitiveActorPlan(
                actor_id="ego",
                role="turning_vehicle",
                route_source="retrieved_turn_route",
                target_speed=5.5,
                primitive_sequence=[
                    PrimitiveStep(
                        primitive=turn_primitive,
                        phase="turn_through_intersection",
                        route_source="retrieved_turn_route",
                        target="interaction_point",
                    )
                ],
            ),
            PrimitiveActorPlan(
                actor_id="npc_attack",
                role="straight_conflict_vehicle",
                route_source="retrieved_straight_route",
                target_speed=9.0,
                primitive_sequence=[
                    PrimitiveStep(
                        primitive="fast_approach",
                        phase="straight_conflict_approach",
                        route_source="retrieved_straight_route",
                        target="interaction_point",
                    )
                ],
            ),
        ],
        interactions=[
            InteractionSpec(
                interaction_type="turn_vs_straight_collision",
                reference_actor_id="ego",
                risk_actor_id="npc_attack",
                arrival_order="near_simultaneous",
                delta_t=0.0,
                target_ttc=0.8,
                target_min_distance=0.6 if collision_expected else 1.2,
                collision_expected=collision_expected,
            )
        ],
        background_actors=[
            {
                "actor_id": "npc_bg_1",
                "route_source": "unused_straight_route",
                "behavior": "route_follow",
                "target_speed": 4.5,
            },
            {
                "actor_id": "npc_bg_2",
                "route_source": "unused_turn_route",
                "behavior": "route_follow",
                "target_speed": 4.0,
            },
        ],
        required_primitives=[turn_primitive, "fast_approach", "route_follow"],
        reasoning_summary="rule fallback generated T-intersection turn-vs-straight primitive plan",
    )
