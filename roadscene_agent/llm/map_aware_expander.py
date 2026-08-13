"""Map-aware scenario refinement after Road-RAG selects a concrete map."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from roadscene_agent.llm.client import LLMClient, LLMClientError
from roadscene_agent.llm.json_utils import extract_json_object
from roadscene_agent.llm.prompts import map_aware_scenario_refinement_prompt
from roadscene_agent.llm.schemas import ActorNarrative, DetailedScenarioDescription, EventTimeline
from roadscene_agent.llm.stage_runner import LLMStageRunner
from roadscene_agent.road_rag.schemas import RetrievalResult


@dataclass
class MapAwareExpansionMetadata:
    source: str
    reasoning_summary: str = ""
    error: str | None = None
    llm_payload: dict[str, Any] = field(default_factory=dict)


def refine_scenario_with_map_llm_or_rules(
    request: str,
    detailed: DetailedScenarioDescription,
    retrieval_result: RetrievalResult,
    client: LLMClient | None = None,
    use_llm: bool = True,
    stage_runner: LLMStageRunner | None = None,
    trace_dir=None,
) -> tuple[DetailedScenarioDescription, MapAwareExpansionMetadata]:
    if use_llm:
        prompt = map_aware_scenario_refinement_prompt(
            request=request,
            detailed_description=detailed.detailed_description,
            map_info=retrieval_result.map_info,
            retrieval_result=retrieval_result,
        )
        if stage_runner is not None:
            result = stage_runner.run_json_stage("map_aware_refinement", prompt, max_tokens=4096, trace_dir=trace_dir)
            if result.parsed_json is not None:
                try:
                    refined = DetailedScenarioDescription.model_validate(result.parsed_json)
                    refined = _preserve_initial_scene_requirements(detailed, refined)
                    return (
                        refined,
                        MapAwareExpansionMetadata(
                            source=result.source,
                            reasoning_summary=refined.reasoning_summary,
                            llm_payload=result.parsed_json,
                        ),
                    )
                except ValueError as exc:
                    fallback = _rule_refine_with_map(request, detailed, retrieval_result)
                    return fallback, MapAwareExpansionMetadata(source="rules_fallback", error=str(exc))
            fallback = _rule_refine_with_map(request, detailed, retrieval_result)
            return fallback, MapAwareExpansionMetadata(source="rules_fallback", error=result.error or result.fallback_reason)

        client = client or LLMClient.from_env_or_none()
        if client is not None:
            try:
                payload = extract_json_object(
                    client.messages(
                        prompt,
                        max_tokens=4096,
                    )
                )
                refined = DetailedScenarioDescription.model_validate(payload)
                refined = _preserve_initial_scene_requirements(detailed, refined)
                return (
                    refined,
                    MapAwareExpansionMetadata(
                        source="llm",
                        reasoning_summary=refined.reasoning_summary,
                        llm_payload=payload,
                    ),
                )
            except (LLMClientError, ValueError) as exc:
                fallback = _rule_refine_with_map(request, detailed, retrieval_result)
                return fallback, MapAwareExpansionMetadata(source="rules_fallback", error=str(exc))

    return _rule_refine_with_map(request, detailed, retrieval_result), MapAwareExpansionMetadata(
        source="rules",
        reasoning_summary="LLM disabled or unavailable.",
    )


def _preserve_initial_scene_requirements(
    initial: DetailedScenarioDescription,
    refined: DetailedScenarioDescription,
) -> DetailedScenarioDescription:
    """Keep actor identity and count stable across map-aware LLM refinement."""
    initial_risk = [actor for actor in initial.actors if _is_risk_actor(actor)]
    refined_by_id = {actor.actor_id: actor for actor in refined.actors}
    generic_risk = refined_by_id.get("npc_attack") if "npc_attack" not in {a.actor_id for a in initial.actors} else None
    alias_map: dict[str, str] = {}
    merged: list[ActorNarrative] = []
    used_refined_ids: set[str] = set()

    for initial_actor in initial.actors:
        candidate = refined_by_id.get(initial_actor.actor_id)
        if candidate is None and generic_risk is not None and initial_risk and initial_actor is initial_risk[0]:
            candidate = generic_risk
            alias_map[generic_risk.actor_id] = initial_actor.actor_id
        if candidate is None:
            merged.append(initial_actor)
            continue

        used_refined_ids.add(candidate.actor_id)
        preserved_risk_role = (
            initial_actor.risk_role
            if initial_actor.risk_role in {"reference_actor", "risk_actor", "support_actor"}
            else candidate.risk_role
        )
        merged.append(
            candidate.model_copy(
                update={
                    "actor_id": initial_actor.actor_id,
                    "risk_role": preserved_risk_role,
                }
            )
        )

    for actor in refined.actors:
        if actor.actor_id in used_refined_ids or actor.actor_id in {item.actor_id for item in merged}:
            continue
        merged.append(actor)

    target_count = max(initial.vehicle_count, len(initial.actors), refined.vehicle_count, len(refined.actors))
    next_index = 1
    actor_ids = {actor.actor_id for actor in merged}
    while len(merged) < target_count:
        actor_id = f"npc_bg_{next_index}"
        next_index += 1
        if actor_id in actor_ids:
            continue
        merged.append(
            ActorNarrative(
                actor_id=actor_id,
                role="background_vehicle",
                initial_position="unused map approach",
                intended_behavior="safe route following outside the core conflict window",
                key_actions=["route follow", "avoid core interaction window"],
                risk_role="background",
            )
        )
        actor_ids.add(actor_id)

    timeline = [
        event.model_copy(
            update={
                "involved_actors": [alias_map.get(actor_id, actor_id) for actor_id in event.involved_actors],
                "description": _replace_actor_aliases(event.description, alias_map),
            }
        )
        for event in refined.timeline
    ]
    return refined.model_copy(
        update={
            "vehicle_count": target_count,
            "actors": merged,
            "timeline": timeline,
            "detailed_description": _replace_actor_aliases(refined.detailed_description, alias_map),
            "main_risk": _replace_actor_aliases(refined.main_risk, alias_map),
        }
    )


def _is_risk_actor(actor: ActorNarrative) -> bool:
    text = f"{actor.actor_id} {actor.role} {actor.risk_role}".lower()
    return "risk" in text or "attack" in text or "conflict" in text


def _replace_actor_aliases(text: str, aliases: dict[str, str]) -> str:
    for old, new in aliases.items():
        text = text.replace(old, new)
    return text


def _rule_refine_with_map(
    request: str,
    detailed: DetailedScenarioDescription,
    retrieval_result: RetrievalResult,
) -> DetailedScenarioDescription:
    map_info = retrieval_result.map_info
    routes = retrieval_result.route_candidates or map_info.route_templates
    route_summary = _route_summary(routes)
    conflict_summary = _conflict_summary(retrieval_result.conflict_points)
    actors = list(detailed.actors)
    if detailed.scenario_type != "background_flow":
        actors = _ensure_core_actors(actors, detailed, map_info.road_type)
    actors = _ensure_background_actors(actors, map_info.road_type, len(routes), detailed.vehicle_count)
    timeline = list(detailed.timeline) or _default_timeline(detailed)

    description_parts = [
        detailed.detailed_description.strip(),
        (
            f"The selected map is {map_info.map_id}, a {map_info.road_type} map with tags "
            f"{', '.join(map_info.tags[:10]) or 'none'}. The available route candidates are {route_summary}. "
            f"{conflict_summary}"
        ),
        (
            "The core dangerous fragment should focus on the ego and npc_attack actors. "
            "Background vehicles should use unused routes or delayed timing so they enrich traffic density "
            "without occupying the main conflict window."
        ),
    ]
    vehicle_count = max(detailed.vehicle_count, len(actors))
    return detailed.model_copy(
        update={
            "road_type_hint": map_info.road_type,
            "vehicle_count": vehicle_count,
            "detailed_description": " ".join(part for part in description_parts if part),
            "actors": actors,
            "timeline": timeline,
            "reasoning_summary": (
                f"rule fallback refined the scene with selected map {map_info.map_id}; "
                "core risk preserved and background traffic made map-aware"
            ),
        }
    )


def _ensure_core_actors(
    actors: list[ActorNarrative],
    detailed: DetailedScenarioDescription,
    road_type: str,
) -> list[ActorNarrative]:
    actor_ids = {actor.actor_id for actor in actors}
    if "ego" not in actor_ids:
        actors.insert(
            0,
            ActorNarrative(
                actor_id="ego",
                role="turning_vehicle" if "intersection" in road_type else "ego_vehicle",
                initial_position="selected map entry route",
                intended_behavior="follows the reference route through the selected map",
                key_actions=["approach", "execute planned maneuver"],
                risk_role="reference_actor",
            ),
        )
    if "npc_attack" not in actor_ids:
        actors.append(
            ActorNarrative(
                actor_id="npc_attack",
                role="straight_conflict_vehicle" if "intersection" in road_type else "risk_vehicle",
                initial_position="risk route that reaches the core interaction area",
                intended_behavior="approaches the interaction area with higher risk timing",
                key_actions=["approach", "enter interaction area"],
                risk_role="risk_actor",
            )
        )
    if detailed.scenario_type == "lane_change_overtake_risk" and "npc_front" not in actor_ids:
        actors.append(
            ActorNarrative(
                actor_id="npc_front",
                role="slow_leading_vehicle",
                initial_position="ahead of ego on the same initial lane",
                intended_behavior="drives slowly and motivates ego to overtake",
                key_actions=["slow lane keeping"],
                risk_role="support_actor",
            )
        )
    return actors


def _ensure_background_actors(
    actors: list[ActorNarrative],
    road_type: str,
    route_count: int,
    requested_vehicle_count: int = 0,
) -> list[ActorNarrative]:
    actor_ids = {actor.actor_id for actor in actors}
    default_count = 4 if requested_vehicle_count <= 0 and ("intersection" in road_type or route_count >= 4) else 0
    target_count = max(len(actors), requested_vehicle_count, default_count)
    index = 1
    while len(actors) < target_count:
        actor_id = f"npc_bg_{index}"
        index += 1
        if actor_id in actor_ids:
            continue
        actors.append(
            ActorNarrative(
                actor_id=actor_id,
                role="background_vehicle",
                initial_position="unused or non-critical route on the selected map",
                intended_behavior="normal route following outside the core conflict window",
                key_actions=["route follow", "avoid core interaction window"],
                risk_role="background",
            )
        )
        actor_ids.add(actor_id)
    return actors


def _default_timeline(detailed: DetailedScenarioDescription) -> list[EventTimeline]:
    return [
        EventTimeline(
            step=1,
            name="setup",
            description="Core and background vehicles enter the selected map on their planned routes.",
            involved_actors=["ego", "npc_attack"],
            expected_time_relation="before conflict",
        ),
        EventTimeline(
            step=2,
            name="core interaction",
            description="The core actors reach the interaction area with the intended risk timing.",
            involved_actors=["ego", "npc_attack"],
            expected_time_relation="near simultaneous or scenario-specific",
        ),
    ]


def _route_summary(routes) -> str:
    if not routes:
        return "no explicit route candidates"
    names = [f"{route.name}:{route.maneuver}" for route in routes[:8]]
    return ", ".join(names)


def _conflict_summary(conflict_points: list[tuple[float, float]]) -> str:
    if not conflict_points:
        return "No explicit conflict point was returned, so the composer should derive one from route geometry."
    return f"The retrieval stage returned {len(conflict_points)} conflict point candidates; the first one is {conflict_points[0]}."
