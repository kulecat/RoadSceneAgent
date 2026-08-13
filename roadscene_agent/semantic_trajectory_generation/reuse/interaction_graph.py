"""Build interaction graphs from actor roles and scenario intent."""

from __future__ import annotations

from roadscene_agent.llm.schemas import DetailedScenarioDescription
from roadscene_agent.road_rag.schemas import ScenarioQuery
from roadscene_agent.semantic_trajectory_generation.reuse.schemas import (
    ActorRolePlan,
    InteractionEdge,
    InteractionGraph,
    InteractionNode,
)


def build_interaction_graph(
    scenario_id: str,
    role_plan: ActorRolePlan,
    detailed: DetailedScenarioDescription,
    query: ScenarioQuery,
) -> InteractionGraph:
    nodes = [
        InteractionNode(actor_id=actor.actor_id, role=actor.role, semantic_role=actor.semantic_role)
        for actor in role_plan.actors
    ]
    if query.scenario_type == "background_flow" or detailed.scenario_type == "background_flow":
        return InteractionGraph(
            scenario_id=scenario_id,
            nodes=nodes,
            edges=[
                InteractionEdge(
                    edge_id=f"edge_bg_{index}",
                    actors=[actor_id],
                    interaction_type="route_follow_single",
                    priority="background",
                    collision_expected=False,
                    temporal_rule={"arrival_relation": "safe_staggered_background"},
                )
                for index, actor_id in enumerate(role_plan.background_actor_ids, start=1)
            ],
            notes=["background-only graph with no dangerous core edge"],
        )

    ego = next((actor.actor_id for actor in role_plan.actors if actor.role == "ego"), "ego")
    risk_actor_ids = [actor.actor_id for actor in role_plan.actors if actor.role == "risk_actor"]
    risk = risk_actor_ids[0] if risk_actor_ids else "npc_attack"
    support = [actor.actor_id for actor in role_plan.actors if actor.role == "support_actor"]
    interaction_type = _core_interaction_type(query, detailed)
    core_actors = [ego, risk]
    if interaction_type == "lane_change_overtake_risk" and support:
        core_actors = [ego, support[0], risk]
    edges = [
        InteractionEdge(
            edge_id="edge_core_1",
            actors=core_actors,
            interaction_type=interaction_type,
            priority="dangerous",
            target_ttc=query.risk_requirements.target_ttc or (0.8 if query.risk_requirements.collision_expected else 1.5),
            target_min_distance=query.risk_requirements.min_distance or (0.6 if query.risk_requirements.collision_expected else 1.2),
            collision_expected=bool(query.risk_requirements.collision_expected or detailed.collision_expected),
            temporal_rule=_temporal_rule_for(interaction_type),
        )
    ]
    background_actor_ids = list(role_plan.background_actor_ids)
    for actor in role_plan.actors:
        if actor.actor_id not in core_actors and actor.actor_id not in background_actor_ids:
            background_actor_ids.append(actor.actor_id)
    for index, actor_id in enumerate(background_actor_ids, start=1):
        edges.append(
            InteractionEdge(
                edge_id=f"edge_bg_{index}",
                actors=[actor_id],
                interaction_type="route_follow_single",
                priority="background",
                temporal_rule={"arrival_relation": "avoid_core_window"},
            )
        )
    return InteractionGraph(
        scenario_id=scenario_id,
        nodes=nodes,
        edges=edges,
        notes=["one core dangerous edge plus background or auxiliary actor edges"],
    )


def _core_interaction_type(query: ScenarioQuery, detailed: DetailedScenarioDescription) -> str:
    # The map query has already passed deterministic map normalization and
    # retrieval. Preserve map-specific executable interactions when a later
    # map-aware LLM description uses generic phrases such as "turn vs straight"
    # or mentions a secondary rear-end event.
    if query.scenario_type == "roundabout_merge_conflict":
        return "roundabout_merge_conflict"
    if query.scenario_type == "merge_conflict":
        return "merge_conflict"
    if query.scenario_type == "opposite_direction_conflict":
        return "opposite_intrusion"

    # Intersection intent is authoritative. Words such as "oncoming" describe
    # the straight conflict vehicle here; they do not imply a lane intrusion.
    if query.scenario_type == "left_turn_conflict":
        return "left_turn_vs_straight_conflict"
    if query.scenario_type in {"turn_conflict", "turn_vs_straight_collision"}:
        return "turn_vs_straight_collision"

    text = f"{query.scenario_type} {detailed.scenario_type} {detailed.main_risk}".lower()
    if "cut_in" in text or "cut-in" in text or query.scenario_type == "cut_in":
        return "cut_in_risk"
    if (
        "intrusion" in text
        or "intrude" in text
        or "oncoming" in text
        or "opposite_direction" in text
        or query.scenario_type == "opposite_direction_conflict"
    ):
        return "opposite_intrusion"
    if "lane_change_overtake" in text or ("lane_change" in text and "overtake" in text):
        return "lane_change_overtake_risk"
    if "rear_end" in text or "rear-end" in text or query.scenario_type == "right_turn_rear_end":
        return "rear_end_risk"
    if "left_turn" in text and "straight" in text:
        return "left_turn_vs_straight_conflict"
    if "turn" in text and "straight" in text:
        return "turn_vs_straight_collision"
    if query.scenario_type in {"left_turn_conflict", "turn_conflict"}:
        return "left_turn_vs_straight_conflict"
    return query.scenario_type


def _temporal_rule_for(interaction_type: str) -> dict[str, object]:
    defaults = {
        "cut_in_risk": ("risk_before_reference", (-0.8, -0.2)),
        "lane_change_overtake_risk": ("risk_slightly_before_or_parallel", (-0.3, 0.2)),
        "left_turn_vs_straight_conflict": ("near_simultaneous", (-0.4, 0.4)),
        "turn_vs_straight_collision": ("near_simultaneous", (-0.3, 0.3)),
        "merge_conflict": ("near_simultaneous", (-0.5, 0.5)),
        "rear_end_risk": ("risk_after_reference", (0.2, 1.0)),
        "opposite_intrusion": ("near_simultaneous", (-0.3, 0.3)),
    }
    relation, delta_range = defaults.get(interaction_type, ("near_simultaneous", (-0.5, 0.5)))
    return {"arrival_relation": relation, "delta_t_range": delta_range}
