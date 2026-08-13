"""Actor-role decomposition for reusable scene generation."""

from __future__ import annotations

from roadscene_agent.llm.schemas import DetailedScenarioDescription
from roadscene_agent.road_rag.schemas import ScenarioQuery
from roadscene_agent.semantic_trajectory_generation.reuse.schemas import ActorRole, ActorRolePlan


def build_actor_role_plan(
    scenario_id: str,
    detailed: DetailedScenarioDescription,
    query: ScenarioQuery,
) -> ActorRolePlan:
    if query.scenario_type == "background_flow" or detailed.scenario_type == "background_flow":
        count = detailed.vehicle_count or len(detailed.actors) or 1
        actors = [
            ActorRole(actor_id=f"npc_bg_{index}", role="background_actor", semantic_role="normal_route_follow")
            for index in range(1, count + 1)
        ]
        return ActorRolePlan(
            scenario_id=scenario_id,
            vehicle_count=len(actors),
            actors=actors,
            core_actor_ids=[],
            background_actor_ids=[actor.actor_id for actor in actors],
            notes=["background-only traffic flow; no core dangerous actors"],
        )

    actors: list[ActorRole] = []
    for narrative in detailed.actors:
        role = _normalize_role(narrative.actor_id, narrative.risk_role, narrative.role)
        actors.append(
            ActorRole(
                actor_id=narrative.actor_id,
                role=role,
                semantic_role=narrative.role or narrative.intended_behavior or role,
            )
        )

    if not actors:
        actors = _fallback_actors(query, detailed.vehicle_count)

    actor_ids = {actor.actor_id for actor in actors}
    if "ego" not in actor_ids:
        actors.insert(0, ActorRole(actor_id="ego", role="ego", semantic_role="ego_vehicle"))
    if not any(actor.role == "risk_actor" for actor in actors):
        actors.append(ActorRole(actor_id="npc_attack", role="risk_actor", semantic_role="risk_vehicle"))

    target_count = detailed.vehicle_count or len(actors)
    next_index = 1
    while len(actors) < target_count:
        actor_id = f"npc_bg_{next_index}"
        next_index += 1
        if actor_id in {actor.actor_id for actor in actors}:
            continue
        actors.append(ActorRole(actor_id=actor_id, role="background_actor", semantic_role="normal_route_follow"))

    core_actor_ids = [actor.actor_id for actor in actors if actor.role in {"ego", "risk_actor", "support_actor"}]
    background_actor_ids = [actor.actor_id for actor in actors if actor.role == "background_actor"]
    return ActorRolePlan(
        scenario_id=scenario_id,
        vehicle_count=len(actors),
        actors=actors,
        core_actor_ids=core_actor_ids,
        background_actor_ids=background_actor_ids,
        notes=["actor roles derived from detailed scenario description"],
    )


def _normalize_role(actor_id: str, risk_role: str, narrative_role: str) -> str:
    text = f"{actor_id} {risk_role} {narrative_role}".lower()
    if actor_id == "ego" or "ego" in text or "reference" in text:
        return "ego"
    if "risk" in text or "attack" in text or "conflict" in text:
        return "risk_actor"
    if "front" in text or "slow" in text or "support" in text or "trigger" in text:
        return "support_actor"
    if "pedestrian" in text:
        return "pedestrian"
    if "cyclist" in text:
        return "cyclist"
    return "background_actor"


def _fallback_actors(query: ScenarioQuery, vehicle_count: int) -> list[ActorRole]:
    actors = [ActorRole(actor_id="ego", role="ego", semantic_role="ego_vehicle")]
    if query.scenario_type == "lane_change_overtake_risk":
        actors.append(ActorRole(actor_id="npc_front", role="support_actor", semantic_role="slow_leading_vehicle"))
    actors.append(ActorRole(actor_id="npc_attack", role="risk_actor", semantic_role="risk_vehicle"))
    for index in range(1, max(0, vehicle_count - len(actors)) + 1):
        actors.append(ActorRole(actor_id=f"npc_bg_{index}", role="background_actor", semantic_role="normal_route_follow"))
    return actors
