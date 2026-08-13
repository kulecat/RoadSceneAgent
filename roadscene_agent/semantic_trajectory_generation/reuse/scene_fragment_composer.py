"""Compose InteractionGraph fragments into executable primitive plans."""

from __future__ import annotations

import re

from roadscene_agent.llm.schemas import (
    BackgroundActorSpec,
    DetailedScenarioDescription,
    InteractionSpec,
    PrimitiveActorPlan,
    PrimitiveCompositionPlan,
    PrimitiveStep,
)
from roadscene_agent.road_rag.schemas import RetrievalResult
from roadscene_agent.semantic_trajectory_generation.reuse.background_planner import plan_background_fragments
from roadscene_agent.semantic_trajectory_generation.reuse.schemas import (
    ActorRolePlan,
    ComposedScenarioPlan,
    InteractionGraph,
    OccupiedRegion,
    SceneFragment,
    SkillRetrievalReport,
)


def draft_scene_fragments(
    scenario_id: str,
    role_plan: ActorRolePlan,
    graph: InteractionGraph,
    skill_report: SkillRetrievalReport,
    retrieval_result: RetrievalResult,
    detailed: DetailedScenarioDescription | None = None,
) -> list[SceneFragment]:
    core_edge = next((edge for edge in graph.edges if edge.priority == "dangerous"), None)
    graph_background_actor_ids = _background_actor_ids_from_graph(graph)
    if core_edge is None:
        return plan_background_fragments(
            scenario_id,
            graph_background_actor_ids or role_plan.background_actor_ids,
            start_index=1,
            road_type=retrieval_result.map_info.road_type,
        )
    core_item = next((item for item in skill_report.items if item.edge_id == core_edge.edge_id), None)
    if core_item is None or not core_item.executable or core_item.skill_name is None:
        return []
    support_actor_ids = _auxiliary_risk_actor_ids(role_plan, core_edge.actors)
    background_actor_ids = [
        actor_id
        for actor_id in (graph_background_actor_ids or role_plan.background_actor_ids)
        if actor_id not in support_actor_ids
    ]
    primitive_plan = {"interaction_type": core_edge.interaction_type}
    if support_actor_ids:
        primitive_plan["support_actor_ids"] = support_actor_ids
    if core_item.skill_name == "roundabout_merge_conflict":
        exit_bearing = _extract_roundabout_exit_bearing(detailed)
        if exit_bearing is not None:
            primitive_plan["roundabout_exit_bearing_deg"] = exit_bearing
    core_fragment = SceneFragment(
        fragment_id="frag_core_1",
        skill_name=core_item.skill_name,
        fragment_type="dangerous",
        actors=core_edge.actors,
        interaction_edge_id=core_edge.edge_id,
        route_sources=_core_route_sources(core_item.skill_name, core_edge.actors),
        occupied_region=OccupiedRegion(
            owner="frag_core_1",
            priority="core_dangerous",
            conflict_points=retrieval_result.conflict_points[:1],
            time_range=(3.0, 7.0),
        ),
        primitive_plan=primitive_plan,
        timing_plan={
            "target_ttc": core_edge.target_ttc,
            "target_min_distance": core_edge.target_min_distance,
            "collision_expected": core_edge.collision_expected,
            **core_edge.temporal_rule,
        },
        status="draft",
    )
    return [
        core_fragment,
        *plan_background_fragments(
            scenario_id,
            background_actor_ids,
            start_index=1,
            road_type=retrieval_result.map_info.road_type,
        ),
    ]


def _auxiliary_risk_actor_ids(role_plan: ActorRolePlan, core_actor_ids: list[str]) -> list[str]:
    core = set(core_actor_ids)
    return [actor.actor_id for actor in role_plan.actors if actor.role == "risk_actor" and actor.actor_id not in core]


def _extract_roundabout_exit_bearing(detailed: DetailedScenarioDescription | None) -> float | None:
    if detailed is None:
        return None
    ego = next((actor for actor in detailed.actors if actor.actor_id == "ego"), None)
    texts = [
        ego.intended_behavior if ego else "",
        " ".join(ego.key_actions) if ego else "",
        detailed.detailed_description,
        detailed.main_risk,
    ]
    forward_patterns = [
        r"(?:exit(?:s|ing)?|驶出|出口)[^0-9]{0,40}(\d{1,3}(?:\.\d+)?)\s*(?:°|度|degrees?|deg)?",
        r"(?:at|toward|via)\s+(?:the\s+)?(\d{1,3}(?:\.\d+)?)\s*(?:°|度|degrees?|deg)?\s*(?:arm|exit|出口|路口)?",
    ]
    reverse_pattern = r"(\d{1,3}(?:\.\d+)?)\s*(?:°|度|degrees?|deg)[^.;，。]{0,30}(?:exit|出口|驶出)"
    for text in texts:
        for pattern in [*forward_patterns, reverse_pattern]:
            match = re.search(pattern, text, flags=re.IGNORECASE)
            if match:
                return float(match.group(1)) % 360.0
    return None


def _background_actor_ids_from_graph(graph: InteractionGraph) -> list[str]:
    actor_ids: list[str] = []
    for edge in graph.edges:
        if edge.priority != "background":
            continue
        for actor_id in edge.actors:
            if actor_id not in actor_ids:
                actor_ids.append(actor_id)
    return actor_ids


def build_composed_scenario_plan(
    scenario_id: str,
    map_id: str,
    fragments: list[SceneFragment],
) -> ComposedScenarioPlan:
    core = next((fragment for fragment in fragments if fragment.fragment_type == "dangerous"), None)
    return ComposedScenarioPlan(
        scenario_id=scenario_id,
        map_id=map_id,
        fragments=[fragment.fragment_id for fragment in fragments],
        core_fragment_id=core.fragment_id if core else "",
        background_fragment_ids=[fragment.fragment_id for fragment in fragments if fragment.fragment_type == "background"],
        validation_targets={
            "core_interaction_valid": True,
            "background_safe": True,
            "no_unexpected_collision": True,
        },
        notes=["composed from one core dangerous fragment and zero or more background fragments"],
    )


def fragments_to_primitive_composition_plan(
    fragments: list[SceneFragment],
    graph: InteractionGraph,
    road_type: str,
) -> PrimitiveCompositionPlan:
    core = next((fragment for fragment in fragments if fragment.fragment_type == "dangerous"), None)
    if core is None:
        background = [fragment for fragment in fragments if fragment.fragment_type == "background"]
        if background:
            return _background_flow_primitive_plan(background, road_type)
        return PrimitiveCompositionPlan(
            supported=False,
            scenario_type="unsupported",
            road_type=road_type,
            unsupported_reason="No executable core dangerous fragment was planned.",
        )
    edge = next(edge for edge in graph.edges if edge.edge_id == core.interaction_edge_id)
    if core.skill_name == "lane_change_overtake_risk":
        return _lane_change_primitive_plan(core, edge, road_type)
    if core.skill_name in {"cut_in_risk", "roundabout_merge_conflict"}:
        return _cut_in_primitive_plan(core, edge, road_type, fragments)
    if core.skill_name == "opposite_intrusion":
        return _opposite_intrusion_primitive_plan(core, edge, road_type, fragments)
    if core.skill_name == "merge_conflict":
        return _merge_conflict_primitive_plan(core, edge, road_type, fragments)
    if core.skill_name == "rear_end_risk":
        return _rear_end_primitive_plan(core, edge, road_type, fragments)
    if core.skill_name in {"left_turn_vs_straight_conflict", "turn_vs_straight_collision"}:
        return _turn_conflict_primitive_plan(core, edge, road_type, fragments)
    return PrimitiveCompositionPlan(
        supported=False,
        scenario_type=edge.interaction_type,
        road_type=road_type,
        unsupported_reason=f"Skill {core.skill_name!r} is not executable by SceneFragmentComposer.",
    )


def _background_flow_primitive_plan(
    fragments: list[SceneFragment],
    road_type: str,
) -> PrimitiveCompositionPlan:
    background: list[BackgroundActorSpec] = []
    for fragment in fragments:
        for index, actor_id in enumerate(fragment.actors):
            route_source = _background_flow_route_source(road_type, fragment, actor_id, index)
            background.append(
                BackgroundActorSpec(
                    actor_id=actor_id,
                    route_source=route_source,
                    behavior=_semantic_route_primitive(route_source),
                    target_speed=4.0 + 0.2 * (len(background) % 3),
                )
            )
    if len(background) < 2:
        return PrimitiveCompositionPlan(
            supported=False,
            scenario_type="background_flow",
            road_type=road_type,
            unsupported_reason="Background flow requires at least two background actors for safety monitoring.",
        )
    return PrimitiveCompositionPlan(
        supported=True,
        scenario_type="background_flow",
        road_type=road_type,
        actors=[],
        interactions=[
            InteractionSpec(
                interaction_type="background_flow",
                reference_actor_id=background[0].actor_id,
                risk_actor_id=background[1].actor_id,
                arrival_order="safe_staggered_background",
                delta_t=2.0,
                target_ttc=999.0,
                target_min_distance=999.0,
                collision_expected=False,
            )
        ],
        background_actors=background,
        required_primitives=sorted({actor.behavior for actor in background}),
        reasoning_summary="background-only SceneFragments converted to safe route-follow primitive plan",
    )


def _background_flow_route_source(road_type: str, fragment: SceneFragment, actor_id: str, index: int) -> str:
    existing = fragment.route_sources.get(actor_id, "")
    if road_type in {"multi_lane_straight", "freeway_mainline", "curve_road"}:
        return "unused_straight_route"
    if road_type == "freeway_ramp":
        return "unused_merge_route" if index % 2 else "unused_straight_route"
    if road_type == "roundabout":
        if existing.startswith("unused_roundabout_"):
            return existing
        cycle = [
            "unused_roundabout_enter_route",
            "unused_roundabout_circulate_route",
            "unused_roundabout_exit_route",
        ]
        return cycle[index % len(cycle)]
    if road_type in {"four_way_intersection", "t_intersection"}:
        return existing or ("unused_turn_route" if index % 2 else "unused_straight_route")
    return existing or "unused_straight_route"


def _semantic_route_primitive(route_source: str) -> str:
    if "roundabout_enter" in route_source:
        return "roundabout_enter"
    if "roundabout_circulate" in route_source:
        return "roundabout_circulate"
    if "roundabout_exit" in route_source:
        return "roundabout_exit"
    return "route_follow"


def _core_route_sources(skill_name: str, actors: list[str]) -> dict[str, str]:
    if skill_name == "lane_change_overtake_risk":
        route_sources = {actors[0]: "same_direction_ego_lane"}
        if len(actors) > 1:
            route_sources[actors[1]] = "same_direction_ego_lane"
        if len(actors) > 2:
            route_sources[actors[2]] = "adjacent_target_lane"
        return route_sources
    if skill_name == "cut_in_risk":
        return {actors[0]: "retrieved_straight_route", actors[-1]: "unused_straight_route"}
    if skill_name == "roundabout_merge_conflict":
        return {actors[0]: "unused_roundabout_exit_route", actors[-1]: "unused_roundabout_circulate_route"}
    if skill_name == "opposite_intrusion":
        return {actors[0]: "retrieved_straight_route", actors[-1]: "retrieved_opposite_route"}
    if skill_name == "merge_conflict":
        return {actors[0]: "retrieved_mainline_route", actors[-1]: "retrieved_merge_route"}
    if skill_name == "rear_end_risk":
        return {actors[0]: "retrieved_straight_route", actors[-1]: "retrieved_straight_route"}
    if "left_turn" in skill_name:
        return {actors[0]: "retrieved_left_turn_route", actors[-1]: "retrieved_straight_route"}
    return {actors[0]: "retrieved_turn_route", actors[-1]: "retrieved_straight_route"}


def _turn_conflict_primitive_plan(
    core: SceneFragment,
    edge,
    road_type: str,
    fragments: list[SceneFragment],
) -> PrimitiveCompositionPlan:
    ego, risk = core.actors[0], core.actors[-1]
    turn_source = core.route_sources.get(ego, "retrieved_turn_route")
    primitive = "turn_left" if "left" in turn_source or "left_turn" in core.skill_name else "turn_right"
    background = [
        BackgroundActorSpec(
            actor_id=actor_id,
            route_source=fragment.route_sources.get(actor_id, "unused_straight_route"),
            behavior="route_follow",
            target_speed=4.5 if index == 0 else 4.0,
        )
        for fragment in fragments
        if fragment.fragment_type == "background"
        for index, actor_id in enumerate(fragment.actors)
    ]
    auxiliary_risk_actors = [
        PrimitiveActorPlan(
            actor_id=actor_id,
            role="auxiliary_risk_vehicle",
            route_source="unused_turn_route",
            target_speed=7.5,
            primitive_sequence=[
                PrimitiveStep(
                    primitive="fast_approach",
                    phase="auxiliary_conflict_approach",
                    route_source="unused_turn_route",
                    target="interaction_point",
                )
            ],
        )
        for actor_id in core.primitive_plan.get("support_actor_ids", [])
    ]
    interactions = [
        InteractionSpec(
            interaction_type=edge.interaction_type,
            reference_actor_id=ego,
            risk_actor_id=risk,
            arrival_order=edge.temporal_rule.get("arrival_relation", "near_simultaneous"),
            delta_t=0.0,
            target_ttc=edge.target_ttc or 0.8,
            target_min_distance=edge.target_min_distance or 0.6,
            collision_expected=edge.collision_expected,
        ),
        *[
            InteractionSpec(
                interaction_id=f"interaction_aux_{index}",
                interaction_type=edge.interaction_type,
                reference_actor_id=ego,
                risk_actor_id=actor.actor_id,
                arrival_order="near_simultaneous",
                delta_t=0.0,
                target_ttc=edge.target_ttc or 0.8,
                target_min_distance=edge.target_min_distance or 0.6,
                collision_expected=edge.collision_expected,
            )
            for index, actor in enumerate(auxiliary_risk_actors, start=1)
        ],
    ]
    return PrimitiveCompositionPlan(
        supported=True,
        scenario_type=edge.interaction_type if edge.interaction_type != "left_turn_vs_straight_conflict" else "turn_vs_straight_collision",
        road_type=road_type,
        actors=[
            PrimitiveActorPlan(
                actor_id=ego,
                role="turning_vehicle",
                route_source=turn_source,
                target_speed=5.5,
                primitive_sequence=[
                    PrimitiveStep(primitive=primitive, phase="turn_through_intersection", route_source=turn_source, target="interaction_point")
                ],
            ),
            PrimitiveActorPlan(
                actor_id=risk,
                role="straight_conflict_vehicle",
                route_source=core.route_sources.get(risk, "retrieved_straight_route"),
                target_speed=9.0,
                primitive_sequence=[
                    PrimitiveStep(primitive="fast_approach", phase="straight_conflict_approach", route_source="retrieved_straight_route", target="interaction_point")
                ],
            ),
            *auxiliary_risk_actors,
        ],
        interactions=interactions,
        background_actors=background,
        required_primitives=[primitive, "fast_approach", "route_follow"],
        reasoning_summary="built from SceneFragment dangerous/background plan",
    )


def _cut_in_primitive_plan(
    core: SceneFragment,
    edge,
    road_type: str,
    fragments: list[SceneFragment],
) -> PrimitiveCompositionPlan:
    ego, risk = core.actors[0], core.actors[-1]
    is_roundabout_merge = core.skill_name == "roundabout_merge_conflict"
    ego_source = core.route_sources.get(ego, "retrieved_straight_route")
    risk_source = core.route_sources.get(risk, "unused_straight_route")
    if is_roundabout_merge:
        exit_bearing = core.primitive_plan.get("roundabout_exit_bearing_deg")
        ego_source = f"roundabout_exit_bearing:{float(exit_bearing):g}" if exit_bearing is not None else "unused_roundabout_exit_route"
        risk_source = "unused_roundabout_circulate_route"
    support_plans: list[PrimitiveActorPlan] = []
    for actor_id in core.primitive_plan.get("support_actor_ids", []):
        support_source = (
            f"roundabout_exit_follow_bearing:{float(core.primitive_plan['roundabout_exit_bearing_deg']):g}"
            if is_roundabout_merge and core.primitive_plan.get("roundabout_exit_bearing_deg") is not None
            else ego_source
        )
        support_plans.append(
            PrimitiveActorPlan(
                actor_id=actor_id,
                role="roundabout_exit_follow_vehicle" if is_roundabout_merge else "support_follow_vehicle",
                route_source=support_source,
                target_speed=7.4 if is_roundabout_merge else 6.5,
                primitive_sequence=[
                    PrimitiveStep(
                        primitive="route_follow",
                        phase="follow_exit_vehicle" if is_roundabout_merge else "support_follow",
                        route_source=support_source,
                        target="interaction_point",
                    )
                ],
            )
        )
    background_actor_rows = [
        (fragment, actor_id)
        for fragment in fragments
        if fragment.fragment_type == "background"
        for actor_id in fragment.actors
    ]
    background = [
        BackgroundActorSpec(
            actor_id=actor_id,
            route_source=(route_source := _cut_in_background_route_source(road_type, fragment, actor_id, index)),
            behavior=_semantic_route_primitive(route_source),
            target_speed=4.0 + 0.35 * (index % 3),
        )
        for index, (fragment, actor_id) in enumerate(background_actor_rows)
    ]
    return PrimitiveCompositionPlan(
        supported=True,
        scenario_type="roundabout_merge_conflict" if is_roundabout_merge else "cut_in_risk",
        road_type=road_type,
        actors=[
            PrimitiveActorPlan(
                actor_id=ego,
                role="roundabout_exit_vehicle" if is_roundabout_merge else "reference_vehicle",
                route_source=ego_source,
                target_speed=6.5,
                primitive_sequence=[
                    PrimitiveStep(
                        primitive="route_follow",
                        phase="roundabout_exit" if is_roundabout_merge else "reference_route_follow",
                        route_source=ego_source,
                        target="interaction_point",
                    )
                ],
            ),
            PrimitiveActorPlan(
                actor_id=risk,
                role="roundabout_exit_cut_in_vehicle" if is_roundabout_merge else "cut_in_vehicle",
                route_source=risk_source,
                target_speed=5.5 if is_roundabout_merge else 8.5,
                primitive_sequence=[
                    PrimitiveStep(
                        primitive="cut_in",
                        phase="roundabout_exit_cut_in" if is_roundabout_merge else "aggressive_cut_in_approach",
                        route_source=risk_source,
                        target="interaction_point",
                        parameters={
                            "driver_style": "aggressive",
                            "side_bias": -1.4,
                            "aggressiveness": 0.8,
                            "lane_width": 4.8,
                            "vehicle_width": 1.8,
                            "margin": 0.1,
                        },
                    )
                ],
            ),
            *support_plans,
        ],
        interactions=[
            InteractionSpec(
                interaction_type="roundabout_merge_conflict" if is_roundabout_merge else "cut_in_risk",
                reference_actor_id=ego,
                risk_actor_id=risk,
                arrival_order=edge.temporal_rule.get("arrival_relation", "risk_before_reference"),
                delta_t=-0.5,
                target_ttc=edge.target_ttc or 1.2,
                target_min_distance=edge.target_min_distance or 1.2,
                collision_expected=edge.collision_expected,
            )
        ],
        background_actors=background,
        required_primitives=sorted(
            {"route_follow", "fast_approach", "cut_in", *[actor.behavior for actor in background]}
            | ({"follow"} if support_plans else set())
        ),
        reasoning_summary="built from SceneFragment cut-in risk plan",
    )


def _cut_in_background_route_source(road_type: str, fragment: SceneFragment, actor_id: str, index: int) -> str:
    if road_type in {"freeway_mainline", "multi_lane_straight"}:
        return "unused_straight_route"
    if road_type == "roundabout":
        cycle = [
            "unused_roundabout_enter_route",
            "unused_roundabout_circulate_route",
            "unused_roundabout_exit_route",
        ]
        return cycle[index % len(cycle)]
    return fragment.route_sources.get(actor_id, "unused_turn_route" if index % 2 else "unused_straight_route")


def _opposite_intrusion_primitive_plan(
    core: SceneFragment,
    edge,
    road_type: str,
    fragments: list[SceneFragment],
) -> PrimitiveCompositionPlan:
    ego, risk = core.actors[0], core.actors[-1]
    ego_source = core.route_sources.get(ego, "retrieved_straight_route")
    risk_source = core.route_sources.get(risk, "retrieved_opposite_route")
    background = [
        BackgroundActorSpec(
            actor_id=actor_id,
            route_source=fragment.route_sources.get(actor_id, "unused_straight_route"),
            behavior="route_follow",
            target_speed=4.5 if index == 0 else 4.0,
        )
        for fragment in fragments
        if fragment.fragment_type == "background"
        for index, actor_id in enumerate(fragment.actors)
    ]
    return PrimitiveCompositionPlan(
        supported=True,
        scenario_type="opposite_intrusion",
        road_type=road_type,
        actors=[
            PrimitiveActorPlan(
                actor_id=ego,
                role="curve_reference_vehicle",
                route_source=ego_source,
                target_speed=6.0,
                primitive_sequence=[
                    PrimitiveStep(
                        primitive="route_follow",
                        phase="reference_curve_follow",
                        route_source=ego_source,
                        target="interaction_point",
                    )
                ],
            ),
            PrimitiveActorPlan(
                actor_id=risk,
                role="oncoming_intrusion_vehicle",
                route_source=risk_source,
                target_speed=4.5,
                primitive_sequence=[
                    PrimitiveStep(
                        primitive="intrusion",
                        phase="opposite_lane_intrusion",
                        route_source=risk_source,
                        target="ego_lane_corridor",
                        parameters={
                            "intrusion_ratio": 0.32,
                            "intrusion_start_ratio": 0.25,
                            "intrusion_peak_ratio": 0.52,
                            "intrusion_end_ratio": 0.78,
                        },
                    )
                ],
            ),
        ],
        interactions=[
            InteractionSpec(
                interaction_type="opposite_intrusion",
                reference_actor_id=ego,
                risk_actor_id=risk,
                arrival_order=edge.temporal_rule.get("arrival_relation", "near_simultaneous"),
                delta_t=0.0,
                target_ttc=edge.target_ttc or 1.2,
                target_min_distance=edge.target_min_distance or 1.0,
                collision_expected=edge.collision_expected,
            )
        ],
        background_actors=background,
        required_primitives=["route_follow", "intrusion", "recover_to_lane_center"],
        reasoning_summary="built from SceneFragment opposite-direction intrusion plan",
    )


def _merge_conflict_primitive_plan(
    core: SceneFragment,
    edge,
    road_type: str,
    fragments: list[SceneFragment],
) -> PrimitiveCompositionPlan:
    ego, risk = core.actors[0], core.actors[-1]
    ego_source = core.route_sources.get(ego, "retrieved_mainline_route")
    risk_source = core.route_sources.get(risk, "retrieved_merge_route")
    background = [
        BackgroundActorSpec(
            actor_id=actor_id,
            route_source=_merge_background_route_source(fragment, actor_id, index),
            behavior="route_follow",
            target_speed=5.0 if index == 0 else 4.5,
        )
        for fragment in fragments
        if fragment.fragment_type == "background"
        for index, actor_id in enumerate(fragment.actors)
    ]
    return PrimitiveCompositionPlan(
        supported=True,
        scenario_type="merge_conflict",
        road_type=road_type,
        actors=[
            PrimitiveActorPlan(
                actor_id=ego,
                role="mainline_reference_vehicle",
                route_source=ego_source,
                target_speed=7.0,
                primitive_sequence=[
                    PrimitiveStep(
                        primitive="route_follow",
                        phase="mainline_route_follow",
                        route_source=ego_source,
                        target="merge_point",
                    )
                ],
            ),
            PrimitiveActorPlan(
                actor_id=risk,
                role="ramp_merging_vehicle",
                route_source=risk_source,
                target_speed=7.5,
                primitive_sequence=[
                    PrimitiveStep(
                        primitive="merge",
                        phase="ramp_merge",
                        route_source=risk_source,
                        target="merge_point",
                    )
                ],
            ),
        ],
        interactions=[
            InteractionSpec(
                interaction_type="merge_conflict",
                reference_actor_id=ego,
                risk_actor_id=risk,
                arrival_order=edge.temporal_rule.get("arrival_relation", "near_simultaneous"),
                delta_t=0.0,
                target_ttc=edge.target_ttc or 1.2,
                target_min_distance=edge.target_min_distance or 1.0,
                collision_expected=edge.collision_expected,
            )
        ],
        background_actors=background,
        required_primitives=["route_follow", "merge", "fast_approach"],
        reasoning_summary="built from SceneFragment freeway-ramp merge conflict plan",
    )


def _merge_background_route_source(fragment: SceneFragment, actor_id: str, index: int) -> str:
    existing = fragment.route_sources.get(actor_id, "")
    if existing and existing != "unused_turn_route":
        return existing
    return "retrieved_merge_route" if index % 2 else "unused_straight_route"


def _rear_end_primitive_plan(
    core: SceneFragment,
    edge,
    road_type: str,
    fragments: list[SceneFragment],
) -> PrimitiveCompositionPlan:
    reference, rear = core.actors[0], core.actors[-1]
    route_source = core.route_sources.get(reference, "retrieved_straight_route")
    background = [
        BackgroundActorSpec(
            actor_id=actor_id,
            route_source=fragment.route_sources.get(actor_id, "unused_straight_route"),
            behavior="route_follow",
            target_speed=4.0 if index == 0 else 4.5,
        )
        for fragment in fragments
        if fragment.fragment_type == "background"
        for index, actor_id in enumerate(fragment.actors)
    ]
    return PrimitiveCompositionPlan(
        supported=True,
        scenario_type="rear_end_risk",
        road_type=road_type,
        actors=[
            PrimitiveActorPlan(
                actor_id=reference,
                role="leading_decelerating_vehicle",
                route_source=route_source,
                target_speed=3.5,
                primitive_sequence=[
                    PrimitiveStep(
                        primitive="decelerate",
                        phase="front_vehicle_decelerates",
                        route_source=route_source,
                        target="rear_end_interaction_point",
                    )
                ],
            ),
            PrimitiveActorPlan(
                actor_id=rear,
                role="rear_following_vehicle",
                route_source=core.route_sources.get(rear, route_source),
                target_speed=8.0,
                primitive_sequence=[
                    PrimitiveStep(
                        primitive="fast_approach",
                        phase="rear_vehicle_closes_gap",
                        route_source=core.route_sources.get(rear, route_source),
                        target="rear_end_interaction_point",
                    )
                ],
            ),
        ],
        interactions=[
            InteractionSpec(
                interaction_type="rear_end_risk",
                reference_actor_id=reference,
                risk_actor_id=rear,
                arrival_order=edge.temporal_rule.get("arrival_relation", "risk_after_reference"),
                delta_t=0.4,
                target_ttc=edge.target_ttc or 0.5,
                target_min_distance=edge.target_min_distance or 0.6,
                collision_expected=edge.collision_expected,
            )
        ],
        background_actors=background,
        required_primitives=["decelerate", "fast_approach", "route_follow"],
        reasoning_summary="built from SceneFragment rear-end risk plan",
    )


def _lane_change_primitive_plan(core: SceneFragment, edge, road_type: str) -> PrimitiveCompositionPlan:
    ego = core.actors[0]
    support = core.actors[1] if len(core.actors) > 2 else "npc_front"
    risk = core.actors[-1]
    return PrimitiveCompositionPlan(
        supported=True,
        scenario_type="lane_change_overtake_risk",
        road_type=road_type,
        actors=[
            PrimitiveActorPlan(
                actor_id=ego,
                role="lane_change_overtaking_vehicle",
                route_source="same_direction_ego_lane",
                target_speed=8.0,
                primitive_sequence=[
                    PrimitiveStep(primitive="follow", phase="follow_front_vehicle"),
                    PrimitiveStep(primitive="lane_change", phase="execute_lane_change"),
                    PrimitiveStep(primitive="lane_keep", phase="post_lane_change"),
                ],
            ),
            PrimitiveActorPlan(
                actor_id=support,
                role="slow_leading_vehicle",
                route_source="same_direction_ego_lane",
                target_speed=5.0,
                primitive_sequence=[PrimitiveStep(primitive="lane_keep", phase="slow_drive")],
            ),
            PrimitiveActorPlan(
                actor_id=risk,
                role="fast_approaching_vehicle",
                route_source="adjacent_target_lane",
                target_speed=11.0,
                primitive_sequence=[PrimitiveStep(primitive="fast_approach", phase="fast_approach")],
            ),
        ],
        interactions=[
            InteractionSpec(
                interaction_type="lane_change_overtake_risk",
                reference_actor_id=ego,
                risk_actor_id=risk,
                arrival_order=edge.temporal_rule.get("arrival_relation", "risk_slightly_before_or_parallel"),
                delta_t=-0.2,
                target_ttc=edge.target_ttc or 1.5,
                target_min_distance=edge.target_min_distance or 1.2,
                collision_expected=edge.collision_expected,
            )
        ],
        required_primitives=["follow", "lane_change", "lane_keep", "fast_approach"],
        reasoning_summary="built from SceneFragment lane-change overtake plan",
    )
