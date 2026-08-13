"""Frozen deterministic cases for traffic-control supplementary experiments."""

from __future__ import annotations

from pydantic import BaseModel

from roadscene_agent.llm.schemas import (
    BackgroundActorSpec,
    InteractionSpec,
    PrimitiveActorPlan,
    PrimitiveCompositionPlan,
    PrimitiveStep,
)
from roadscene_agent.semantic_trajectory_generation.traffic_control.planner import ActorSignalDirective
from roadscene_agent.semantic_trajectory_generation.traffic_control.schemas import (
    SignalInterval,
    SignalValidationTargets,
)

SIGNALIZED_MAP_INFO = (
    "data/generated_maps/four_way_intersection/"
    "generated_four_way_intersection_004/map_info.json"
)


class TrafficSignalExperimentCase(BaseModel):
    case_id: str
    master_scenario_id: str
    map_info_path: str
    base_composition_plan: PrimitiveCompositionPlan
    signal_directives: list[ActorSignalDirective]
    targets: SignalValidationTargets
    reference_actor_id: str = "ego"
    risk_actor_id: str = "npc_attack"


def traffic_signal_cases() -> list[TrafficSignalExperimentCase]:
    s1_plan = _straight_crossing_plan()
    shared_left_turn_plan = _left_turn_plan()
    return [
        TrafficSignalExperimentCase(
            case_id="signal_s1_red_light_near_miss",
            master_scenario_id="signal_master_s1_straight_crossing",
            map_info_path=SIGNALIZED_MAP_INFO,
            base_composition_plan=s1_plan,
            signal_directives=[
                ActorSignalDirective(
                    actor_id="ego",
                    intervals=[SignalInterval(start_s=0.0, end_s=10.0, state="GREEN")],
                    expected_compliance="obey",
                ),
                ActorSignalDirective(
                    actor_id="npc_attack",
                    intervals=[SignalInterval(start_s=0.0, end_s=10.0, state="RED")],
                    expected_compliance="violate",
                    expected_violation="red_light_running",
                    priority_relation="cross_traffic_has_priority",
                ),
            ],
            targets=SignalValidationTargets(
                outcome="near_miss",
                collision_expected=False,
                min_distance_range=(0.8, 1.5),
                ttc_range=(0.8, 1.2),
                max_abs_arrival_delta=0.35,
                expected_violations=["red_light_running"],
            ),
        ),
        TrafficSignalExperimentCase(
            case_id="signal_s2_permissive_left_near_miss",
            master_scenario_id="signal_master_left_turn_counterfactual",
            map_info_path=SIGNALIZED_MAP_INFO,
            base_composition_plan=shared_left_turn_plan.model_copy(deep=True),
            signal_directives=[
                ActorSignalDirective(
                    actor_id="ego",
                    intervals=[SignalInterval(start_s=0.0, end_s=10.0, state="PERMISSIVE_GREEN")],
                    expected_compliance="permissive_yield",
                    expected_violation="unsafe_gap_acceptance",
                    priority_relation="yield_to_oncoming_straight",
                ),
                ActorSignalDirective(
                    actor_id="npc_attack",
                    intervals=[SignalInterval(start_s=0.0, end_s=10.0, state="GREEN")],
                    expected_compliance="obey",
                    priority_relation="oncoming_straight_has_priority",
                ),
            ],
            targets=SignalValidationTargets(
                outcome="near_miss",
                collision_expected=False,
                min_distance_range=(0.8, 1.5),
                ttc_range=(0.8, 1.2),
                expected_violations=["unsafe_gap_acceptance"],
            ),
        ),
        TrafficSignalExperimentCase(
            case_id="signal_s3_protected_left_negative_control",
            master_scenario_id="signal_master_left_turn_counterfactual",
            map_info_path=SIGNALIZED_MAP_INFO,
            base_composition_plan=shared_left_turn_plan.model_copy(deep=True),
            signal_directives=[
                ActorSignalDirective(
                    actor_id="ego",
                    intervals=[
                        SignalInterval(start_s=0.0, end_s=4.5, state="GREEN_LEFT_ARROW"),
                        SignalInterval(start_s=4.5, end_s=10.0, state="RED"),
                    ],
                    expected_compliance="protected",
                    priority_relation="protected_left_phase",
                ),
                ActorSignalDirective(
                    actor_id="npc_attack",
                    intervals=[
                        SignalInterval(start_s=0.0, end_s=5.0, state="RED"),
                        SignalInterval(start_s=5.0, end_s=10.0, state="GREEN"),
                    ],
                    expected_compliance="obey",
                    priority_relation="held_during_protected_left",
                ),
            ],
            targets=SignalValidationTargets(
                outcome="risk_suppressed",
                collision_expected=False,
                min_pet_s=2.0,
            ),
        ),
    ]


def _straight_crossing_plan() -> PrimitiveCompositionPlan:
    return PrimitiveCompositionPlan(
        supported=True,
        scenario_type="signalized_crossing_near_miss",
        road_type="four_way_intersection",
        actors=[
            PrimitiveActorPlan(
                actor_id="ego",
                role="straight_priority_vehicle",
                route_source="route_straight_2",
                target_speed=6.5,
                primitive_sequence=[
                    PrimitiveStep(
                        primitive="route_follow",
                        phase="cross_intersection",
                        route_source="route_straight_2",
                        target="interaction_point",
                    )
                ],
            ),
            PrimitiveActorPlan(
                actor_id="npc_attack",
                role="red_light_runner",
                route_source="route_straight_10",
                target_speed=7.5,
                primitive_sequence=[
                    PrimitiveStep(
                        primitive="fast_approach",
                        phase="red_light_approach",
                        route_source="route_straight_10",
                        target="interaction_point",
                    )
                ],
            ),
        ],
        interactions=[
            InteractionSpec(
                interaction_id="signal_crossing_core",
                interaction_type="crossing_conflict",
                reference_actor_id="ego",
                risk_actor_id="npc_attack",
                arrival_order="near_simultaneous",
                delta_t=0.0,
                target_ttc=1.0,
                target_min_distance=1.15,
                collision_expected=False,
            )
        ],
        background_actors=[
            BackgroundActorSpec(
                actor_id="npc_bg_1",
                route_source="route_right_turn_5",
                behavior="turn_right",
                target_speed=4.2,
            ),
            BackgroundActorSpec(
                actor_id="npc_bg_2",
                route_source="route_left_turn_12",
                behavior="turn_left",
                target_speed=4.0,
            ),
        ],
        required_primitives=["route_follow", "fast_approach", "turn_right", "turn_left"],
        reasoning_summary="Frozen four-actor straight crossing case for red-light-running validation.",
    )


def _left_turn_plan() -> PrimitiveCompositionPlan:
    return PrimitiveCompositionPlan(
        supported=True,
        scenario_type="signalized_left_turn_counterfactual",
        road_type="four_way_intersection",
        actors=[
            PrimitiveActorPlan(
                actor_id="ego",
                role="left_turn_vehicle",
                route_source="route_left_turn_4",
                target_speed=6.4,
                primitive_sequence=[
                    PrimitiveStep(
                        primitive="turn_left",
                        phase="left_turn_through_intersection",
                        route_source="route_left_turn_4",
                        target="interaction_point",
                    )
                ],
            ),
            PrimitiveActorPlan(
                actor_id="npc_attack",
                role="opposing_straight_vehicle",
                route_source="route_straight_14",
                target_speed=8.4,
                primitive_sequence=[
                    PrimitiveStep(
                        primitive="fast_approach",
                        phase="opposing_straight_approach",
                        route_source="route_straight_14",
                        target="interaction_point",
                    )
                ],
            ),
        ],
        interactions=[
            InteractionSpec(
                interaction_id="signal_left_turn_core",
                interaction_type="left_turn_vs_straight_conflict",
                reference_actor_id="ego",
                risk_actor_id="npc_attack",
                arrival_order="near_simultaneous",
                delta_t=0.0,
                target_ttc=1.0,
                target_min_distance=1.15,
                collision_expected=False,
            )
        ],
        background_actors=[
            BackgroundActorSpec(
                actor_id="npc_bg_1",
                route_source="route_straight_6",
                behavior="route_follow",
                target_speed=4.4,
            ),
            BackgroundActorSpec(
                actor_id="npc_bg_2",
                route_source="route_right_turn_9",
                behavior="turn_right",
                target_speed=4.0,
            ),
        ],
        required_primitives=["turn_left", "fast_approach", "route_follow", "turn_right"],
        reasoning_summary="Frozen four-actor base shared by permissive and protected left-turn cases.",
    )
