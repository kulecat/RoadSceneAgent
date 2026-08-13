"""Fixed semantic scenario and candidate parameter generation for the paper figure."""

from __future__ import annotations

import json
import random
from pathlib import Path

from roadscene_agent.llm.schemas import (
    BackgroundActorSpec,
    InteractionSpec,
    PrimitiveActorPlan,
    PrimitiveCompositionPlan,
    PrimitiveStep,
)
from roadscene_agent.paper_showcase.models import CandidateParameters, ShowcaseSearchConfig
from roadscene_agent.road_rag.schemas import MapInfo, RetrievalResult, RetrievalScore, RouteTemplate

BASELINE_CASE = Path("outputs/experiments/full_mock_v15/cases/smoke_four_way_left_turn")
BASELINE_MAP = Path(
    "data/generated_maps/four_way_intersection/generated_four_way_intersection_004/map_info.json"
)


def generate_candidate_parameters(config: ShowcaseSearchConfig) -> list[CandidateParameters]:
    rng = random.Random(config.seed)
    return [
        CandidateParameters(
            candidate_id=f"candidate_{index:03d}",
            ego_speed=round(rng.uniform(5.6, 7.8), 2),
            risk_speed=round(rng.uniform(7.2, 10.8), 2),
            arrival_delta=round(rng.uniform(*config.arrival_delta_range_s), 3),
            target_min_distance=round(rng.uniform(*config.min_distance_range_m), 2),
            background_speeds=[round(rng.uniform(3.2, 5.2), 2) for _ in range(3)],
            background_route_rotation=rng.randrange(3),
        )
        for index in range(config.candidate_count)
    ]


def build_showcase_plan(parameters: CandidateParameters) -> PrimitiveCompositionPlan:
    ego = PrimitiveActorPlan(
        actor_id="ego",
        role="turning_vehicle",
        route_source="route_left_turn_4",
        target_speed=parameters.ego_speed,
        primitive_sequence=[
            PrimitiveStep(
                primitive="turn_left",
                phase="turn_through_intersection",
                route_source="route_left_turn_4",
                target="interaction_point",
            )
        ],
    )
    risk = PrimitiveActorPlan(
        actor_id="npc_attack",
        role="straight_conflict_vehicle",
        route_source="route_straight_14",
        target_speed=parameters.risk_speed,
        primitive_sequence=[
            PrimitiveStep(
                primitive="fast_approach",
                phase="straight_conflict_approach",
                route_source="route_straight_14",
                target="interaction_point",
            )
        ],
    )
    interaction = InteractionSpec(
        interaction_id="core_near_miss",
        interaction_type="left_turn_vs_straight_conflict",
        reference_actor_id="ego",
        risk_actor_id="npc_attack",
        conflict_point_source="retrieval_conflict_point_0",
        arrival_order="risk_actor_after_reference",
        delta_t=parameters.arrival_delta,
        target_ttc=1.0,
        target_min_distance=parameters.target_min_distance,
        collision_expected=False,
    )

    route_sources = ["route_straight_6", "route_right_turn_9", "route_left_turn_12"]
    behaviors = ["route_follow", "turn_right", "turn_left"]
    rotation = parameters.background_route_rotation
    route_sources = route_sources[rotation:] + route_sources[:rotation]
    behaviors = behaviors[rotation:] + behaviors[:rotation]
    backgrounds = [
        BackgroundActorSpec(
            actor_id=f"npc_bg_{index + 1}",
            route_source=route_sources[index],
            behavior=behaviors[index],
            target_speed=parameters.background_speeds[index],
        )
        for index in range(3)
    ]
    return PrimitiveCompositionPlan(
        supported=True,
        scenario_type="left_turn_vs_straight_near_miss",
        road_type="four_way_intersection",
        actors=[ego, risk],
        interactions=[interaction],
        background_actors=backgrounds,
        required_primitives=["turn_left", "fast_approach", "route_follow", "turn_right"],
        reasoning_summary="Fixed five-actor paper showcase with one legal near-miss core interaction.",
    )


def load_showcase_context() -> tuple[MapInfo, RetrievalResult]:
    map_info = MapInfo.model_validate_json(BASELINE_MAP.read_text(encoding="utf-8"))
    report = json.loads((BASELINE_CASE / "map_retrieval_report.json").read_text(encoding="utf-8"))
    selected = next(item for item in report["results"] if item["map_id"] == map_info.map_id)
    retrieval = RetrievalResult(
        map_info=map_info,
        score=RetrievalScore.model_validate(selected["score"]),
        route_candidates=[RouteTemplate.model_validate(item) for item in selected["routes"]],
        conflict_points=[tuple(point) for point in selected["conflict_points"]],
        reasons=["fixed publication showcase baseline"],
    )
    return map_info, retrieval
