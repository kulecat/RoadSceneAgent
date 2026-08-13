from __future__ import annotations

import json
from pathlib import Path

from roadscene_agent.llm.json_utils import extract_json_object
from roadscene_agent.llm.map_aware_expander import refine_scenario_with_map_llm_or_rules
from roadscene_agent.llm.scenario_expander import expand_scenario_with_llm_or_rules
from roadscene_agent.llm.schemas import (
    BackgroundActorSpec,
    DetailedScenarioDescription,
    InteractionSpec,
    LLMMapQueryPlan,
    PrimitiveActorPlan,
    PrimitiveCompositionPlan,
    PrimitiveStep,
)
from roadscene_agent.pipeline.interactive_cli import _preferred_png_path, build_parser
from roadscene_agent.pipeline.orchestrator import (
    _apply_risk_override,
    _generate_maps_for_query,
    _map_constraints_from_override,
    _map_generation_constraint_args,
    run_llm_pipeline,
)
from roadscene_agent.pipeline.report import PipelineResult
from roadscene_agent.road_rag.llm_query_parser import parse_query_with_llm_or_rules
from roadscene_agent.road_rag.map_retriever import MapRetriever
from roadscene_agent.road_rag.map_constraints import MapGenerationConstraints, evaluate_map_generation_constraints, extract_map_generation_constraints
from roadscene_agent.road_rag.map_database import MapDatabase
from roadscene_agent.road_rag.llm_query_parser import _normalize_llm_query
from roadscene_agent.road_rag.schemas import ActorRequirement, Lane, MapInfo, RetrievalResult, RetrievalScore, RiskRequirements, RouteTemplate, ScenarioQuery
from roadscene_agent.semantic_trajectory_generation.composer.primitive_composer import (
    _build_actor_frenet_path,
    _bind_routes,
    _generic_geometry_thresholds,
    _routes_have_close_interaction,
    _select_route,
    compose_primitive_scenario,
)
from roadscene_agent.semantic_trajectory_generation.reuse.background_planner import plan_background_fragments
from roadscene_agent.semantic_trajectory_generation.reuse.actor_roles import build_actor_role_plan
from roadscene_agent.semantic_trajectory_generation.reuse.interaction_graph import build_interaction_graph
from roadscene_agent.semantic_trajectory_generation.reuse.registry import default_skill_registry
from roadscene_agent.semantic_trajectory_generation.reuse.scene_fragment_composer import (
    _auxiliary_risk_actor_ids,
    _extract_roundabout_exit_bearing,
    draft_scene_fragments,
    fragments_to_primitive_composition_plan,
)
from roadscene_agent.semantic_trajectory_generation.reuse.schemas import (
    ActorRole,
    ActorRolePlan,
    InteractionEdge,
    InteractionGraph,
    InteractionNode,
    OccupiedRegion,
    SceneFragment,
)
from roadscene_agent.semantic_trajectory_generation.reuse.skill_retriever import retrieve_skills
from roadscene_agent.validation_benchmark.cases import full_cases


class MockLLMClient:
    def __init__(self, responses: list[str]) -> None:
        self.responses = responses

    def messages(self, *_args, **_kwargs) -> str:
        return self.responses.pop(0)


class FakeMessage:
    def __init__(self, content: str) -> None:
        self.content = content


class FakeChatModel:
    def __init__(self, response: str) -> None:
        self.response = response

    def invoke(self, _messages):
        return FakeMessage(self.response)


class FakeStageRunner:
    def __init__(self, payloads: list[dict]) -> None:
        self.payloads = payloads
        self.results = []

    def run_json_stage(self, stage: str, prompt: str, **kwargs):
        from roadscene_agent.llm.stage_runner import LLMStageResult

        trace_dir = kwargs.get("trace_dir")
        payload = self.payloads.pop(0)
        result = LLMStageResult(
            stage=stage,
            provider="deepseek",
            model="mock-model",
            source="langchain",
            elapsed_s=0.01,
            raw_text=json.dumps(payload),
            parsed_json=payload,
            trace_files={},
        )
        if trace_dir is not None:
            trace_path = Path(trace_dir)
            trace_path.mkdir(parents=True, exist_ok=True)
            prompt_path = trace_path / f"{stage}_prompt.txt"
            raw_path = trace_path / f"{stage}_raw_response.txt"
            parsed_path = trace_path / f"{stage}_parsed.json"
            error_path = trace_path / f"{stage}_error.txt"
            prompt_path.write_text(prompt, encoding="utf-8")
            raw_path.write_text(result.raw_text, encoding="utf-8")
            parsed_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
            error_path.write_text("", encoding="utf-8")
            result.trace_files = {
                "prompt": str(prompt_path),
                "raw_response": str(raw_path),
                "parsed": str(parsed_path),
                "error": str(error_path),
            }
        self.results.append(result)
        return result


def _lane_change_expansion_payload() -> dict:
    return {
        "scenario_type": "lane_change_overtake_risk",
        "road_type_hint": "multi_lane_straight",
        "vehicle_count": 3,
        "detailed_description": (
            "Ego follows a slow leading vehicle, changes into an adjacent lane, "
            "and meets a fast target-lane vehicle near the lane-change middle."
        ),
        "actors": [
            {
                "actor_id": "ego",
                "role": "lane_change_overtaking_vehicle",
                "initial_position": "behind a slow front vehicle",
                "intended_behavior": "follow then change lane",
                "key_actions": ["follow", "lane_change"],
                "risk_role": "reference_actor",
            },
            {
                "actor_id": "npc_front",
                "role": "slow_leading_vehicle",
                "initial_position": "ahead of ego",
                "intended_behavior": "slow lane keeping",
                "key_actions": ["lane_keep"],
                "risk_role": "support_actor",
            },
            {
                "actor_id": "npc_attack",
                "role": "fast_approaching_vehicle",
                "initial_position": "target lane rear",
                "intended_behavior": "fast approach",
                "key_actions": ["fast_approach"],
                "risk_role": "risk_actor",
            },
        ],
        "timeline": [
            {
                "step": 1,
                "name": "lane change risk",
                "description": "Ego changes lane while npc_attack approaches.",
                "involved_actors": ["ego", "npc_attack"],
                "expected_time_relation": "near simultaneous",
            }
        ],
        "main_risk": "fast target-lane vehicle approaches during lane change",
        "collision_expected": False,
        "reasoning_summary": "mock langchain expansion",
    }


def _lane_change_query_payload() -> dict:
    return {
        "intent": {
            "scenario_type": "lane_change_overtake_risk",
            "required_road_types": ["multi_lane_straight"],
            "required_tags": ["synthetic", "clean", "multi_lane", "lane_change", "cut_in", "same_direction"],
            "required_topology": {"has_adjacent_lane": True},
            "actor_requirements": [
                {"role": "ego", "maneuver": "straight", "relation": None},
                {"role": "npc", "maneuver": "straight", "relation": "adjacent_lane"},
            ],
            "risk_requirements": {"target_ttc": 1.5, "min_distance": 1.2, "collision_expected": False},
            "requires_conflict_point": False,
            "semantic_text": "lane change overtake risk",
        },
        "map_generation_hint": {"road_type": "multi_lane_straight"},
        "reasoning_summary": "mock langchain query",
    }


def _roundabout_cut_in_expansion_payload() -> dict:
    return {
        "scenario_type": "cut_in",
        "road_type_hint": "roundabout",
        "vehicle_count": 5,
        "detailed_description": (
            "Ego exits a two-lane roundabout while npc_attack cuts in from the adjacent inner lane. "
            "Three background vehicles circulate or wait safely away from the conflict."
        ),
        "actors": [
            {
                "actor_id": "ego",
                "role": "roundabout_exiting_vehicle",
                "initial_position": "outer circulating lane",
                "intended_behavior": "exit the roundabout",
                "key_actions": ["route_follow", "exit"],
                "risk_role": "reference_actor",
            },
            {
                "actor_id": "npc_attack",
                "role": "cut_in_vehicle",
                "initial_position": "inner circulating lane behind ego",
                "intended_behavior": "cut in toward the same exit",
                "key_actions": ["fast_approach", "cut_in"],
                "risk_role": "risk_actor",
            },
            {
                "actor_id": "npc_bg_1",
                "role": "background_vehicle",
                "initial_position": "roundabout approach",
                "intended_behavior": "yield safely",
                "key_actions": ["route_follow"],
                "risk_role": "background_actor",
            },
            {
                "actor_id": "npc_bg_2",
                "role": "background_vehicle",
                "initial_position": "roundabout exit",
                "intended_behavior": "drive away",
                "key_actions": ["route_follow"],
                "risk_role": "background_actor",
            },
            {
                "actor_id": "npc_bg_3",
                "role": "background_vehicle",
                "initial_position": "opposite approach",
                "intended_behavior": "circulate safely",
                "key_actions": ["route_follow"],
                "risk_role": "background_actor",
            },
        ],
        "timeline": [
            {
                "step": 1,
                "name": "roundabout cut-in",
                "description": "npc_attack reaches the exit conflict slightly before ego and cuts in without collision.",
                "involved_actors": ["ego", "npc_attack"],
                "expected_time_relation": "risk before reference",
            }
        ],
        "main_risk": "dangerous cut in at roundabout exit",
        "collision_expected": False,
        "reasoning_summary": "mock roundabout cut-in expansion",
    }


def _roundabout_cut_in_query_payload() -> dict:
    return {
        "intent": {
            "scenario_type": "cut_in",
            "required_road_types": ["roundabout"],
            "required_tags": [
                "synthetic",
                "clean",
                "roundabout",
                "multi_lane",
                "cut_in",
                "lane_change",
                "same_direction",
                "exit",
            ],
            "required_topology": {"has_adjacent_lane": True},
            "actor_requirements": [
                {"role": "ego", "maneuver": "straight", "relation": None},
                {"role": "npc", "maneuver": "straight", "relation": "adjacent_lane"},
            ],
            "risk_requirements": {"target_ttc": 1.2, "min_distance": 1.0, "collision_expected": False},
            "requires_conflict_point": False,
            "semantic_text": "roundabout exit cut-in adjacent inner lane no collision",
        },
        "map_generation_hint": {"road_type": "roundabout"},
        "reasoning_summary": "mock roundabout cut-in query",
    }


def _three_arm_roundabout_merge_expansion_payload() -> dict:
    return {
        "scenario_type": "roundabout_merge_conflict",
        "road_type_hint": "roundabout",
        "vehicle_count": 4,
        "detailed_description": (
            "A three-arm roundabout has approach angle gaps of 150 degrees, 150 degrees, and 60 degrees. "
            "It is a bidirectional six-lane roundabout request, so the generated roundabout needs three usable ring lanes. "
            "Ego is already circulating near an entry, while npc_attack enters from another approach and merges close to ego. "
            "Two background vehicles use safe enter/exit routes away from the core merge interaction."
        ),
        "actors": [
            {
                "actor_id": "ego",
                "role": "roundabout_circulating_vehicle",
                "initial_position": "inside roundabout before the merge entry",
                "intended_behavior": "continue circulating through the merge area",
                "key_actions": ["roundabout_circulate", "route_follow"],
                "risk_role": "reference_actor",
            },
            {
                "actor_id": "npc_attack",
                "role": "roundabout_entering_vehicle",
                "initial_position": "entry approach on a different arm",
                "intended_behavior": "enter and merge close to ego",
                "key_actions": ["roundabout_enter", "fast_approach"],
                "risk_role": "risk_actor",
            },
            {
                "actor_id": "npc_bg_1",
                "role": "background_vehicle",
                "initial_position": "unused roundabout approach",
                "intended_behavior": "enter safely after the core interaction",
                "key_actions": ["route_follow"],
                "risk_role": "background_actor",
            },
            {
                "actor_id": "npc_bg_2",
                "role": "background_vehicle",
                "initial_position": "unused roundabout exit",
                "intended_behavior": "exit safely before the core interaction",
                "key_actions": ["route_follow"],
                "risk_role": "background_actor",
            },
        ],
        "timeline": [
            {
                "step": 1,
                "name": "roundabout entry merge conflict",
                "description": "npc_attack enters near-simultaneously with ego at the roundabout merge region.",
                "involved_actors": ["ego", "npc_attack"],
                "expected_time_relation": "near simultaneous",
            }
        ],
        "main_risk": "roundabout entering vehicle merges close to circulating ego",
        "collision_expected": False,
        "reasoning_summary": "mock three-arm roundabout merge expansion",
    }


def _three_arm_roundabout_merge_query_payload() -> dict:
    return {
        "intent": {
            "scenario_type": "roundabout_merge_conflict",
            "required_road_types": ["roundabout"],
            "required_tags": [
                "synthetic",
                "clean",
                "roundabout",
                "multi_lane",
                "lane_change",
                "merge_conflict",
                "adjacent_lane",
                "same_direction",
            ],
            "required_topology": {"has_adjacent_lane": True},
            "actor_requirements": [
                {"role": "ego", "maneuver": "straight", "relation": None},
                {"role": "npc", "maneuver": "straight", "relation": "adjacent_lane"},
            ],
            "risk_requirements": {"target_ttc": 1.5, "min_distance": 1.2, "collision_expected": False},
            "requires_conflict_point": False,
            "semantic_text": (
                "three-arm roundabout with angle gaps 150 degrees, 150 degrees, 60 degrees; "
                "bidirectional six-lane roundabout merge conflict"
            ),
        },
        "map_generation_hint": {"road_type": "roundabout"},
        "reasoning_summary": "mock live-style roundabout merge query",
    }


def test_extract_json_object_from_markdown() -> None:
    payload = extract_json_object('```json\n{"ok": true}\n```')

    assert payload == {"ok": True}


def test_detailed_scenario_description_normalizes_null_actor_strings() -> None:
    detailed = DetailedScenarioDescription.model_validate(
        {
            "scenario_type": "cut_in",
            "road_type_hint": "roundabout",
            "vehicle_count": 2,
            "detailed_description": "A cut-in scene.",
            "actors": [
                {
                    "actor_id": "npc_bg_1",
                    "role": "background_vehicle",
                    "initial_position": None,
                    "intended_behavior": None,
                    "key_actions": ["route_follow"],
                    "risk_role": None,
                }
            ],
            "timeline": [],
            "main_risk": None,
            "collision_expected": False,
        }
    )

    actor = detailed.actors[0]
    assert actor.initial_position == ""
    assert actor.intended_behavior == ""
    assert actor.risk_role == ""
    assert detailed.main_risk == ""


def test_roundabout_cut_in_query_normalizes_merge_conflict_label() -> None:
    query = ScenarioQuery(
        raw_text="roundabout exit cut-in",
        scenario_type="roundabout_merge_conflict",
        required_road_types=["roundabout"],
        required_tags=["synthetic", "clean", "roundabout", "merge_conflict", "cut_in", "multi_lane"],
        required_topology={"has_adjacent_lane": True},
        actor_requirements=[
            ActorRequirement(role="ego", maneuver="straight"),
            ActorRequirement(role="npc", maneuver="straight", relation="adjacent_lane"),
        ],
        risk_requirements=RiskRequirements(target_ttc=1.0, min_distance=0.8, collision_expected=False),
        requires_conflict_point=True,
        semantic_text="roundabout exit cut-in conflict no collision",
    )

    normalized = _normalize_llm_query(query)

    assert normalized.scenario_type == "cut_in"
    assert "merge_conflict" not in normalized.required_tags
    assert "cut_in" in normalized.required_tags
    assert normalized.requires_conflict_point is False


def test_roundabout_merge_query_removes_semantic_conflict_tag_from_hard_tags() -> None:
    query = ScenarioQuery(
        raw_text="generate a three-arm roundabout merge conflict with lane change risk",
        scenario_type="roundabout_merge_conflict",
        required_road_types=["roundabout"],
        required_tags=[
            "synthetic",
            "clean",
            "roundabout",
            "multi_lane",
            "lane_change",
            "merge_conflict",
            "adjacent_lane",
            "same_direction",
        ],
        required_topology={"has_adjacent_lane": True},
        actor_requirements=[
            ActorRequirement(role="ego", maneuver="straight"),
            ActorRequirement(role="npc", maneuver="straight", relation="adjacent_lane"),
        ],
        risk_requirements=RiskRequirements(target_ttc=1.5, min_distance=1.2, collision_expected=False),
        requires_conflict_point=False,
        semantic_text="roundabout merge conflict; two vehicles approach the entry merge area",
    )

    normalized = _normalize_llm_query(query)

    assert normalized.scenario_type == "roundabout_merge_conflict"
    assert "merge_conflict" not in normalized.required_tags
    assert {"synthetic", "clean", "roundabout", "merge", "adjacent_lane"} <= set(normalized.required_tags)
    assert normalized.required_topology["has_adjacent_lane"] is True
    assert normalized.requires_conflict_point is False


def test_live_curve_opposite_intrusion_query_normalizes_soft_constraints_for_retrieval() -> None:
    query = ScenarioQuery(
        raw_text="bidirectional curved road with oncoming vehicle drifting into ego lane",
        scenario_type="opposite_direction_conflict",
        required_road_types=["curve_road"],
        required_tags=["synthetic", "clean"],
        required_topology={"has_adjacent_lane": False, "has_opposite_lane": True},
        actor_requirements=[
            ActorRequirement(role="ego", maneuver="straight"),
            ActorRequirement(role="npc", maneuver="straight", relation="opposite_direction"),
        ],
        risk_requirements=RiskRequirements(target_ttc=1.0, min_distance=0.5, collision_expected=True),
        requires_conflict_point=True,
        semantic_text="bidirectional curve road; oncoming vehicle drifts into ego lane; opposite direction conflict",
    )

    normalized = _normalize_llm_query(query)

    assert normalized.required_road_types == ["curve_road"]
    assert {"synthetic", "clean", "curve", "bidirectional", "opposite_direction"} <= set(normalized.required_tags)
    assert "has_adjacent_lane" not in normalized.required_topology
    assert "has_opposite_lane" not in normalized.required_topology
    assert normalized.requires_conflict_point is False
    assert normalized.risk_requirements.collision_expected is False
    assert normalized.risk_requirements.target_ttc == 1.5
    assert normalized.risk_requirements.min_distance == 1.2


def test_curve_original_request_overrides_hallucinated_t_intersection_expansion() -> None:
    query = ScenarioQuery(
        raw_text=(
            "生成一个双向弯道场景：对向车辆在弯道中短暂侵入主车车道。\n\n"
            "Expanded scenario description: At a T-intersection, ego turns left and an oncoming vehicle approaches."
        ),
        scenario_type="left_turn_conflict",
        required_road_types=["t_intersection"],
        required_tags=["synthetic", "clean", "intersection", "t_intersection", "left_turn", "straight"],
        required_topology={"has_left_turn_lane": True, "has_opposite_straight_lane": True},
        actor_requirements=[
            ActorRequirement(role="ego", maneuver="left_turn"),
            ActorRequirement(role="npc", maneuver="straight", relation="opposite_direction"),
        ],
        risk_requirements=RiskRequirements(target_ttc=1.5, min_distance=2.0, collision_expected=False),
        requires_conflict_point=True,
        semantic_text="T-intersection left turn conflict",
    )

    normalized = _normalize_llm_query(query)

    assert normalized.scenario_type == "opposite_direction_conflict"
    assert normalized.required_road_types == ["curve_road"]
    assert {"curve", "bidirectional", "opposite_direction"} <= set(normalized.required_tags)
    assert normalized.actor_requirements[0].maneuver == "straight"
    assert normalized.requires_conflict_point is False


def test_roundabout_generic_geometry_thresholds_allow_roundabout_exit_radius() -> None:
    map_info = MapInfo(map_id="roundabout_threshold", road_type="roundabout")

    max_curvature, max_lateral_acc = _generic_geometry_thresholds(map_info)

    assert max_curvature >= 1.2
    assert max_lateral_acc >= 80.0


def test_roundabout_exit_cut_in_plan_uses_low_speed_for_inner_cut_in_vehicle() -> None:
    core = SceneFragment(
        fragment_id="core_roundabout",
        skill_name="roundabout_merge_conflict",
        fragment_type="dangerous",
        actors=["ego", "npc_attack"],
        interaction_edge_id="edge_1",
        route_sources={"ego": "unused_roundabout_exit_route", "npc_attack": "unused_roundabout_circulate_route"},
        occupied_region=OccupiedRegion(owner="core_roundabout", priority="core_dangerous", lanes=[], conflict_points=[]),
        anchor_plan={},
        primitive_plan={"interaction_type": "roundabout_merge_conflict"},
        timing_plan={},
    )
    graph = InteractionGraph(
        scenario_id="roundabout_low_speed",
        nodes=[
            InteractionNode(actor_id="ego", role="ego", semantic_role="roundabout_exit_vehicle"),
            InteractionNode(actor_id="npc_attack", role="risk_actor", semantic_role="inner_cut_in_vehicle"),
        ],
        edges=[
            InteractionEdge(
                edge_id="edge_1",
                actors=["ego", "npc_attack"],
                interaction_type="roundabout_merge_conflict",
                priority="dangerous",
                target_ttc=1.5,
                target_min_distance=1.2,
                temporal_rule={"arrival_relation": "risk_before_reference"},
            )
        ],
    )

    plan = fragments_to_primitive_composition_plan([core], graph, "roundabout")

    risk_actor = next(actor for actor in plan.actors if actor.actor_id == "npc_attack")
    assert risk_actor.target_speed <= 5.5
    assert risk_actor.primitive_sequence[0].primitive == "cut_in"


def test_live_freeway_cut_in_query_removes_behavior_tag_that_is_not_map_hard_tag() -> None:
    query = ScenarioQuery(
        raw_text="freeway mainline cut-in risk",
        scenario_type="cut_in",
        required_road_types=["freeway_mainline"],
        required_tags=["synthetic", "clean", "multi_lane", "cut_in", "same_direction"],
        required_topology={"has_adjacent_lane": True},
        actor_requirements=[
            ActorRequirement(role="ego", maneuver="straight"),
            ActorRequirement(role="npc", maneuver="straight", relation="adjacent_lane"),
        ],
        risk_requirements=RiskRequirements(target_ttc=1.0, min_distance=1.0, collision_expected=False),
        requires_conflict_point=False,
        semantic_text="risk vehicle cuts in from adjacent lane on a freeway mainline",
    )

    normalized = _normalize_llm_query(query)

    assert normalized.required_road_types == ["freeway_mainline"]
    assert "cut_in" not in normalized.required_tags
    assert {"synthetic", "clean", "freeway", "freeway_mainline", "multi_lane", "same_direction", "lane_change"} <= set(
        normalized.required_tags
    )
    assert normalized.required_topology == {"has_adjacent_lane": True}


def test_live_ramp_merge_query_corrects_mainline_hint_to_ramp_map() -> None:
    query = ScenarioQuery(
        raw_text="freeway ramp merge conflict where a ramp vehicle merges into the mainline near ego",
        scenario_type="merge_conflict",
        required_road_types=["freeway_mainline"],
        required_tags=["synthetic", "clean", "merge", "adjacent_lane", "multi_lane", "same_direction"],
        required_topology={"has_adjacent_lane": True},
        actor_requirements=[
            ActorRequirement(role="ego", maneuver="straight"),
            ActorRequirement(role="npc", maneuver="straight", relation="adjacent_lane"),
        ],
        risk_requirements=RiskRequirements(target_ttc=0.8, min_distance=1.0, collision_expected=True),
        requires_conflict_point=True,
        semantic_text="on-ramp from the right merges into the freeway; ramp vehicle merges into ego lane",
    )

    normalized = _normalize_llm_query(query)

    assert normalized.required_road_types == ["freeway_ramp"]
    assert {"synthetic", "clean", "freeway", "freeway_ramp", "ramp", "merge", "same_direction"} <= set(
        normalized.required_tags
    )
    assert normalized.required_topology == {"has_merge_area": True, "has_ramp": True}
    assert normalized.requires_conflict_point is True


def test_live_ramp_merge_query_overrides_rear_end_mainline_misclassification() -> None:
    query = ScenarioQuery(
        raw_text=(
            "Generate a freeway ramp merge conflict scene where a ramp vehicle merges into the mainline near ego.\n\n"
            "Expanded scenario description: the merge creates a rear-end-like small gap on a three-lane freeway."
        ),
        scenario_type="rear_end_risk",
        required_road_types=["freeway_mainline"],
        required_tags=["freeway", "mainline", "multi_lane", "same_direction"],
        required_topology={},
        actor_requirements=[
            ActorRequirement(role="ego", maneuver="straight", relation="leading_vehicle"),
            ActorRequirement(role="npc", maneuver="straight", relation="same_lane_rear_vehicle"),
        ],
        risk_requirements=RiskRequirements(target_ttc=0.5, min_distance=0.6, collision_expected=False),
        requires_conflict_point=False,
        semantic_text="freeway_mainline rear-end same-lane following risk",
    )

    normalized = _normalize_llm_query(query)

    assert normalized.scenario_type == "merge_conflict"
    assert normalized.required_road_types == ["freeway_ramp"]
    assert {"freeway_ramp", "ramp", "merge"} <= set(normalized.required_tags)
    assert normalized.required_topology == {"has_merge_area": True, "has_ramp": True}


def test_live_freeway_original_request_overrides_hallucinated_intersection_expansion() -> None:
    query = ScenarioQuery(
        raw_text=(
            "Generate a 4 vehicle freeway mainline cut-in risk scene.\n\n"
            "Expanded scenario description:\nAt a signalized T-intersection, ego turns left and npc runs red light."
        ),
        scenario_type="left_turn_conflict",
        required_road_types=["t_intersection"],
        required_tags=["synthetic", "clean", "intersection", "t_intersection", "left_turn", "straight"],
        required_topology={"has_left_turn_lane": True},
        actor_requirements=[
            ActorRequirement(role="ego", maneuver="left_turn"),
            ActorRequirement(role="npc", maneuver="straight", relation="cross_traffic"),
        ],
        risk_requirements=RiskRequirements(target_ttc=1.0, min_distance=0.5, collision_expected=False),
        requires_conflict_point=True,
        semantic_text="hallucinated t-intersection",
    )

    normalized = _normalize_llm_query(query)

    assert normalized.scenario_type == "cut_in"
    assert normalized.required_road_types == ["freeway_mainline"]
    assert "t_intersection" not in normalized.required_tags
    assert normalized.requires_conflict_point is False


def test_original_lane_change_request_overrides_hallucinated_intersection_expansion() -> None:
    query = ScenarioQuery(
        raw_text=(
            "Generate a three-vehicle multi-lane straight-road scene: ego follows a slow vehicle, "
            "changes lane to overtake, and a fast vehicle approaches from behind in the target lane.\n\n"
            "Expanded scenario description:\nAt a T-intersection, ego turns left and an oncoming SUV approaches."
        ),
        scenario_type="left_turn_conflict",
        required_road_types=["t_intersection"],
        required_tags=["synthetic", "clean", "intersection", "t_intersection", "left_turn"],
        required_topology={"has_left_turn_lane": True},
        actor_requirements=[
            ActorRequirement(role="ego", maneuver="left_turn"),
            ActorRequirement(role="npc", maneuver="straight", relation="opposite_direction"),
        ],
        risk_requirements=RiskRequirements(target_ttc=1.0, min_distance=1.0, collision_expected=True),
        requires_conflict_point=True,
        semantic_text="hallucinated T-intersection conflict",
    )

    normalized = _normalize_llm_query(query)

    assert normalized.scenario_type == "lane_change_overtake_risk"
    assert normalized.required_road_types == ["multi_lane_straight"]
    assert normalized.required_topology == {"has_adjacent_lane": True}
    assert normalized.requires_conflict_point is False
    assert normalized.risk_requirements.collision_expected is False


def test_live_asymmetric_y_turn_conflict_normalizes_risk_actor_to_executable_straight_route() -> None:
    query = ScenarioQuery(
        raw_text="150 degree, 150 degree, 60 degree asymmetric Y intersection with ego turning and oblique vehicle impact",
        scenario_type="left_turn_conflict",
        required_road_types=["t_intersection"],
        required_tags=["synthetic", "clean", "intersection", "t_intersection", "left_turn", "three_way"],
        required_topology={"has_left_turn_lane": True, "intersection_type": "t_intersection"},
        actor_requirements=[
            ActorRequirement(role="ego", maneuver="left_turn"),
            ActorRequirement(role="npc", maneuver="left_turn", relation="cross_traffic"),
        ],
        risk_requirements=RiskRequirements(target_ttc=2.0, min_distance=1.5, collision_expected=True),
        requires_conflict_point=True,
        semantic_text="Asymmetric Y-shaped three-way intersection with angles 150, 150, and 60.",
    )

    normalized = _normalize_llm_query(query)

    assert normalized.required_road_types == ["t_intersection"]
    assert normalized.actor_requirements[1].maneuver == "straight"
    assert normalized.actor_requirements[1].relation in {"cross_traffic", "opposite_direction"}
    assert "three_way" in normalized.required_tags


def test_curve_background_planner_uses_only_straight_route_sources() -> None:
    fragments = plan_background_fragments(
        scenario_id="curve_background",
        background_actor_ids=["npc_bg_1", "npc_bg_2"],
        road_type="curve_road",
    )

    assert fragments
    assert set(fragments[0].route_sources.values()) == {"unused_straight_route"}


def test_merge_conflict_query_takes_priority_over_rear_end_language_in_detailed_description() -> None:
    role_plan = ActorRolePlan(
        scenario_id="merge_priority",
        vehicle_count=2,
        actors=[
            ActorRole(actor_id="ego", role="ego", semantic_role="mainline_vehicle"),
            ActorRole(actor_id="npc_attack", role="risk_actor", semantic_role="merging_vehicle"),
        ],
    )
    detailed = DetailedScenarioDescription(
        scenario_type="rear_end_risk",
        detailed_description="The merging car enters directly in front of ego, creating a rear-end-like small gap.",
        main_risk="rear-end risk after ramp vehicle cuts in",
        collision_expected=False,
    )
    query = ScenarioQuery(
        raw_text="freeway ramp merge conflict",
        scenario_type="merge_conflict",
        required_road_types=["freeway_ramp"],
        risk_requirements=RiskRequirements(target_ttc=1.5, min_distance=1.2, collision_expected=False),
    )

    graph = build_interaction_graph("merge_priority", role_plan, detailed, query)

    core = graph.edges[0]
    assert core.interaction_type == "merge_conflict"


def test_opposite_direction_conflict_takes_priority_over_cut_in_words_on_curve() -> None:
    role_plan = ActorRolePlan(
        scenario_id="curve_intrusion_priority",
        vehicle_count=2,
        actors=[
            ActorRole(actor_id="ego", role="ego", semantic_role="straight_vehicle"),
            ActorRole(actor_id="npc_attack", role="risk_actor", semantic_role="lane_intruder"),
        ],
    )
    detailed = DetailedScenarioDescription(
        scenario_type="cut_in",
        road_type_hint="curve_road",
        detailed_description="The lane intruder drifts across the centerline on a bidirectional curve.",
        main_risk="oncoming lane intruder cut_in risk on the curve",
        collision_expected=False,
    )
    query = ScenarioQuery(
        raw_text="bidirectional curved road with oncoming vehicle intrusion",
        scenario_type="opposite_direction_conflict",
        required_road_types=["curve_road"],
        required_tags=["curve", "bidirectional", "opposite_direction"],
        risk_requirements=RiskRequirements(target_ttc=1.5, min_distance=1.2, collision_expected=False),
    )

    graph = build_interaction_graph("curve_intrusion_priority", role_plan, detailed, query)

    assert graph.edges[0].interaction_type == "opposite_intrusion"


def test_llm_map_query_plan_accepts_null_required_topology_as_empty_dict() -> None:
    plan = LLMMapQueryPlan.model_validate(
        {
            "intent": {
                "scenario_type": "left_turn_conflict",
                "required_road_types": ["t_intersection"],
                "required_tags": ["synthetic", "clean", "intersection"],
                "required_topology": None,
                "actor_requirements": [{"role": "ego", "maneuver": "left_turn"}],
                "risk_requirements": {"collision_expected": True},
                "requires_conflict_point": True,
                "semantic_text": "asymmetric Y intersection left turn conflict",
            },
            "map_generation_hint": {"road_type": "t_intersection"},
        }
    )

    assert plan.intent.required_topology == {}


def test_map_constraints_prefer_single_required_road_type_over_expansion_hallucination() -> None:
    query = ScenarioQuery(
        raw_text=(
            "生成一个双向弯道场景。\n\n"
            "Expanded scenario description: the curved road forms the stem of a T-intersection."
        ),
        scenario_type="opposite_direction_conflict",
        required_road_types=["curve_road"],
        required_tags=["curve", "bidirectional", "opposite_direction"],
        semantic_text="two-way curved road oncoming intrusion",
    )

    constraints = _map_constraints_from_override(query, None)

    assert constraints.road_type == "curve_road"


def test_opposite_intrusion_primitive_plan_uses_geometry_stable_intrusion_ratio() -> None:
    map_info = _bidirectional_curve_map_info()
    retrieval_result = RetrievalResult(
        map_info=map_info,
        score=RetrievalScore(total=1.0, topology=1.0, tags=1.0, semantic=1.0, route_feasibility=1.0, map_quality=1.0),
        route_candidates=map_info.route_templates,
    )
    query = ScenarioQuery(
        raw_text="curve opposite intrusion",
        scenario_type="opposite_direction_conflict",
        required_road_types=["curve_road"],
        risk_requirements=RiskRequirements(target_ttc=1.5, min_distance=1.2, collision_expected=False),
    )
    detailed = DetailedScenarioDescription(
        scenario_type="opposite_intrusion",
        road_type_hint="curve_road",
        vehicle_count=2,
        detailed_description="An oncoming vehicle intrudes into ego lane on a curve.",
        actors=[
            {
                "actor_id": "ego",
                "role": "curve_following_vehicle",
                "initial_position": "forward curve lane",
                "intended_behavior": "route follow",
                "key_actions": ["route_follow"],
                "risk_role": "reference_actor",
            },
            {
                "actor_id": "npc_attack",
                "role": "oncoming_intrusion_vehicle",
                "initial_position": "opposite curve lane",
                "intended_behavior": "intrude toward ego lane then recover",
                "key_actions": ["route_follow", "intrusion", "recover"],
                "risk_role": "risk_actor",
            },
        ],
        main_risk="opposite intrusion",
        collision_expected=False,
    )

    role_plan = build_actor_role_plan("intrusion_ratio_case", detailed, query)
    graph = build_interaction_graph("intrusion_ratio_case", role_plan, detailed, query)
    skill_report = retrieve_skills(graph, map_info, retrieval_result)
    fragments = draft_scene_fragments("intrusion_ratio_case", role_plan, graph, skill_report, retrieval_result)
    primitive_plan = fragments_to_primitive_composition_plan(fragments, graph, map_info.road_type)

    intrusion_step = primitive_plan.actors[1].primitive_sequence[0]
    assert 0.3 <= intrusion_step.parameters["intrusion_ratio"] <= 0.36


def test_apply_risk_override_forces_benchmark_collision_expectation() -> None:
    query = ScenarioQuery(
        raw_text="lane change near miss",
        scenario_type="lane_change_overtake_risk",
        risk_requirements=RiskRequirements(target_ttc=1.5, min_distance=1.2, collision_expected=True),
    )
    detailed = DetailedScenarioDescription(
        scenario_type="lane_change_overtake_risk",
        detailed_description="The LLM overstates this as a collision.",
        collision_expected=True,
    )

    fixed_query, fixed_detailed = _apply_risk_override(query, detailed, {"collision_expected": False})

    assert fixed_query.risk_requirements.collision_expected is False
    assert fixed_detailed.collision_expected is False


def test_parse_query_with_llm_mock() -> None:
    client = MockLLMClient(
        [
            json.dumps(
                {
                    "intent": {
                        "scenario_type": "lane_change_overtake_risk",
                        "required_road_types": ["multi_lane_straight"],
                        "required_tags": ["synthetic", "clean", "multi_lane", "lane_change", "cut_in", "same_direction"],
                        "required_topology": {"has_adjacent_lane": True},
                        "actor_requirements": [
                            {"role": "ego", "maneuver": "straight", "relation": None},
                            {"role": "npc", "maneuver": "straight", "relation": "adjacent_lane"},
                        ],
                        "risk_requirements": {"target_ttc": 1.5, "min_distance": 1.2, "collision_expected": False},
                        "requires_conflict_point": False,
                        "semantic_text": "lane change overtake risk",
                    },
                    "map_generation_hint": {"road_type": "multi_lane_straight"},
                    "reasoning_summary": "mocked",
                }
            )
        ]
    )

    query, metadata = parse_query_with_llm_or_rules("ego changes lane to overtake; fast vehicle approaches", client=client, use_llm=True)

    assert metadata.source == "llm"
    assert query.scenario_type == "lane_change_overtake_risk"
    assert query.required_road_types == ["multi_lane_straight"]


def test_llm_runtime_config_loads_defaults_and_cli_overrides(tmp_path: Path, monkeypatch) -> None:
    from roadscene_agent.llm.config import load_llm_runtime_config

    monkeypatch.setenv("DEEPSEEK_API_KEY", "test-key")
    config_path = tmp_path / "llm_config.json"
    config_path.write_text(
        json.dumps(
            {
                "default_provider": "deepseek",
                "providers": {
                    "deepseek": {
                        "provider_type": "openai_compatible",
                        "base_url": "https://api.deepseek.com/v1",
                        "api_key_env": "DEEPSEEK_API_KEY",
                        "model": "deepseek-chat",
                        "timeout_s": 90,
                        "streaming": False,
                        "max_tokens": 1024,
                        "temperature": 0.2,
                    }
                },
            }
        ),
        encoding="utf-8",
    )

    runtime = load_llm_runtime_config(
        config_path=config_path,
        provider="deepseek",
        model="deepseek-reasoner",
        timeout_s=120,
        streaming=True,
    )
    selected = runtime.selected_provider()

    assert runtime.provider == "deepseek"
    assert selected.model == "deepseek-reasoner"
    assert selected.timeout_s == 120
    assert selected.streaming is True
    assert selected.api_key == "test-key"


def test_llm_runtime_config_reuses_claude_code_env_as_openai_compatible(monkeypatch) -> None:
    from roadscene_agent.llm.config import load_llm_runtime_config

    monkeypatch.delenv("DEEPSEEK_API_KEY", raising=False)
    monkeypatch.delenv("DEEPSEEK_MODEL", raising=False)
    monkeypatch.delenv("DEEPSEEK_BASE_URL", raising=False)
    monkeypatch.setenv("ANTHROPIC_AUTH_TOKEN", "test-anthropic-token")
    monkeypatch.setenv("ANTHROPIC_BASE_URL", "https://api.deepseek.com/anthropic")
    monkeypatch.setenv("ANTHROPIC_MODEL", "deepseek-v4-pro[1m]")

    runtime = load_llm_runtime_config()
    selected = runtime.selected_provider()

    assert runtime.provider == "deepseek"
    assert selected.provider_type == "openai_compatible"
    assert selected.base_url == "https://api.deepseek.com/v1"
    assert selected.api_key_env == "DEEPSEEK_API_KEY"
    assert selected.api_key_env_fallbacks == ("ANTHROPIC_AUTH_TOKEN",)
    assert selected.api_key == "test-anthropic-token"
    assert selected.model == "deepseek-v4-pro"


def test_stage_runner_writes_trace_for_mock_langchain(tmp_path: Path, monkeypatch) -> None:
    from roadscene_agent.llm.config import LLMProviderConfig, LLMRuntimeConfig
    from roadscene_agent.llm.stage_runner import LLMStageRunner

    monkeypatch.setenv("DEEPSEEK_API_KEY", "test-key")
    runtime = LLMRuntimeConfig(
        provider="deepseek",
        providers={
            "deepseek": LLMProviderConfig(
                name="deepseek",
                provider_type="openai_compatible",
                base_url="https://api.deepseek.com/v1",
                api_key_env="DEEPSEEK_API_KEY",
                model="deepseek-chat",
                timeout_s=30,
                streaming=False,
                max_tokens=512,
                temperature=0.0,
            )
        },
    )
    runner = LLMStageRunner(
        runtime,
        chat_model_factory=lambda _provider: FakeChatModel('{"ok": true}'),
    )

    result = runner.run_json_stage("unit_stage", "Return JSON", trace_dir=tmp_path)

    assert result.source == "langchain"
    assert result.parsed_json == {"ok": True}
    assert Path(result.trace_files["prompt"]).read_text(encoding="utf-8") == "Return JSON"
    assert json.loads(Path(result.trace_files["parsed"]).read_text(encoding="utf-8")) == {"ok": True}
    assert Path(result.trace_files["error"]).read_text(encoding="utf-8") == ""


def test_stage_runner_falls_back_to_lightweight_client(tmp_path: Path, monkeypatch) -> None:
    from roadscene_agent.llm.config import LLMProviderConfig, LLMRuntimeConfig
    from roadscene_agent.llm.stage_runner import LLMStageRunner

    monkeypatch.setenv("DEEPSEEK_API_KEY", "test-key")
    runtime = LLMRuntimeConfig(
        provider="deepseek",
        providers={
            "deepseek": LLMProviderConfig(
                name="deepseek",
                provider_type="openai_compatible",
                base_url="https://api.deepseek.com/v1",
                api_key_env="DEEPSEEK_API_KEY",
                model="deepseek-chat",
            )
        },
    )
    runner = LLMStageRunner(
        runtime,
        lightweight_client=MockLLMClient(['{"fallback": true}']),
        chat_model_factory=lambda _provider: (_ for _ in ()).throw(RuntimeError("langchain unavailable")),
    )

    result = runner.run_json_stage("fallback_stage", "Return JSON", trace_dir=tmp_path)

    assert result.source == "client_fallback"
    assert result.parsed_json == {"fallback": True}
    assert "langchain unavailable" in (result.fallback_reason or "")
    assert Path(result.trace_files["error"]).read_text(encoding="utf-8")


def test_stage_runner_no_langchain_uses_lightweight_client(tmp_path: Path, monkeypatch) -> None:
    from roadscene_agent.llm.config import LLMProviderConfig, LLMRuntimeConfig
    from roadscene_agent.llm.stage_runner import LLMStageRunner

    monkeypatch.setenv("DEEPSEEK_API_KEY", "test-key")
    runtime = LLMRuntimeConfig(
        provider="deepseek",
        use_langchain=False,
        providers={
            "deepseek": LLMProviderConfig(
                name="deepseek",
                provider_type="openai_compatible",
                base_url="https://api.deepseek.com/v1",
                api_key_env="DEEPSEEK_API_KEY",
                model="deepseek-chat",
            )
        },
    )
    runner = LLMStageRunner(
        runtime,
        lightweight_client=MockLLMClient(['{"client": true}']),
        chat_model_factory=lambda _provider: (_ for _ in ()).throw(AssertionError("LangChain should be disabled")),
    )

    result = runner.run_json_stage("no_langchain_stage", "Return JSON", trace_dir=tmp_path)

    assert result.source == "client"
    assert result.parsed_json == {"client": True}


def test_interactive_cli_accepts_langchain_options() -> None:
    parser = build_parser()
    args = parser.parse_args(
        [
            "scenario",
            "--llm-config",
            "configs/llm_config.json",
            "--provider",
            "deepseek",
            "--model",
            "deepseek-chat",
            "--stream-llm",
            "--no-langchain",
            "--no-open-image",
            "--timeout-s",
            "120",
        ]
    )

    assert args.llm_config == "configs/llm_config.json"
    assert args.provider == "deepseek"
    assert args.model == "deepseek-chat"
    assert args.stream_llm is True
    assert args.no_langchain is True
    assert args.no_open_image is True
    assert args.timeout_s == 120


def test_interactive_cli_prefers_visualization_png_for_auto_open(tmp_path: Path) -> None:
    visualization = tmp_path / "visualization.png"
    temporal = tmp_path / "temporal_visualization.png"
    visualization.write_bytes(b"png")
    temporal.write_bytes(b"png")
    result = PipelineResult(
        request="scenario",
        scenario_id="scenario",
        status="ok",
        output_dir=str(tmp_path),
        query_source="rules",
        generation={
            "visualization_path": str(visualization),
            "temporal_visualization_path": str(temporal),
        },
    )

    assert _preferred_png_path(result) == visualization


def test_interactive_cli_falls_back_to_temporal_png_for_auto_open(tmp_path: Path) -> None:
    temporal = tmp_path / "temporal_visualization.png"
    temporal.write_bytes(b"png")
    result = PipelineResult(
        request="scenario",
        scenario_id="scenario",
        status="ok",
        output_dir=str(tmp_path),
        query_source="rules",
        generation={
            "visualization_path": str(tmp_path / "missing.png"),
            "temporal_visualization_path": str(temporal),
        },
    )

    assert _preferred_png_path(result) == temporal


def test_interactive_cli_does_not_auto_open_failed_generation(tmp_path: Path) -> None:
    visualization = tmp_path / "visualization.png"
    visualization.write_bytes(b"png")
    result = PipelineResult(
        request="scenario",
        scenario_id="scenario",
        status="map_retrieval_failed",
        output_dir=str(tmp_path),
        query_source="rules",
        generation={"visualization_path": str(visualization)},
    )

    assert _preferred_png_path(result) is None


def test_parse_query_falls_back_for_chinese_lane_change() -> None:
    query, metadata = parse_query_with_llm_or_rules(
        "主车跟随慢车后向左变道超车，目标车道后方快车接近形成风险",
        use_llm=False,
    )

    assert metadata.source == "rules"
    assert query.scenario_type == "lane_change_overtake_risk"


def test_scenario_expander_rule_fallback_for_t_intersection() -> None:
    detailed, metadata = expand_scenario_with_llm_or_rules(
        "我需要生成一个有四辆车，在T字路口，主车从左向右转弯之后，被对向车撞击的场景",
        use_llm=False,
    )

    assert metadata.source == "rules"
    assert detailed.scenario_type == "turn_vs_straight_collision"
    assert detailed.road_type_hint == "t_intersection"
    assert detailed.vehicle_count == 4
    assert detailed.collision_expected is True


def test_skill_registry_marks_metadata_only_as_not_executable() -> None:
    registry = default_skill_registry()
    metadata_only = {skill.skill_name for skill in registry if skill.status == "metadata_only"}
    executable = {skill.skill_name for skill in registry if skill.status == "executable"}

    assert "rear_end_risk" not in metadata_only
    assert {"cut_in_risk", "left_turn_vs_straight_conflict", "lane_change_overtake_risk", "merge_conflict"} <= executable
    assert "rear_end_risk" in executable


def test_rear_end_rule_fallback_builds_executable_fragment_plan() -> None:
    detailed, _metadata = expand_scenario_with_llm_or_rules(
        "multi lane straight road front vehicle suddenly brakes and the rear vehicle creates a rear-end collision risk",
        use_llm=False,
    )
    query = ScenarioQuery(
        raw_text=detailed.detailed_description,
        scenario_type="rear_end_risk",
        required_road_types=["multi_lane_straight"],
        required_tags=["multi_lane", "straight"],
        risk_requirements=RiskRequirements(target_ttc=0.5, min_distance=0.6, collision_expected=True),
    )
    map_info = MapInfo(
        map_id="rear_end_map",
        road_type="multi_lane_straight",
        tags=["synthetic", "clean", "multi_lane", "straight"],
        route_templates=[
            RouteTemplate(name="main_0", maneuver="straight", lane_sequence=["main_0"]),
            RouteTemplate(name="main_1", maneuver="straight", lane_sequence=["main_1"]),
        ],
    )
    retrieval = RetrievalResult(
        map_info=map_info,
        score=RetrievalScore(total=1.0, topology=1.0, tags=1.0, semantic=1.0, route_feasibility=1.0, map_quality=1.0),
        route_candidates=map_info.route_templates,
        conflict_points=[],
    )
    role_plan = build_actor_role_plan("rear_end_fragments", detailed, query)
    graph = build_interaction_graph("rear_end_fragments", role_plan, detailed, query)
    skill_report = retrieve_skills(graph, map_info, retrieval)
    fragments = draft_scene_fragments("rear_end_fragments", role_plan, graph, skill_report, retrieval)
    primitive_plan = fragments_to_primitive_composition_plan(fragments, graph, map_info.road_type)

    assert detailed.scenario_type == "rear_end_risk"
    assert graph.edges[0].interaction_type == "rear_end_risk"
    assert skill_report.items[0].skill_name == "rear_end_risk"
    assert skill_report.items[0].executable is True
    assert primitive_plan.supported is True
    assert primitive_plan.scenario_type == "rear_end_risk"
    assert primitive_plan.interactions[0].arrival_order == "risk_after_reference"


def test_right_turn_rear_end_expansion_preserves_rear_end_interaction() -> None:
    detailed, _metadata = expand_scenario_with_llm_or_rules(
        "ego makes a right turn at a four-way intersection and is rear-ended after the turn",
        use_llm=False,
    )
    query = ScenarioQuery(raw_text=detailed.detailed_description, scenario_type="right_turn_rear_end")
    role_plan = build_actor_role_plan("right_turn_rear_end_roles", detailed, query)
    graph = build_interaction_graph("right_turn_rear_end_roles", role_plan, detailed, query)

    assert detailed.scenario_type == "rear_end_risk"
    assert detailed.road_type_hint == "four_way_intersection"
    assert graph.edges[0].interaction_type == "rear_end_risk"


def test_roundabout_entry_merge_expansion_prefers_roundabout_executable_interaction() -> None:
    detailed, _metadata = expand_scenario_with_llm_or_rules(
        "\u5165\u73af\u8f66\u8f86\u4e0e\u73af\u5185\u8f66\u8f86\u5728\u5165\u53e3\u53d1\u751f\u6c47\u5165\u51b2\u7a81\u3002",
        use_llm=False,
    )

    assert detailed.road_type_hint == "roundabout"
    assert detailed.scenario_type == "cut_in"
    assert "roundabout" in detailed.detailed_description.lower()


def test_roundabout_query_overrides_map_aware_turn_vs_straight_misclassification() -> None:
    detailed = DetailedScenarioDescription(
        scenario_type="turn_vs_straight_collision",
        road_type_hint="roundabout",
        vehicle_count=3,
        detailed_description="Ego exits a roundabout across an adjacent circulating vehicle while a follower approaches.",
        main_risk="turn versus straight collision at a roundabout exit followed by a rear-end risk",
        collision_expected=True,
    )
    query = ScenarioQuery(
        raw_text="three vehicles collide near a roundabout exit",
        scenario_type="roundabout_merge_conflict",
        required_road_types=["roundabout"],
        required_tags=["roundabout", "merge", "adjacent_lane"],
        risk_requirements=RiskRequirements(target_ttc=1.0, min_distance=0.6, collision_expected=True),
    )
    role_plan = ActorRolePlan(
        scenario_id="roundabout_query_priority",
        vehicle_count=3,
        actors=[
            ActorRole(actor_id="ego", role="ego", semantic_role="turning_vehicle"),
            ActorRole(actor_id="npc_attack", role="risk_actor", semantic_role="straight_conflict_vehicle"),
            ActorRole(actor_id="npc_attack2", role="risk_actor", semantic_role="following_vehicle"),
        ],
        core_actor_ids=["ego", "npc_attack", "npc_attack2"],
    )

    graph = build_interaction_graph("roundabout_query_priority", role_plan, detailed, query)

    core_edge = next(edge for edge in graph.edges if edge.priority == "dangerous")
    assert core_edge.interaction_type == "roundabout_merge_conflict"
    assert core_edge.actors == ["ego", "npc_attack"]


def test_intersection_turn_conflict_overrides_oncoming_intrusion_wording() -> None:
    detailed = DetailedScenarioDescription(
        scenario_type="turn_vs_straight_collision",
        road_type_hint="t_intersection",
        vehicle_count=3,
        detailed_description="Ego turns left while an oncoming vehicle crosses the junction.",
        main_risk="left-turning ego collides with an oncoming straight vehicle at the intersection center",
        collision_expected=True,
    )
    query = ScenarioQuery(
        raw_text="three vehicles enter a T intersection from different approaches",
        scenario_type="left_turn_conflict",
        required_road_types=["t_intersection"],
        requires_conflict_point=True,
    )
    role_plan = ActorRolePlan(
        scenario_id="intersection_turn_priority",
        vehicle_count=3,
        actors=[
            ActorRole(actor_id="ego", role="ego", semantic_role="turning_vehicle"),
            ActorRole(actor_id="npc_attack1", role="risk_actor", semantic_role="straight_conflict_vehicle"),
            ActorRole(actor_id="npc_attack2", role="risk_actor", semantic_role="crossing_vehicle"),
        ],
        core_actor_ids=["ego", "npc_attack1", "npc_attack2"],
    )

    graph = build_interaction_graph("intersection_turn_priority", role_plan, detailed, query)

    core_edge = next(edge for edge in graph.edges if edge.priority == "dangerous")
    assert core_edge.interaction_type == "left_turn_vs_straight_conflict"


def test_map_aware_refinement_preserves_requested_vehicle_count_and_risk_actors() -> None:
    initial = DetailedScenarioDescription(
        scenario_type="left_turn_conflict",
        road_type_hint="t_intersection",
        vehicle_count=6,
        detailed_description="Three core vehicles enter from different arms and three background vehicles stay safe.",
        actors=[
            {"actor_id": "ego", "role": "turning_vehicle", "risk_role": "reference_actor"},
            {"actor_id": "npc_attack1", "role": "crossing_vehicle", "risk_role": "risk_actor"},
            {"actor_id": "npc_attack2", "role": "crossing_vehicle", "risk_role": "risk_actor"},
            {"actor_id": "npc_bg_1", "role": "background_vehicle", "risk_role": "none"},
            {"actor_id": "npc_bg_2", "role": "background_vehicle", "risk_role": "none"},
            {"actor_id": "npc_bg_3", "role": "background_vehicle", "risk_role": "none"},
        ],
        main_risk="three-vehicle intersection collision",
        collision_expected=True,
    )
    reduced_payload = {
        "scenario_type": "turn_vs_straight_collision",
        "road_type_hint": "t_intersection",
        "vehicle_count": 5,
        "detailed_description": "Ego and one oncoming vehicle collide while three background vehicles stay safe.",
        "actors": [
            {"actor_id": "ego", "role": "turning_vehicle", "risk_role": "reference_actor"},
            {"actor_id": "npc_attack", "role": "straight_conflict_vehicle", "risk_role": "risk_actor"},
            {"actor_id": "npc_bg_1", "role": "background_vehicle", "risk_role": "safe_background"},
            {"actor_id": "npc_bg_2", "role": "background_vehicle", "risk_role": "safe_background"},
            {"actor_id": "npc_bg_3", "role": "background_vehicle", "risk_role": "safe_background"},
        ],
        "timeline": [
            {
                "step": 1,
                "name": "conflict",
                "description": "ego and npc_attack reach the conflict point",
                "involved_actors": ["ego", "npc_attack"],
            }
        ],
        "main_risk": "left-turning ego collides with an oncoming straight npc_attack",
        "collision_expected": True,
        "reasoning_summary": "map-aware refinement",
    }
    map_info = MapInfo(
        map_id="preserve_actor_map",
        road_type="t_intersection",
        description="three-way intersection",
        tags=["intersection", "t_intersection"],
        topology={"intersection_type": "t_intersection"},
    )
    retrieval = RetrievalResult(
        map_info=map_info,
        score=RetrievalScore(
            total=1.0,
            topology=1.0,
            tags=1.0,
            semantic=1.0,
            route_feasibility=1.0,
            map_quality=1.0,
        ),
        route_candidates=[],
        conflict_points=[(0.0, 0.0)],
    )

    refined, _metadata = refine_scenario_with_map_llm_or_rules(
        "six vehicle T intersection collision",
        initial,
        retrieval,
        use_llm=True,
        stage_runner=FakeStageRunner([reduced_payload]),
    )

    actor_ids = {actor.actor_id for actor in refined.actors}
    risk_actor_ids = {actor.actor_id for actor in refined.actors if actor.risk_role == "risk_actor"}
    assert refined.vehicle_count == 6
    assert len(refined.actors) == 6
    assert {"npc_attack1", "npc_attack2"} <= risk_actor_ids
    assert "npc_attack" not in actor_ids
    assert refined.timeline[0].involved_actors == ["ego", "npc_attack1"]


def test_turn_conflict_plan_keeps_auxiliary_risk_actor_in_executable_plan() -> None:
    core_edge = InteractionEdge(
        edge_id="edge_core_1",
        actors=["ego", "npc_attack1"],
        interaction_type="left_turn_vs_straight_conflict",
        priority="dangerous",
        target_ttc=0.8,
        target_min_distance=0.6,
        collision_expected=True,
        temporal_rule={"arrival_relation": "near_simultaneous", "delta_t_range": [-0.3, 0.3]},
    )
    graph = InteractionGraph(
        scenario_id="three_core_turn_conflict",
        nodes=[
            InteractionNode(actor_id="ego", role="ego", semantic_role="turning_vehicle"),
            InteractionNode(actor_id="npc_attack1", role="risk_actor", semantic_role="crossing_vehicle"),
            InteractionNode(actor_id="npc_attack2", role="risk_actor", semantic_role="crossing_vehicle"),
        ],
        edges=[core_edge],
    )
    core_fragment = SceneFragment(
        fragment_id="frag_core_1",
        skill_name="left_turn_vs_straight_conflict",
        fragment_type="dangerous",
        actors=["ego", "npc_attack1"],
        interaction_edge_id="edge_core_1",
        route_sources={
            "ego": "retrieved_left_turn_route",
            "npc_attack1": "retrieved_straight_route",
        },
        occupied_region=OccupiedRegion(owner="frag_core_1", priority="core_dangerous"),
        primitive_plan={
            "interaction_type": "left_turn_vs_straight_conflict",
            "support_actor_ids": ["npc_attack2"],
        },
        timing_plan={"collision_expected": True},
    )

    plan = fragments_to_primitive_composition_plan([core_fragment], graph, "t_intersection")

    assert {actor.actor_id for actor in plan.actors} == {"ego", "npc_attack1", "npc_attack2"}
    assert {interaction.risk_actor_id for interaction in plan.interactions} == {"npc_attack1", "npc_attack2"}
    auxiliary = next(actor for actor in plan.actors if actor.actor_id == "npc_attack2")
    assert auxiliary.primitive_sequence[0].primitive == "fast_approach"
    assert auxiliary.route_source == "unused_turn_route"
    assert auxiliary.target_speed == 7.5


def test_route_binding_prioritizes_three_core_intersection_actors_before_background() -> None:
    map_info = MapInfo.model_validate_json(
        Path("data/generated_maps/t_intersection/generated_t_intersection_006/map_info.json").read_text(
            encoding="utf-8"
        )
    )
    retrieval = RetrievalResult(
        map_info=map_info,
        score=RetrievalScore(
            total=1.0,
            topology=1.0,
            tags=1.0,
            semantic=1.0,
            route_feasibility=1.0,
            map_quality=1.0,
        ),
        route_candidates=[
            next(route for route in map_info.route_templates if route.name == "route_right_turn_1"),
            next(route for route in map_info.route_templates if route.name == "route_left_turn_5"),
            next(route for route in map_info.route_templates if route.name == "route_left_turn_8"),
        ],
        conflict_points=[(20.179, 13.784)],
    )
    plan = PrimitiveCompositionPlan(
        scenario_type="turn_vs_straight_collision",
        road_type="t_intersection",
        actors=[
            PrimitiveActorPlan(actor_id="ego", role="turning_vehicle", route_source="retrieved_left_turn_route"),
            PrimitiveActorPlan(actor_id="npc_attack1", role="risk_actor", route_source="retrieved_straight_route"),
            PrimitiveActorPlan(actor_id="npc_attack2", role="auxiliary_risk_vehicle", route_source="unused_turn_route"),
        ],
        interactions=[
            InteractionSpec(
                interaction_type="left_turn_vs_straight_conflict",
                reference_actor_id="ego",
                risk_actor_id="npc_attack1",
                collision_expected=True,
            ),
            InteractionSpec(
                interaction_id="interaction_aux_1",
                interaction_type="left_turn_vs_straight_conflict",
                reference_actor_id="ego",
                risk_actor_id="npc_attack2",
                collision_expected=True,
            ),
        ],
        background_actors=[
            BackgroundActorSpec(actor_id="npc_bg_1", route_source="unused_turn_route"),
            BackgroundActorSpec(actor_id="npc_bg_2", route_source="unused_straight_route"),
            BackgroundActorSpec(actor_id="npc_bg_3", route_source="unused_turn_route"),
        ],
    )

    bindings = _bind_routes(map_info, retrieval, plan)

    core_approaches = {
        bindings[actor_id].lane_sequence[0].split("_in_", 1)[0]
        for actor_id in ["ego", "npc_attack1", "npc_attack2"]
    }
    assert core_approaches == {"arm_1", "arm_2", "arm_3"}
    assert {"npc_bg_1", "npc_bg_2", "npc_bg_3"} <= bindings.keys()


def test_route_interaction_accepts_shared_forward_endpoint_with_float_tolerance() -> None:
    map_info = MapInfo.model_validate_json(
        Path("data/generated_maps/t_intersection/generated_t_intersection_006/map_info.json").read_text(
            encoding="utf-8"
        )
    )
    routes = {route.name: route for route in map_info.route_templates}

    assert _routes_have_close_interaction(
        map_info,
        routes["route_right_turn_4"],
        routes["route_straight_2"],
    )


def test_auxiliary_turn_interaction_is_timing_aligned_and_validated(tmp_path: Path) -> None:
    map_info = MapInfo.model_validate_json(
        Path("data/generated_maps/t_intersection/generated_t_intersection_006/map_info.json").read_text(
            encoding="utf-8"
        )
    )
    routes = {route.name: route for route in map_info.route_templates}
    retrieval = RetrievalResult(
        map_info=map_info,
        score=RetrievalScore(
            total=1.0,
            topology=1.0,
            tags=1.0,
            semantic=1.0,
            route_feasibility=1.0,
            map_quality=1.0,
        ),
        route_candidates=[routes["route_right_turn_1"], routes["route_left_turn_5"], routes["route_left_turn_8"]],
        conflict_points=[(20.179, 13.784)],
    )
    plan = PrimitiveCompositionPlan(
        scenario_type="turn_vs_straight_collision",
        road_type="t_intersection",
        actors=[
            PrimitiveActorPlan(
                actor_id="ego",
                role="turning_vehicle",
                route_source="retrieved_left_turn_route",
                target_speed=5.5,
                primitive_sequence=[PrimitiveStep(primitive="turn_left", phase="turn")],
            ),
            PrimitiveActorPlan(
                actor_id="npc_attack1",
                role="risk_actor",
                route_source="retrieved_straight_route",
                target_speed=9.0,
                primitive_sequence=[PrimitiveStep(primitive="fast_approach", phase="conflict")],
            ),
            PrimitiveActorPlan(
                actor_id="npc_attack2",
                role="auxiliary_risk_vehicle",
                route_source="unused_turn_route",
                target_speed=7.5,
                primitive_sequence=[PrimitiveStep(primitive="fast_approach", phase="auxiliary_conflict")],
            ),
        ],
        interactions=[
            InteractionSpec(
                interaction_type="left_turn_vs_straight_conflict",
                reference_actor_id="ego",
                risk_actor_id="npc_attack1",
                target_min_distance=0.6,
                collision_expected=True,
            ),
            InteractionSpec(
                interaction_id="interaction_aux_1",
                interaction_type="left_turn_vs_straight_conflict",
                reference_actor_id="ego",
                risk_actor_id="npc_attack2",
                target_min_distance=0.6,
                collision_expected=True,
            ),
        ],
    )

    result = compose_primitive_scenario("auxiliary_timing", tmp_path, map_info, retrieval, plan)
    report = json.loads(Path(result.validation_report_path).read_text(encoding="utf-8"))

    auxiliary = report["risk"]["auxiliary_interactions"][0]
    assert auxiliary["risk_actor"] == "npc_attack2"
    assert auxiliary["collision"] is True
    assert auxiliary["min_distance"] < 1.0
    assert auxiliary["passed"] is True


def test_additional_risk_actor_is_planned_as_auxiliary_background_fragment() -> None:
    detailed = DetailedScenarioDescription(
        scenario_type="turn_vs_straight_collision",
        road_type_hint="roundabout",
        vehicle_count=4,
        detailed_description="Two vehicles form the core roundabout conflict and a following risk vehicle remains in scene.",
        main_risk="roundabout exit conflict with a following vehicle",
        collision_expected=True,
    )
    query = ScenarioQuery(
        raw_text="roundabout exit conflict with four vehicles",
        scenario_type="roundabout_merge_conflict",
        required_road_types=["roundabout"],
        required_tags=["roundabout", "merge", "adjacent_lane"],
        risk_requirements=RiskRequirements(target_ttc=1.0, min_distance=0.6, collision_expected=True),
    )
    role_plan = ActorRolePlan(
        scenario_id="roundabout_auxiliary_actor",
        vehicle_count=4,
        actors=[
            ActorRole(actor_id="ego", role="ego", semantic_role="turning_vehicle"),
            ActorRole(actor_id="npc_attack", role="risk_actor", semantic_role="straight_conflict_vehicle"),
            ActorRole(actor_id="npc_attack2", role="risk_actor", semantic_role="following_vehicle"),
            ActorRole(actor_id="npc_bg_1", role="background_actor", semantic_role="background_traffic"),
        ],
        core_actor_ids=["ego", "npc_attack", "npc_attack2"],
        background_actor_ids=["npc_bg_1"],
    )

    graph = build_interaction_graph("roundabout_auxiliary_actor", role_plan, detailed, query)
    background_actor_ids = {
        actor_id
        for edge in graph.edges
        if edge.priority == "background"
        for actor_id in edge.actors
    }

    assert {"npc_attack2", "npc_bg_1"} <= background_actor_ids


def _role_plan_for_request(case_id: str, request: str):
    detailed, _expansion_meta = expand_scenario_with_llm_or_rules(request, use_llm=False)
    query, _query_meta = parse_query_with_llm_or_rules(request, use_llm=False)
    retrieval_result = MapRetriever().retrieve_best(query)
    refined, _refinement_meta = refine_scenario_with_map_llm_or_rules(
        request,
        detailed,
        retrieval_result,
        use_llm=False,
    )
    role_plan = build_actor_role_plan(case_id, refined, query)
    return role_plan, query, retrieval_result, refined


def _rule_graph_for_request(case_id: str, request: str):
    role_plan, query, retrieval_result, refined = _role_plan_for_request(case_id, request)
    graph = build_interaction_graph(case_id, role_plan, refined, query)
    skill_report = retrieve_skills(graph, retrieval_result.map_info, retrieval_result)
    return query, retrieval_result, graph, skill_report


def test_benchmark_crossing_requests_build_executable_turn_fragments() -> None:
    expected = {
        "full_four_way_cross_traffic": "four_way_intersection",
        "full_y_merge_like": "t_intersection",
        "full_y_asymmetric_close_crossing": "t_intersection",
    }
    cases = {case.case_id: case for case in full_cases()}

    for case_id, road_type in expected.items():
        query, retrieval_result, graph, skill_report = _rule_graph_for_request(case_id, cases[case_id].request)
        core_edge = next(edge for edge in graph.edges if edge.priority == "dangerous")
        core_item = next(item for item in skill_report.items if item.edge_id == core_edge.edge_id)

        assert query.scenario_type != "generic", case_id
        assert retrieval_result.map_info.road_type == road_type
        assert core_edge.interaction_type in {"left_turn_vs_straight_conflict", "turn_vs_straight_collision"}
        assert core_item.executable is True


def test_roundabout_circulate_close_request_builds_executable_fragment() -> None:
    cases = {case.case_id: case for case in full_cases()}
    query, retrieval_result, graph, skill_report = _rule_graph_for_request(
        "full_roundabout_circulate_close",
        cases["full_roundabout_circulate_close"].request,
    )
    role_plan, _query, _retrieval_result, _refined = _role_plan_for_request(
        "full_roundabout_circulate_close",
        cases["full_roundabout_circulate_close"].request,
    )
    core_edge = next(edge for edge in graph.edges if edge.priority == "dangerous")
    core_item = next(item for item in skill_report.items if item.edge_id == core_edge.edge_id)
    fragments = draft_scene_fragments("full_roundabout_circulate_close", role_plan, graph, skill_report, retrieval_result)
    primitive_plan = fragments_to_primitive_composition_plan(fragments, graph, retrieval_result.map_info.road_type)

    assert query.scenario_type == "roundabout_merge_conflict"
    assert retrieval_result.map_info.road_type == "roundabout"
    assert len(role_plan.background_actor_ids) >= 2
    assert core_edge.interaction_type == "roundabout_merge_conflict"
    assert core_item.skill_name == "roundabout_merge_conflict"
    assert core_item.executable is True
    assert primitive_plan.supported is True


def test_cut_in_query_builds_executable_cut_in_risk_graph() -> None:
    detailed = DetailedScenarioDescription(
        scenario_type="cut_in",
        road_type_hint="roundabout",
        vehicle_count=2,
        detailed_description="Ego exits a two-lane roundabout while npc_attack cuts in from an adjacent inner lane.",
        main_risk="dangerous cut in at roundabout exit",
        collision_expected=False,
    )
    role_plan = ActorRolePlan(
        scenario_id="cut_in_graph",
        vehicle_count=2,
        actors=[
            ActorRole(actor_id="ego", role="ego", semantic_role="roundabout_exiting_vehicle"),
            ActorRole(actor_id="npc_attack", role="risk_actor", semantic_role="cut_in_vehicle"),
        ],
        core_actor_ids=["ego", "npc_attack"],
    )
    query = ScenarioQuery(
        raw_text="roundabout exit cut-in",
        scenario_type="cut_in",
        required_road_types=["roundabout"],
        required_tags=["synthetic", "clean", "roundabout", "multi_lane", "cut_in", "lane_change", "same_direction", "exit"],
        required_topology={"has_adjacent_lane": True},
        actor_requirements=[
            ActorRequirement(role="ego", maneuver="straight"),
            ActorRequirement(role="npc", maneuver="straight", relation="adjacent_lane"),
        ],
        risk_requirements=RiskRequirements(target_ttc=1.0, min_distance=0.5, collision_expected=False),
    )
    map_info = MapInfo(
        map_id="roundabout_cut_in_demo",
        road_type="roundabout",
        tags=["synthetic", "clean", "roundabout", "multi_lane", "cut_in", "lane_change", "same_direction", "exit", "adjacent_lane"],
        topology={"has_adjacent_lane": True},
        route_templates=[
            RouteTemplate(name="route_straight_1", maneuver="straight", lane_sequence=["a"]),
            RouteTemplate(name="route_straight_2", maneuver="straight", lane_sequence=["b"]),
        ],
    )
    retrieval_result = RetrievalResult(
        map_info=map_info,
        score=RetrievalScore(total=1.0, topology=1.0, tags=1.0, semantic=1.0, route_feasibility=1.0, map_quality=1.0),
        route_candidates=map_info.route_templates,
        conflict_points=[],
    )

    graph = build_interaction_graph("cut_in_graph", role_plan, detailed, query)
    report = retrieve_skills(graph, map_info, retrieval_result)

    core_edge = next(edge for edge in graph.edges if edge.priority == "dangerous")
    core_item = next(item for item in report.items if item.edge_id == core_edge.edge_id)
    assert core_edge.interaction_type == "cut_in_risk"
    assert core_item.skill_name == "cut_in_risk"
    assert core_item.executable is True
    assert core_item.missing_conditions == []


def test_generate_missing_roundabout_uses_next_variant_when_existing_map_is_unsuitable(tmp_path: Path) -> None:
    existing = tmp_path / "roundabout" / "generated_roundabout_001"
    existing.mkdir(parents=True)
    (existing / "map_info.json").write_text(
        json.dumps({"map_id": "generated_roundabout_001", "road_type": "roundabout", "tags": ["roundabout"]}),
        encoding="utf-8",
    )
    query = ScenarioQuery(
        raw_text="roundabout cut-in",
        scenario_type="cut_in",
        required_road_types=["roundabout"],
        required_tags=["synthetic", "clean", "roundabout", "multi_lane", "cut_in", "lane_change", "same_direction", "exit"],
        required_topology={"has_adjacent_lane": True},
    )

    errors = _generate_maps_for_query(query, tmp_path)

    assert errors == []
    assert (tmp_path / "roundabout" / "generated_roundabout_002" / "map_info.json").exists()


def test_specific_t_intersection_constraints_filter_old_maps() -> None:
    query, _metadata = parse_query_with_llm_or_rules(
        "生成一个T字三岔路口，每个路口夹角都是120°，双向四车道，主车左转与直行车碰撞",
        use_llm=False,
    )
    constraints = extract_map_generation_constraints(query)
    old_map = MapInfo.model_validate_json(
        Path("data/generated_maps/t_intersection/generated_t_intersection_002/map_info.json").read_text(encoding="utf-8")
    )

    reasons = evaluate_map_generation_constraints(old_map, constraints)
    generation_args = _map_generation_constraint_args("t_intersection", constraints)

    assert query.required_road_types == ["t_intersection"]
    assert "t_intersection" in query.required_tags
    assert "four_way" not in query.required_tags
    assert constraints.equal_three_way_angle_deg == 120.0
    assert constraints.lanes_per_direction == 2
    assert any("arm gaps" in reason for reason in reasons)
    assert any("expected 2 lane" in reason for reason in reasons)
    assert generation_args == ["--t-angles", "0,120,240", "--naturalness", "0.0", "--three-way-lanes", "2"]


def test_asymmetric_three_way_angle_constraints_generate_new_map_args() -> None:
    request = "\u751f\u6210\u4e00\u4e2a\u5939\u89d2\u662f150\u00b0\uff0c150\u00b060\u00b0\u7684\u4e00\u4e2a\u4e09\u5c94\u8def\u53e3\uff0c\u4e3b\u8f66\u62d0\u5f2f\u540e\u53d1\u751f\u51b2\u7a81"
    query, _metadata = parse_query_with_llm_or_rules(request, use_llm=False)
    constraints = extract_map_generation_constraints(query)
    old_map = MapInfo.model_validate_json(
        Path("data/generated_maps/t_intersection/generated_t_intersection_002/map_info.json").read_text(encoding="utf-8")
    )

    reasons = evaluate_map_generation_constraints(old_map, constraints)
    generation_args = _map_generation_constraint_args("t_intersection", constraints)

    assert query.required_road_types == ["t_intersection"]
    assert "straight" not in query.required_tags
    assert constraints.t_angles_deg == (0.0, 150.0, 300.0)
    assert any("150.0, 150.0, 60.0" in reason for reason in reasons)
    assert generation_args == ["--t-angles", "0,150,300", "--naturalness", "0.0"]


def test_absolute_three_way_bearings_without_degree_units_generate_new_map_args() -> None:
    query = ScenarioQuery(
        raw_text="帮我生成一个四车道的T字路口，T字路口的角度是0 90 150，有六辆车",
        scenario_type="left_turn_conflict",
        required_road_types=["t_intersection"],
        required_tags=["synthetic", "clean", "intersection", "t_intersection", "left_turn"],
        requires_conflict_point=True,
        semantic_text=(
            "Y-shaped three-way intersection with arm angles 0, 90, and 150, "
            "four-lane bidirectional roads"
        ),
    )
    constraints = extract_map_generation_constraints(query)
    equal_120_map = MapInfo.model_validate_json(
        Path("data/generated_maps/t_intersection/generated_t_intersection_003/map_info.json").read_text(
            encoding="utf-8"
        )
    )

    reasons = evaluate_map_generation_constraints(equal_120_map, constraints)
    generation_args = _map_generation_constraint_args("t_intersection", constraints)

    assert constraints.equal_three_way_angle_deg is None
    assert constraints.t_angles_deg == (0.0, 90.0, 150.0)
    assert constraints.lanes_per_direction == 2
    assert any("90.0, 60.0, 210.0" in reason for reason in reasons)
    assert generation_args == ["--t-angles", "0,90,150", "--naturalness", "0.0", "--three-way-lanes", "2"]


def test_absolute_three_way_bearings_accept_mojibake_degree_markers() -> None:
    query = ScenarioQuery(
        raw_text="three-way intersection",
        scenario_type="left_turn_conflict",
        required_road_types=["t_intersection"],
        semantic_text="arm bearings 0掳, 90掳, and 150掳, four-lane bidirectional roads",
    )

    constraints = extract_map_generation_constraints(query)

    assert constraints.t_angles_deg == (0.0, 90.0, 150.0)
    assert constraints.equal_three_way_angle_deg is None


def test_absolute_four_way_bearings_generate_new_map_args() -> None:
    query = ScenarioQuery(
        raw_text="生成一个双向四车道十字路口，道路方向为 0、80、180、260 度",
        scenario_type="cross_traffic_collision",
        required_road_types=["four_way_intersection"],
        required_tags=["intersection", "four_way"],
        semantic_text=(
            "four-way intersection with arm bearings 0, 80, 180, and 260 degrees, "
            "bidirectional four-lane roads"
        ),
    )

    constraints = extract_map_generation_constraints(query)
    old_map = MapInfo.model_validate_json(
        Path("data/generated_maps/four_way_intersection/generated_four_way_intersection_001/map_info.json").read_text(
            encoding="utf-8"
        )
    )
    reasons = evaluate_map_generation_constraints(old_map, constraints)
    generation_args = _map_generation_constraint_args("four_way_intersection", constraints)

    assert constraints.road_type == "four_way_intersection"
    assert constraints.four_way_bearings_deg == (0.0, 80.0, 180.0, 260.0)
    assert constraints.lanes_per_direction == 2
    assert any("four-way arm" in reason for reason in reasons)
    assert generation_args == [
        "--four-way-bearings",
        "0,80,180,260",
        "--naturalness",
        "0.0",
        "--four-way-lanes",
        "2",
    ]


def test_four_way_angle_gaps_are_converted_to_bearings() -> None:
    query = ScenarioQuery(
        raw_text="四岔路口相邻道路夹角依次为 80 度、100 度、80 度、100 度",
        scenario_type="cross_traffic_collision",
        required_road_types=["four_way_intersection"],
        semantic_text="four-way intersection angle gaps 80, 100, 80, 100 degrees",
    )

    constraints = extract_map_generation_constraints(query)

    assert constraints.four_way_bearings_deg == (0.0, 80.0, 180.0, 260.0)


def test_four_way_unitless_angle_shorthand_is_treated_as_bearings() -> None:
    query = ScenarioQuery(
        raw_text="生成十字路口，路口角度是 0 80 180 260，双向六车道",
        scenario_type="cross_traffic_collision",
        required_road_types=["four_way_intersection"],
        semantic_text="four-way intersection",
    )

    constraints = extract_map_generation_constraints(query)

    assert constraints.four_way_bearings_deg == (0.0, 80.0, 180.0, 260.0)
    assert constraints.lanes_per_direction == 3


def test_y_shaped_four_lane_query_defaults_to_equal_120_constraints() -> None:
    query = ScenarioQuery(
        raw_text="generate a four-lane Y-shaped three-way intersection with a turn conflict",
        scenario_type="left_turn_conflict",
        required_road_types=["t_intersection"],
        required_tags=["synthetic", "clean", "intersection", "t_intersection", "left_turn"],
        requires_conflict_point=True,
        semantic_text="four-lane Y-shaped three-way intersection, ego turns after entering, risk vehicle crosses the junction",
    )

    constraints = extract_map_generation_constraints(query)
    old_map = MapInfo.model_validate_json(
        Path("data/generated_maps/t_intersection/generated_t_intersection_001/map_info.json").read_text(encoding="utf-8")
    )

    reasons = evaluate_map_generation_constraints(old_map, constraints)
    generation_args = _map_generation_constraint_args("t_intersection", constraints)

    assert constraints.equal_three_way_angle_deg == 120.0
    assert constraints.t_angles_deg == (0.0, 120.0, 240.0)
    assert constraints.lanes_per_direction == 2
    assert any("arm gaps" in reason for reason in reasons)
    assert any("expected 2 lane" in reason for reason in reasons)
    assert generation_args == ["--t-angles", "0,120,240", "--naturalness", "0.0", "--three-way-lanes", "2"]


def test_map_retriever_honors_explicit_constraint_override(tmp_path: Path) -> None:
    for map_id, bearings in {
        "wrong_y": "0.0,90.0,150.0",
        "matching_y": "0.0,120.0,240.0",
    }.items():
        map_dir = tmp_path / "t_intersection" / map_id
        map_dir.mkdir(parents=True)
        (map_dir / "map_info.json").write_text(
            json.dumps(
                {
                    "map_id": map_id,
                    "road_type": "t_intersection",
                    "description": f"A clean generated three-way intersection with arm bearings {bearings} and 2 lane(s) per directed arm.",
                    "tags": ["intersection", "t_intersection", "three_way", "synthetic", "clean"],
                    "topology": {"intersection_type": "t_intersection"},
                    "lanes": [
                        {"lane_id": "arm_1_in_0", "centerline": [[0.0, 0.0], [10.0, 0.0]]},
                    ],
                    "route_templates": [
                        {"name": "route_a", "maneuver": "straight", "lane_sequence": ["arm_1_in_0"]},
                    ],
                }
            ),
            encoding="utf-8",
        )
    query = ScenarioQuery(
        raw_text="background flow on a three-way intersection",
        scenario_type="background_flow",
        required_road_types=["t_intersection"],
        required_tags=["intersection", "t_intersection", "three_way"],
        required_topology={"intersection_type": "t_intersection"},
        semantic_text="safe background traffic flow",
    )
    constraints = MapGenerationConstraints(
        road_type="t_intersection",
        t_angles_deg=(0.0, 120.0, 240.0),
    )

    report = MapRetriever(MapDatabase(tmp_path).load()).retrieve(query, top_k=3, map_constraints=constraints)

    assert [item.map_info.map_id for item in report.results] == ["matching_y"]
    assert any(failure.map_id == "wrong_y" for failure in report.failures)
    wrong_failure = next(failure for failure in report.failures if failure.map_id == "wrong_y")
    assert any("120.0, 120.0, 120.0" in reason for reason in wrong_failure.reasons)


def test_map_constraint_override_t_angles_take_priority_over_default_equal_y_shape() -> None:
    query = ScenarioQuery(
        raw_text="150/150/60 asymmetric Y intersection close crossing",
        scenario_type="turn_conflict",
        required_road_types=["t_intersection"],
        semantic_text="three-way y-intersection close crossing",
    )

    constraints = _map_constraints_from_override(query, {"t_angles_deg": [0, 150, 300]})

    assert constraints.t_angles_deg == (0.0, 150.0, 300.0)
    assert constraints.equal_three_way_angle_deg is None


def test_roundabout_three_arm_angle_constraints_generate_roundabout_args() -> None:
    query = ScenarioQuery(
        raw_text="\u5e2e\u6211\u751f\u6210\u4e00\u4e2a\u4e09\u81c2\u73af\u5c9b\uff0c\u5939\u89d2\u662f150\u00b0\uff0c150\u00b0\uff0c60\u00b0\uff0c\u53cc\u5411\u516d\u8f66\u9053\uff0c\u5165\u73af\u6c47\u5165\u51b2\u7a81",
        scenario_type="roundabout_merge_conflict",
        required_road_types=["roundabout"],
        required_tags=["synthetic", "clean", "roundabout", "merge", "adjacent_lane"],
        required_topology={"has_adjacent_lane": True},
        semantic_text="three-arm roundabout with angle gaps 150 degrees, 150 degrees, 60 degrees and bidirectional six-lane approaches",
    )

    constraints = extract_map_generation_constraints(query)
    old_map = MapInfo.model_validate_json(
        Path("data/generated_maps/roundabout/generated_roundabout_001/map_info.json").read_text(encoding="utf-8")
    )

    reasons = evaluate_map_generation_constraints(old_map, constraints)
    generation_args = _map_generation_constraint_args("roundabout", constraints)

    assert constraints.road_type == "roundabout"
    assert constraints.roundabout_bearings_deg == (0.0, 150.0, 300.0)
    assert constraints.lanes_per_direction == 3
    assert any("150.0, 150.0, 60.0" in reason for reason in reasons)
    assert generation_args == ["--roundabout-bearings", "0,150,300", "--naturalness", "0.0", "--roundabout-lanes", "3"]


def test_scenario_expander_rule_fallback_keeps_eight_vehicle_request() -> None:
    detailed, metadata = expand_scenario_with_llm_or_rules(
        "\u5e2e\u6211\u751f\u6210\u4e00\u4e2a\u4e09\u5c94\u8def\u53e3 \u67098\u8f86\u8f66 \u5728\u62d0\u5f2f\u4e4b\u540e\u53d1\u751f\u78b0\u649e\u7684\u573a\u666f",
        use_llm=False,
    )

    assert metadata.source == "rules"
    assert detailed.vehicle_count == 8
    assert len(detailed.actors) == 8
    assert detailed.actors[-1].actor_id == "npc_bg_6"


def test_scenario_expander_rule_fallback_preserves_generic_vehicle_count() -> None:
    detailed, metadata = expand_scenario_with_llm_or_rules(
        "generate a 4 vehicle highway cut-in risk scene with two background vehicles",
        use_llm=False,
    )
    query = ScenarioQuery(
        raw_text="generate a 4 vehicle highway cut-in risk scene with two background vehicles",
        scenario_type="cut_in",
    )
    role_plan = build_actor_role_plan("generic_count_demo", detailed, query)

    assert metadata.source == "rules"
    assert detailed.vehicle_count == 4
    assert len(role_plan.actors) == 4
    assert role_plan.background_actor_ids == ["npc_bg_1", "npc_bg_2"]


def test_scenario_expander_rule_fallback_parses_compact_chinese_vehicle_count() -> None:
    detailed, _metadata = expand_scenario_with_llm_or_rules(
        "\u751f\u6210\u4e00\u4e2a\u4e94\u8f66\u73af\u5c9b\u573a\u666f",
        use_llm=False,
    )

    assert detailed.vehicle_count == 5


def test_scenario_expander_rule_fallback_counts_background_vehicles_in_cut_in() -> None:
    detailed, _metadata = expand_scenario_with_llm_or_rules(
        "\u591a\u8f66\u9053\u76f4\u8def cut-in \u8fd1\u5931\u8bef\uff0c\u5305\u542b\u4e24\u8f86\u80cc\u666f\u8f66\u3002",
        use_llm=False,
    )
    query = ScenarioQuery(raw_text=detailed.detailed_description, scenario_type="cut_in")
    role_plan = build_actor_role_plan("cut_in_with_background", detailed, query)

    assert detailed.scenario_type == "cut_in"
    assert detailed.vehicle_count == 4
    assert role_plan.background_actor_ids == ["npc_bg_1", "npc_bg_2"]


def test_scenario_expander_recognizes_third_person_cuts_in_wording() -> None:
    detailed, metadata = expand_scenario_with_llm_or_rules(
        "Generate 4 vehicles on a multi-lane straight road: one adjacent vehicle cuts in ahead of ego, "
        "plus 2 background vehicles.",
        use_llm=False,
    )

    assert metadata.source == "rules"
    assert detailed.scenario_type == "cut_in"
    assert detailed.vehicle_count == 4
    assert len([actor for actor in detailed.actors if actor.risk_role == "background"]) == 2


def test_rule_query_parser_respects_explicit_non_collision_near_miss() -> None:
    query, metadata = parse_query_with_llm_or_rules(
        "A vehicle cuts in ahead of ego in a controlled non-collision near miss.",
        use_llm=False,
    )

    assert metadata.source == "rules"
    assert query.scenario_type == "cut_in"
    assert query.risk_requirements.collision_expected is False


def test_scenario_expander_rule_fallback_defaults_merge_conflict_to_two_background_vehicles() -> None:
    detailed, _metadata = expand_scenario_with_llm_or_rules(
        "\u5323\u9053\u8f66\u8ba9\u884c\u4e0d\u8db3\uff0c\u4e3b\u8def\u8f66\u5feb\u901f\u63a5\u8fd1\uff0c\u5728\u6c47\u5165\u70b9\u5f62\u6210\u8fd1\u5931\u8bef\u3002",
        use_llm=False,
    )
    query = ScenarioQuery(raw_text=detailed.detailed_description, scenario_type="merge_conflict")
    role_plan = build_actor_role_plan("merge_with_background", detailed, query)

    assert detailed.scenario_type == "merge_conflict"
    assert detailed.vehicle_count == 4
    assert role_plan.background_actor_ids == ["npc_bg_1", "npc_bg_2"]


def test_background_flow_rule_fallback_keeps_all_vehicles_as_background() -> None:
    detailed, _metadata = expand_scenario_with_llm_or_rules(
        "multi lane straight road 8 vehicle safe background flow distributed across multiple lanes",
        use_llm=False,
    )
    query = ScenarioQuery(raw_text=detailed.detailed_description, scenario_type="background_flow")
    role_plan = build_actor_role_plan("background_flow_roles", detailed, query)
    graph = build_interaction_graph("background_flow_roles", role_plan, detailed, query)

    assert detailed.scenario_type == "background_flow"
    assert detailed.vehicle_count == 8
    assert role_plan.core_actor_ids == []
    assert role_plan.background_actor_ids == [f"npc_bg_{index}" for index in range(1, 9)]
    assert not any(edge.priority == "dangerous" for edge in graph.edges)
    assert {edge.priority for edge in graph.edges} == {"background"}


def test_background_flow_rule_fallback_parses_chinese_digit_vehicle_count() -> None:
    detailed, _metadata = expand_scenario_with_llm_or_rules(
        "T 字路口 6 车混合背景流，背景车动作多样。",
        use_llm=False,
    )

    assert detailed.scenario_type == "background_flow"
    assert detailed.vehicle_count == 6


def test_rule_fallback_parses_chinese_word_vehicle_count() -> None:
    detailed, _metadata = expand_scenario_with_llm_or_rules(
        "生成一个四车 T 字路口场景，两辆核心车冲突，两辆背景车安全通过。",
        use_llm=False,
    )

    assert detailed.vehicle_count == 4


def test_map_aware_background_flow_does_not_inject_core_risk_actors() -> None:
    detailed, _metadata = expand_scenario_with_llm_or_rules(
        "multi lane straight road 8 vehicle safe background flow",
        use_llm=False,
    )
    retrieval = RetrievalResult(
        map_info=MapInfo(
            map_id="background_map",
            road_type="multi_lane_straight",
            tags=["straight"],
        ),
        score=RetrievalScore(
            total=1.0,
            topology=1.0,
            tags=1.0,
            semantic=1.0,
            route_feasibility=1.0,
            map_quality=1.0,
        ),
        route_candidates=[],
        conflict_points=[],
    )

    refined, _refinement_metadata = refine_scenario_with_map_llm_or_rules(
        "multi lane straight road 8 vehicle safe background flow",
        detailed,
        retrieval,
        use_llm=False,
    )

    assert refined.vehicle_count == 8
    assert len(refined.actors) == 8
    assert all(actor.actor_id.startswith("npc_bg_") for actor in refined.actors)


def test_map_aware_intersection_preserves_explicit_three_vehicle_count() -> None:
    detailed, _metadata = expand_scenario_with_llm_or_rules(
        "four-way intersection 3 vehicle scene where ego turns and is hit by a following vehicle",
        use_llm=False,
    )
    retrieval = RetrievalResult(
        map_info=MapInfo(
            map_id="intersection_map",
            road_type="four_way_intersection",
            tags=["intersection"],
        ),
        score=RetrievalScore(
            total=1.0,
            topology=1.0,
            tags=1.0,
            semantic=1.0,
            route_feasibility=1.0,
            map_quality=1.0,
        ),
        route_candidates=[],
        conflict_points=[(0.0, 0.0)],
    )

    refined, _refinement_metadata = refine_scenario_with_map_llm_or_rules(
        "four-way intersection 3 vehicle scene where ego turns and is hit by a following vehicle",
        detailed,
        retrieval,
        use_llm=False,
    )

    assert refined.vehicle_count == 3
    assert len(refined.actors) == 3


def test_background_flow_fragments_convert_to_executable_primitive_plan() -> None:
    detailed, _metadata = expand_scenario_with_llm_or_rules(
        "freeway ramp 6 vehicle safe background flow with mainline and ramp vehicles",
        use_llm=False,
    )
    query = ScenarioQuery(raw_text=detailed.detailed_description, scenario_type="background_flow")
    map_info = MapInfo(
        map_id="background_flow_map",
        road_type="freeway_ramp",
        tags=["synthetic", "clean", "freeway", "ramp", "merge"],
        route_templates=[
            RouteTemplate(name="mainline_1", maneuver="straight", lane_sequence=["mainline_0"]),
            RouteTemplate(name="mainline_2", maneuver="straight", lane_sequence=["mainline_1"]),
            RouteTemplate(name="ramp_1", maneuver="merge", lane_sequence=["ramp_0", "mainline_0"]),
        ],
    )
    retrieval = RetrievalResult(
        map_info=map_info,
        score=RetrievalScore(total=1.0, topology=1.0, tags=1.0, semantic=1.0, route_feasibility=1.0, map_quality=1.0),
        route_candidates=map_info.route_templates,
        conflict_points=[],
    )
    role_plan = build_actor_role_plan("background_flow_fragments", detailed, query)
    graph = build_interaction_graph("background_flow_fragments", role_plan, detailed, query)
    skill_report = retrieve_skills(graph, map_info, retrieval)
    fragments = draft_scene_fragments("background_flow_fragments", role_plan, graph, skill_report, retrieval)
    primitive_plan = fragments_to_primitive_composition_plan(fragments, graph, map_info.road_type)

    assert primitive_plan.supported is True
    assert primitive_plan.scenario_type == "background_flow"
    assert primitive_plan.actors == []
    assert len(primitive_plan.background_actors) == 6
    assert {actor.route_source for actor in primitive_plan.background_actors} >= {
        "unused_straight_route",
        "unused_merge_route",
    }


def test_background_fragments_prefer_mixed_route_sources() -> None:
    fragments = plan_background_fragments("scenario", ["npc_bg_1", "npc_bg_2", "npc_bg_3"], start_index=1)
    route_sources = [
        source
        for fragment in fragments
        for source in fragment.route_sources.values()
    ]

    assert "unused_straight_route" in route_sources
    assert "unused_turn_route" in route_sources


def test_intersection_background_fragments_prefer_straight_left_and_right_sources() -> None:
    fragments = plan_background_fragments(
        "scenario",
        ["npc_bg_1", "npc_bg_2", "npc_bg_3"],
        start_index=1,
        road_type="t_intersection",
    )
    route_sources = [
        source
        for fragment in fragments
        for source in fragment.route_sources.values()
    ]

    assert route_sources[:3] == [
        "unused_straight_route",
        "retrieved_left_turn_route",
        "retrieved_right_turn_route",
    ]


def test_roundabout_background_fragments_prefer_enter_circulate_and_exit_sources() -> None:
    fragments = plan_background_fragments(
        "scenario",
        ["npc_bg_1", "npc_bg_2", "npc_bg_3"],
        start_index=1,
        road_type="roundabout",
    )
    route_sources = [
        source
        for fragment in fragments
        for source in fragment.route_sources.values()
    ]

    assert route_sources[:3] == [
        "unused_roundabout_enter_route",
        "unused_roundabout_circulate_route",
        "unused_roundabout_exit_route",
    ]


def test_roundabout_background_plan_preserves_semantic_primitives() -> None:
    fragments = plan_background_fragments(
        "scenario",
        ["npc_bg_1", "npc_bg_2", "npc_bg_3"],
        start_index=1,
        road_type="roundabout",
    )
    graph = InteractionGraph(scenario_id="scenario", nodes=[], edges=[])

    plan = fragments_to_primitive_composition_plan(fragments, graph, "roundabout")

    assert [actor.behavior for actor in plan.background_actors] == [
        "roundabout_enter",
        "roundabout_circulate",
        "roundabout_exit",
    ]
    assert set(plan.required_primitives) == {
        "roundabout_enter",
        "roundabout_circulate",
        "roundabout_exit",
    }


def test_roundabout_primitive_dispatch_preserves_frenet_phase() -> None:
    lane = Lane(lane_id="ring_entry", centerline=[(0.0, 0.0), (10.0, 0.0)])
    map_info = MapInfo(map_id="roundabout", road_type="roundabout", lanes=[lane])
    route = RouteTemplate(name="enter", maneuver="straight", lane_sequence=["ring_entry"])
    actor = PrimitiveActorPlan(
        actor_id="ego",
        role="roundabout_entering_vehicle",
        route_source="unused_roundabout_enter_route",
        primitive_sequence=[PrimitiveStep(primitive="roundabout_enter", phase="roundabout_enter")],
    )

    path = _build_actor_frenet_path(map_info, actor, route)

    assert path.points
    assert {point.phase for point in path.points} == {"roundabout_enter"}


def test_cut_in_primitive_dispatch_changes_to_adjacent_lane() -> None:
    target_lane = Lane(lane_id="target", centerline=[(0.0, 0.0), (80.0, 0.0)])
    source_lane = Lane(lane_id="source", centerline=[(0.0, 3.5), (80.0, 3.5)])
    map_info = MapInfo(
        map_id="cut_in_map",
        road_type="multi_lane_straight",
        lanes=[target_lane, source_lane],
    )
    route = RouteTemplate(name="source_route", maneuver="straight", lane_sequence=["source"])
    actor = PrimitiveActorPlan(
        actor_id="npc_attack",
        role="cut_in_vehicle",
        route_source="unused_straight_route",
        primitive_sequence=[PrimitiveStep(primitive="cut_in", phase="cut_in")],
    )

    path = _build_actor_frenet_path(map_info, actor, route)

    assert "cut_in" in {point.phase for point in path.points}
    assert path.points[-1].lane_id == "target"


def test_three_way_turn_routes_can_execute_left_turn_conflict_without_straight() -> None:
    map_info = MapInfo(
        map_id="three_way_120_demo",
        road_type="t_intersection",
        description="A clean generated three-way intersection with arm bearings 0.0,120.0,240.0 and 2 lane(s) per directed arm.",
        tags=["t_intersection", "three_way", "left_turn", "right_turn"],
        topology={"intersection_type": "t_intersection"},
        route_templates=[
            RouteTemplate(name="route_left_turn_1", maneuver="left_turn", lane_sequence=["a"]),
            RouteTemplate(name="route_left_turn_2", maneuver="left_turn", lane_sequence=["b"]),
            RouteTemplate(name="route_right_turn_1", maneuver="right_turn", lane_sequence=["c"]),
        ],
    )
    retrieval_result = RetrievalResult(
        map_info=map_info,
        score=RetrievalScore(total=1.0, topology=1.0, tags=1.0, semantic=1.0, route_feasibility=1.0, map_quality=1.0),
        route_candidates=map_info.route_templates[:2],
        conflict_points=[(1.0, 2.0)],
    )
    graph = InteractionGraph(
        scenario_id="three_way_conflict",
        nodes=[
            InteractionNode(actor_id="ego", role="ego", semantic_role="turning_vehicle"),
            InteractionNode(actor_id="npc_attack", role="risk_actor", semantic_role="crossing_vehicle"),
        ],
        edges=[
            InteractionEdge(
                edge_id="edge_core_1",
                actors=["ego", "npc_attack"],
                interaction_type="left_turn_vs_straight_conflict",
                priority="dangerous",
                collision_expected=True,
            )
        ],
    )

    report = retrieve_skills(graph, map_info, retrieval_result)

    item = report.items[0]
    assert item.skill_name == "left_turn_vs_straight_conflict"
    assert item.executable is True
    assert item.missing_conditions == []


def test_opposite_intrusion_query_builds_executable_curve_fragment() -> None:
    map_info = _bidirectional_curve_map_info()
    retrieval_result = RetrievalResult(
        map_info=map_info,
        score=RetrievalScore(total=1.0, topology=1.0, tags=1.0, semantic=1.0, route_feasibility=1.0, map_quality=1.0),
        route_candidates=map_info.route_templates,
    )
    query = ScenarioQuery(
        raw_text="oncoming vehicle intrudes into ego lane on a curve",
        scenario_type="opposite_direction_conflict",
        required_road_types=["curve_road"],
        required_tags=["curve", "bidirectional", "opposite_direction"],
        actor_requirements=[
            ActorRequirement(role="ego", maneuver="straight"),
            ActorRequirement(role="npc", maneuver="straight", relation="opposite_direction"),
        ],
        risk_requirements=RiskRequirements(target_ttc=1.2, min_distance=1.0, collision_expected=False),
        semantic_text="curve road oncoming opposite intrusion",
    )
    detailed = DetailedScenarioDescription.model_validate(
        {
            "scenario_type": "opposite_intrusion",
            "road_type_hint": "curve_road",
            "vehicle_count": 2,
            "detailed_description": "Ego follows the curve while an oncoming vehicle intrudes across the centerline.",
            "actors": [
                {
                    "actor_id": "ego",
                    "role": "curve_following_vehicle",
                    "initial_position": "forward curve lane",
                    "intended_behavior": "route follow",
                    "key_actions": ["route_follow"],
                    "risk_role": "reference_actor",
                },
                {
                    "actor_id": "npc_attack",
                    "role": "oncoming_intrusion_vehicle",
                    "initial_position": "opposite curve lane",
                    "intended_behavior": "intrude toward ego lane then recover",
                    "key_actions": ["route_follow", "intrusion", "recover"],
                    "risk_role": "risk_actor",
                },
            ],
            "timeline": [],
            "main_risk": "oncoming vehicle intrusion into ego lane on a curve",
            "collision_expected": False,
        }
    )

    role_plan = build_actor_role_plan("opposite_intrusion_case", detailed, query)
    graph = build_interaction_graph("opposite_intrusion_case", role_plan, detailed, query)
    skill_report = retrieve_skills(graph, map_info, retrieval_result)
    fragments = draft_scene_fragments("opposite_intrusion_case", role_plan, graph, skill_report, retrieval_result)
    primitive_plan = fragments_to_primitive_composition_plan(fragments, graph, map_info.road_type)

    core_edge = next(edge for edge in graph.edges if edge.priority == "dangerous")
    assert core_edge.interaction_type == "opposite_intrusion"
    item = skill_report.items[0]
    assert item.skill_name == "opposite_intrusion"
    assert item.executable is True
    assert item.missing_conditions == []
    assert primitive_plan.supported is True
    assert primitive_plan.scenario_type == "opposite_intrusion"
    assert primitive_plan.required_primitives == ["route_follow", "intrusion", "recover_to_lane_center"]
    assert primitive_plan.actors[1].primitive_sequence[0].primitive == "intrusion"


def test_merge_conflict_query_builds_executable_ramp_fragment() -> None:
    map_info = MapInfo.model_validate_json(
        Path("data/generated_maps/freeway_ramp/generated_freeway_merge_001/map_info.json").read_text(encoding="utf-8")
    )
    retrieval_result = RetrievalResult(
        map_info=map_info,
        score=RetrievalScore(total=1.0, topology=1.0, tags=1.0, semantic=1.0, route_feasibility=1.0, map_quality=1.0),
        route_candidates=map_info.route_templates[:4],
    )
    query = ScenarioQuery(
        raw_text="freeway ramp merge conflict",
        scenario_type="merge_conflict",
        required_road_types=["freeway_ramp"],
        required_tags=["ramp", "merge"],
        actor_requirements=[
            ActorRequirement(role="ego", maneuver="straight"),
            ActorRequirement(role="npc", maneuver="merge", relation="same_direction"),
        ],
        risk_requirements=RiskRequirements(target_ttc=1.2, min_distance=1.0, collision_expected=False),
        semantic_text="freeway ramp merge conflict same direction mainline",
    )
    detailed = DetailedScenarioDescription.model_validate(
        {
            "scenario_type": "merge_conflict",
            "road_type_hint": "freeway_ramp",
            "vehicle_count": 2,
            "detailed_description": "A ramp vehicle merges into the mainline near ego.",
            "actors": [
                {
                    "actor_id": "ego",
                    "role": "mainline_vehicle",
                    "initial_position": "mainline",
                    "intended_behavior": "route follow",
                    "key_actions": ["route_follow"],
                    "risk_role": "reference_actor",
                },
                {
                    "actor_id": "npc_attack",
                    "role": "ramp_merging_vehicle",
                    "initial_position": "ramp",
                    "intended_behavior": "merge into mainline",
                    "key_actions": ["merge"],
                    "risk_role": "risk_actor",
                },
            ],
            "timeline": [],
            "main_risk": "ramp vehicle merges close to mainline ego",
            "collision_expected": False,
        }
    )

    role_plan = build_actor_role_plan("merge_conflict_case", detailed, query)
    graph = build_interaction_graph("merge_conflict_case", role_plan, detailed, query)
    skill_report = retrieve_skills(graph, map_info, retrieval_result)
    fragments = draft_scene_fragments("merge_conflict_case", role_plan, graph, skill_report, retrieval_result)
    primitive_plan = fragments_to_primitive_composition_plan(fragments, graph, map_info.road_type)

    item = skill_report.items[0]
    assert item.skill_name == "merge_conflict"
    assert item.executable is True
    assert primitive_plan.supported is True
    assert primitive_plan.scenario_type == "merge_conflict"
    assert primitive_plan.actors[1].route_source == "retrieved_merge_route"
    assert primitive_plan.actors[1].primitive_sequence[0].primitive == "merge"


def _bidirectional_curve_map_info() -> MapInfo:
    return MapInfo(
        map_id="bidirectional_curve_demo",
        road_type="curve_road",
        tags=["synthetic", "clean", "curve", "bidirectional", "opposite_direction", "undivided"],
        topology={"has_opposite_direction": True},
        lanes=[
            Lane(lane_id="forward_0", centerline=[(0.0, 0.0), (15.0, 2.0), (30.0, 10.0), (45.0, 22.0)]),
            Lane(lane_id="backward_0", centerline=[(45.0, 25.2), (30.0, 13.2), (15.0, 5.2), (0.0, 3.2)]),
        ],
        route_templates=[
            RouteTemplate(name="route_forward", maneuver="straight", lane_sequence=["forward_0"], relation="same_direction"),
            RouteTemplate(name="route_oncoming", maneuver="straight", lane_sequence=["backward_0"], relation="opposite_direction"),
        ],
    )


def test_three_way_straight_fallback_prefers_unused_turn_route() -> None:
    map_info = MapInfo(
        map_id="three_way_no_straight",
        road_type="t_intersection",
        tags=["t_intersection", "three_way"],
        lanes=[
            Lane(lane_id="a", centerline=[(0.0, 0.0), (1.0, 0.0)]),
            Lane(lane_id="b", centerline=[(0.0, 1.0), (1.0, 1.0)]),
        ],
        route_templates=[
            RouteTemplate(name="route_left_turn_1", maneuver="left_turn", lane_sequence=["a"]),
            RouteTemplate(name="route_left_turn_2", maneuver="left_turn", lane_sequence=["b"]),
        ],
    )
    retrieval_result = RetrievalResult(
        map_info=map_info,
        score=RetrievalScore(total=1.0, topology=1.0, tags=1.0, semantic=1.0, route_feasibility=1.0, map_quality=1.0),
        route_candidates=map_info.route_templates,
        conflict_points=[(0.5, 0.5)],
    )

    ego_route = _select_route("retrieved_left_turn_route", map_info, retrieval_result, used=set())
    risk_route = _select_route("retrieved_straight_route", map_info, retrieval_result, used={ego_route.name})

    assert ego_route.name == "route_left_turn_1"
    assert risk_route.name == "route_left_turn_2"


def test_core_intersection_route_binding_avoids_same_start_lane_for_risk_actor() -> None:
    map_info = MapInfo(
        map_id="route_binding_demo",
        road_type="t_intersection",
        tags=["t_intersection", "three_way", "left_turn", "straight"],
        lanes=[
            Lane(lane_id="arm_1_in_2", centerline=[(0.0, 0.0), (10.0, 10.0)]),
            Lane(lane_id="arm_1_in_0", centerline=[(0.0, -2.0), (10.0, 8.0)]),
            Lane(lane_id="arm_2_out_2", centerline=[(10.0, 10.0), (20.0, 10.0)]),
            Lane(lane_id="arm_2_out_0", centerline=[(10.0, 8.0), (20.0, 8.0)]),
            Lane(lane_id="arm_3_out_1", centerline=[(10.0, 10.0), (10.0, 20.0)]),
            Lane(lane_id="arm_3_in_1", centerline=[(20.0, 0.0), (10.0, 10.0)]),
        ],
        route_templates=[
            RouteTemplate(name="ego_left", maneuver="left_turn", lane_sequence=["arm_1_in_2", "arm_3_out_1"]),
            RouteTemplate(name="bad_same_entry_straight", maneuver="straight", lane_sequence=["arm_1_in_2", "arm_2_out_2"]),
            RouteTemplate(name="bad_same_arm_straight", maneuver="straight", lane_sequence=["arm_1_in_0", "arm_2_out_0"]),
            RouteTemplate(name="valid_crossing_straight", maneuver="straight", lane_sequence=["arm_3_in_1", "arm_2_out_2"]),
        ],
    )
    retrieval_result = RetrievalResult(
        map_info=map_info,
        score=RetrievalScore(total=1.0, topology=1.0, tags=1.0, semantic=1.0, route_feasibility=1.0, map_quality=1.0),
        route_candidates=map_info.route_templates,
        conflict_points=[(10.0, 10.0)],
    )
    plan = PrimitiveCompositionPlan(
        scenario_type="left_turn_conflict",
        actors=[
            PrimitiveActorPlan(actor_id="ego", role="ego", route_source="retrieved_left_turn_route"),
            PrimitiveActorPlan(actor_id="npc_attack", role="risk_actor", route_source="retrieved_straight_route"),
        ],
        interactions=[
            InteractionSpec(
                interaction_type="left_turn_vs_straight_conflict",
                reference_actor_id="ego",
                risk_actor_id="npc_attack",
            )
        ],
    )

    bindings = _bind_routes(map_info, retrieval_result, plan)

    assert bindings["ego"].name == "ego_left"
    assert bindings["npc_attack"].name == "valid_crossing_straight"
    assert bindings["ego"].lane_sequence[0] != bindings["npc_attack"].lane_sequence[0]


def test_core_intersection_route_binding_rejects_route_with_conflict_behind_actor() -> None:
    map_info = MapInfo(
        map_id="directional_route_binding_demo",
        road_type="t_intersection",
        tags=["t_intersection", "three_way", "left_turn", "straight"],
        lanes=[
            Lane(lane_id="arm_1_in_0", centerline=[(0.0, 0.0), (10.0, 0.0)]),
            Lane(lane_id="arm_2_out_0", centerline=[(5.0, 0.0), (20.0, 0.0)]),
            Lane(lane_id="arm_3_in_0", centerline=[(5.0, -10.0), (5.0, 10.0)]),
        ],
        route_templates=[
            RouteTemplate(name="ego_left", maneuver="left_turn", lane_sequence=["arm_1_in_0"]),
            RouteTemplate(name="bad_outgoing_straight", maneuver="straight", lane_sequence=["arm_2_out_0"]),
            RouteTemplate(name="valid_forward_crossing", maneuver="straight", lane_sequence=["arm_3_in_0"]),
        ],
    )
    retrieval_result = RetrievalResult(
        map_info=map_info,
        score=RetrievalScore(total=1.0, topology=1.0, tags=1.0, semantic=1.0, route_feasibility=1.0, map_quality=1.0),
        route_candidates=map_info.route_templates,
        conflict_points=[(5.0, 0.0)],
    )
    plan = PrimitiveCompositionPlan(
        scenario_type="left_turn_conflict",
        actors=[
            PrimitiveActorPlan(actor_id="ego", role="ego", route_source="retrieved_left_turn_route"),
            PrimitiveActorPlan(actor_id="npc_attack", role="risk_actor", route_source="retrieved_straight_route"),
        ],
        interactions=[
            InteractionSpec(
                interaction_type="left_turn_vs_straight_conflict",
                reference_actor_id="ego",
                risk_actor_id="npc_attack",
            )
        ],
    )

    bindings = _bind_routes(map_info, retrieval_result, plan)

    assert bindings["npc_attack"].name == "valid_forward_crossing"


def test_roundabout_cut_in_binding_prefers_same_ring_segment_and_unique_auxiliary_routes() -> None:
    map_info = MapInfo(
        map_id="roundabout_binding_demo",
        road_type="roundabout",
        tags=["roundabout", "merge", "adjacent_lane", "multi_lane"],
        topology={"has_adjacent_lane": True},
        lanes=[
            Lane(lane_id="ring_0_0", centerline=[(0.0, 0.0), (10.0, 0.0)]),
            Lane(lane_id="ring_1_0", centerline=[(10.0, 0.0), (20.0, 0.0)]),
            Lane(lane_id="ring_0_1", centerline=[(0.0, 3.2), (10.0, 3.2)]),
            Lane(lane_id="ring_1_1", centerline=[(10.0, 3.2), (20.0, 3.2)]),
            Lane(lane_id="ring_2_0", centerline=[(0.0, 1.2), (10.0, 1.2)]),
            Lane(lane_id="ring_3_0", centerline=[(10.0, 1.2), (20.0, 1.2)]),
            Lane(lane_id="ring_4_0", centerline=[(0.0, 8.0), (10.0, 8.0)]),
            Lane(lane_id="ring_5_0", centerline=[(10.0, 8.0), (20.0, 8.0)]),
        ],
        route_templates=[
            RouteTemplate(name="ego_ring", maneuver="straight", lane_sequence=["ring_0_0", "ring_1_0"]),
            RouteTemplate(name="adjacent_ring", maneuver="straight", lane_sequence=["ring_0_1", "ring_1_1"]),
            RouteTemplate(name="geometrically_closer_other_segment", maneuver="straight", lane_sequence=["ring_2_0", "ring_3_0"]),
            RouteTemplate(name="background_ring", maneuver="straight", lane_sequence=["ring_4_0", "ring_5_0"]),
        ],
    )
    retrieval = RetrievalResult(
        map_info=map_info,
        score=RetrievalScore(total=1.0, topology=1.0, tags=1.0, semantic=1.0, route_feasibility=1.0, map_quality=1.0),
        route_candidates=[map_info.route_templates[0]],
    )
    plan = PrimitiveCompositionPlan(
        scenario_type="roundabout_merge_conflict",
        road_type="roundabout",
        actors=[
            PrimitiveActorPlan(actor_id="ego", role="reference_vehicle", route_source="retrieved_straight_route"),
            PrimitiveActorPlan(actor_id="npc_attack", role="risk_actor", route_source="unused_straight_route"),
        ],
        interactions=[
            InteractionSpec(
                interaction_type="roundabout_merge_conflict",
                reference_actor_id="ego",
                risk_actor_id="npc_attack",
            )
        ],
        background_actors=[
            BackgroundActorSpec(actor_id="npc_attack2", route_source="unused_straight_route"),
            BackgroundActorSpec(actor_id="npc_bg_1", route_source="unused_straight_route"),
        ],
    )

    bindings = _bind_routes(map_info, retrieval, plan)

    assert bindings["npc_attack"].name == "adjacent_ring"
    assert len({route.name for route in bindings.values()}) == len(bindings)


def test_roundabout_fragment_plan_uses_requested_exit_and_diverse_background_routes() -> None:
    core = SceneFragment(
        fragment_id="frag_core_1",
        skill_name="roundabout_merge_conflict",
        fragment_type="dangerous",
        actors=["ego", "npc_attack"],
        interaction_edge_id="edge_core_1",
        route_sources={"ego": "unused_roundabout_exit_route", "npc_attack": "unused_roundabout_circulate_route"},
        occupied_region=OccupiedRegion(owner="frag_core_1", priority="core_dangerous"),
        primitive_plan={
            "interaction_type": "roundabout_merge_conflict",
            "roundabout_exit_bearing_deg": 150.0,
            "support_actor_ids": ["npc_bg_1"],
        },
    )
    background = SceneFragment(
        fragment_id="frag_background_1",
        skill_name="platoon_background",
        fragment_type="background",
        actors=["npc_bg_2", "npc_bg_3", "npc_bg_4"],
        occupied_region=OccupiedRegion(owner="frag_background_1", priority="background"),
    )
    graph = InteractionGraph(
        scenario_id="roundabout_exit_plan",
        nodes=[
            InteractionNode(actor_id="ego", role="ego", semantic_role="roundabout_exit_vehicle"),
            InteractionNode(actor_id="npc_attack", role="risk_actor", semantic_role="cut_in_vehicle"),
        ],
        edges=[
            InteractionEdge(
                edge_id="edge_core_1",
                actors=["ego", "npc_attack"],
                interaction_type="roundabout_merge_conflict",
                priority="dangerous",
            )
        ],
        core_edge_id="edge_core_1",
    )

    plan = fragments_to_primitive_composition_plan([core, background], graph, "roundabout")

    assert plan.actors[0].route_source == "roundabout_exit_bearing:150"
    assert plan.actors[0].primitive_sequence[0].phase == "roundabout_exit"
    assert plan.actors[1].route_source == "unused_roundabout_circulate_route"
    assert plan.actors[1].target_speed == 5.5
    assert plan.actors[2].actor_id == "npc_bg_1"
    assert plan.actors[2].route_source == "roundabout_exit_follow_bearing:150"
    assert plan.actors[2].primitive_sequence[0].phase == "follow_exit_vehicle"
    assert {item.route_source for item in plan.background_actors} == {
        "unused_roundabout_enter_route",
        "unused_roundabout_circulate_route",
        "unused_roundabout_exit_route",
    }


def test_auxiliary_risk_actor_is_preserved_as_support_actor() -> None:
    role_plan = ActorRolePlan(
        scenario_id="support_actor_demo",
        vehicle_count=4,
        actors=[
            ActorRole(actor_id="ego", role="ego", semantic_role="exit_vehicle"),
            ActorRole(actor_id="npc_attack", role="risk_actor", semantic_role="cut_in_vehicle"),
            ActorRole(actor_id="npc_bg_1", role="risk_actor", semantic_role="following_vehicle"),
            ActorRole(actor_id="npc_bg_2", role="background_actor", semantic_role="circulating_vehicle"),
        ],
        core_actor_ids=["ego", "npc_attack", "npc_bg_1"],
        background_actor_ids=["npc_bg_2"],
    )

    assert _auxiliary_risk_actor_ids(role_plan, ["ego", "npc_attack"]) == ["npc_bg_1"]


def test_roundabout_exit_bearing_is_extracted_from_ego_intent() -> None:
    detailed = DetailedScenarioDescription(
        scenario_type="roundabout_merge_conflict",
        road_type_hint="roundabout",
        vehicle_count=3,
        detailed_description="Ego circulates toward Arm A while other traffic stays on the ring.",
        actors=[
            {
                "actor_id": "ego",
                "role": "turning_vehicle",
                "intended_behavior": "signals and exits the roundabout at the 0 degree arm",
                "risk_role": "reference_actor",
            }
        ],
        main_risk="cut-in at the exit",
    )

    assert _extract_roundabout_exit_bearing(detailed) == 0.0


def test_roundabout_exit_route_binding_selects_requested_bearing() -> None:
    map_info = MapInfo(
        map_id="roundabout_exit_binding",
        road_type="roundabout",
        lanes=[
            Lane(lane_id="ring_0_0", centerline=[(10.0, 0.0), (9.0, 1.0)]),
            Lane(lane_id="ring_1_0", centerline=[(-8.0, 5.0), (-9.0, 4.0)]),
            Lane(lane_id="r0_to_approach_1_0", centerline=[(9.0, 1.0), (30.0, 0.0)]),
            Lane(lane_id="r1_to_approach_2_0", centerline=[(-9.0, 4.0), (-25.98, 15.0)]),
        ],
        route_templates=[
            RouteTemplate(name="exit_0", maneuver="right_turn", lane_sequence=["ring_0_0", "r0_to_approach_1_0"]),
            RouteTemplate(name="exit_150", maneuver="right_turn", lane_sequence=["ring_1_0", "r1_to_approach_2_0"]),
        ],
    )
    retrieval = RetrievalResult(
        map_info=map_info,
        score=RetrievalScore(total=1.0, topology=1.0, tags=1.0, semantic=1.0, route_feasibility=1.0, map_quality=1.0),
        route_candidates=map_info.route_templates,
    )

    route = _select_route("roundabout_exit_bearing:150", map_info, retrieval, set())

    assert route.name == "exit_150"


def test_roundabout_risk_route_cuts_from_inner_ring_to_reference_exit() -> None:
    map_info = MapInfo(
        map_id="roundabout_exit_cut_in",
        road_type="roundabout",
        lanes=[
            Lane(lane_id="ring_0_0", centerline=[(10.0, 0.0), (9.0, 1.0)]),
            Lane(lane_id="ring_0_1", centerline=[(7.0, 0.0), (6.0, 1.0)]),
            Lane(lane_id="ring_0_2", centerline=[(4.0, 0.0), (3.0, 1.0)]),
            Lane(lane_id="ring_1_1", centerline=[(6.0, 1.0), (5.0, 2.0)]),
            Lane(lane_id="ring_1_2", centerline=[(3.0, 1.0), (2.0, 2.0)]),
            Lane(lane_id="r0_to_approach_1_0", centerline=[(9.0, 1.0), (30.0, 0.0)]),
        ],
        route_templates=[
            RouteTemplate(name="ego_exit", maneuver="right_turn", lane_sequence=["ring_0_0", "r0_to_approach_1_0"]),
            RouteTemplate(name="inner_ring_1", maneuver="straight", lane_sequence=["ring_0_1", "ring_1_1"]),
            RouteTemplate(name="inner_ring_2", maneuver="straight", lane_sequence=["ring_0_2", "ring_1_2"]),
        ],
    )
    retrieval = RetrievalResult(
        map_info=map_info,
        score=RetrievalScore(total=1.0, topology=1.0, tags=1.0, semantic=1.0, route_feasibility=1.0, map_quality=1.0),
        route_candidates=map_info.route_templates,
    )
    plan = PrimitiveCompositionPlan(
        scenario_type="roundabout_merge_conflict",
        road_type="roundabout",
        actors=[
            PrimitiveActorPlan(actor_id="ego", role="roundabout_exit_vehicle", route_source="roundabout_exit_bearing:0"),
            PrimitiveActorPlan(actor_id="npc_attack", role="roundabout_exit_cut_in_vehicle", route_source="unused_roundabout_circulate_route"),
        ],
        interactions=[
            InteractionSpec(
                interaction_type="roundabout_merge_conflict",
                reference_actor_id="ego",
                risk_actor_id="npc_attack",
            )
        ],
    )

    bindings = _bind_routes(map_info, retrieval, plan)

    assert bindings["ego"].lane_sequence[-1] == "r0_to_approach_1_0"
    assert bindings["npc_attack"].lane_sequence[-1] == "r0_to_approach_1_0"
    assert bindings["npc_attack"].lane_sequence[0].startswith("ring_0_")
    assert bindings["npc_attack"].lane_sequence[0] != "ring_0_0"


def test_pipeline_runs_with_interaction_graph_rule_fallback(tmp_path: Path) -> None:
    result = run_llm_pipeline(
        "主车跟随慢车后向左变道超车，目标车道后方快车接近形成风险",
        output_root=tmp_path,
        scenario_id="pipeline_rule_demo",
        use_llm=False,
        generate_missing_maps=False,
    )

    assert result.status == "ok"
    assert result.query_source == "rules"
    assert result.maneuver_source == "interaction_graph"
    assert Path(result.generation["visualization_path"]).exists()
    assert Path(result.artifacts["interaction_graph_json"]).exists()
    assert (tmp_path / "pipeline_rule_demo" / "pipeline_report.json").exists()


def test_pipeline_records_langchain_stage_trace_with_mock_runner(tmp_path: Path) -> None:
    runner = FakeStageRunner(
        [
            _lane_change_expansion_payload(),
            _lane_change_query_payload(),
            _lane_change_expansion_payload(),
        ]
    )

    result = run_llm_pipeline(
        "ego follows a slow vehicle then changes lane while a fast target-lane vehicle approaches",
        output_root=tmp_path,
        scenario_id="pipeline_langchain_trace_demo",
        use_llm=True,
        generate_missing_maps=False,
        stage_runner=runner,
    )

    trace_dir = tmp_path / "pipeline_langchain_trace_demo" / "llm_trace"
    report = json.loads((tmp_path / "pipeline_langchain_trace_demo" / "pipeline_report.json").read_text(encoding="utf-8"))

    assert result.status == "ok"
    assert result.expansion_source == "langchain"
    assert result.query_source == "langchain"
    assert result.map_aware_expansion_source == "langchain"
    assert len(result.llm_trace) == 3
    assert report["llm_trace"][0]["source"] == "langchain"
    assert (trace_dir / "scenario_expansion_prompt.txt").exists()
    assert (trace_dir / "scenario_expansion_raw_response.txt").exists()
    assert (trace_dir / "scenario_expansion_parsed.json").exists()
    assert (trace_dir / "scenario_expansion_error.txt").exists()


def test_pipeline_generates_missing_roundabout_and_executes_cut_in_fragment(tmp_path: Path) -> None:
    runner = FakeStageRunner(
        [
            _roundabout_cut_in_expansion_payload(),
            _roundabout_cut_in_query_payload(),
            _roundabout_cut_in_expansion_payload(),
        ]
    )
    maps_root = tmp_path / "maps"

    result = run_llm_pipeline(
        "generate a five-vehicle roundabout exit cut-in near miss",
        output_root=tmp_path,
        maps_root=maps_root,
        scenario_id="pipeline_roundabout_cut_in_demo",
        use_llm=True,
        generate_missing_maps=True,
        stage_runner=runner,
    )

    scenario_dir = tmp_path / "pipeline_roundabout_cut_in_demo" / "scenario"
    primitive_plan = json.loads((scenario_dir / "primitive_composition_plan.json").read_text(encoding="utf-8"))
    composer_report = json.loads((scenario_dir / "primitive_composer_report.json").read_text(encoding="utf-8"))
    skill_report = json.loads((tmp_path / "pipeline_roundabout_cut_in_demo" / "skill_retrieval_report.json").read_text(encoding="utf-8"))

    assert result.status == "ok"
    assert result.selected_map["road_type"] == "roundabout"
    assert (maps_root / "roundabout" / "generated_roundabout_001" / "map_info.json").exists()
    assert primitive_plan["scenario_type"] == "cut_in_risk"
    assert composer_report["risk"]["passed"] is True
    assert composer_report["risk"]["min_distance"] <= primitive_plan["interactions"][0]["target_min_distance"] + 1.5
    assert any(item["skill_name"] == "cut_in_risk" and item["executable"] for item in skill_report["items"])
    assert Path(result.generation["trajectory_path"]).exists()
    assert Path(result.generation["visualization_path"]).exists()


def test_pipeline_generates_constrained_roundabout_from_live_style_merge_query(tmp_path: Path) -> None:
    runner = FakeStageRunner(
        [
            _three_arm_roundabout_merge_expansion_payload(),
            _three_arm_roundabout_merge_query_payload(),
            _three_arm_roundabout_merge_expansion_payload(),
        ]
    )
    maps_root = tmp_path / "maps"

    result = run_llm_pipeline(
        "generate a three-arm roundabout with 150,150,60 degree gaps and six lanes; create a merge conflict",
        output_root=tmp_path,
        maps_root=maps_root,
        scenario_id="pipeline_three_arm_roundabout_merge_demo",
        use_llm=True,
        generate_missing_maps=True,
        stage_runner=runner,
    )

    scenario_dir = tmp_path / "pipeline_three_arm_roundabout_merge_demo" / "scenario"
    generated_map = MapInfo.model_validate_json(
        (maps_root / "roundabout" / "generated_roundabout_001" / "map_info.json").read_text(encoding="utf-8")
    )
    constraints = extract_map_generation_constraints(ScenarioQuery.model_validate(result.query))

    assert result.status == "ok"
    assert result.selected_map["road_type"] == "roundabout"
    assert result.query["scenario_type"] == "roundabout_merge_conflict"
    assert "merge_conflict" not in result.query["required_tags"]
    assert evaluate_map_generation_constraints(generated_map, constraints) == []
    assert (scenario_dir / "trajectory.json").exists()
    assert (scenario_dir / "visualization.png").exists()


def test_pipeline_executes_four_vehicle_freeway_cut_in_with_background(tmp_path: Path) -> None:
    result = run_llm_pipeline(
        "Generate a 4 vehicle freeway mainline cut-in risk scene: ego drives on the mainline, "
        "an adjacent-lane risk vehicle approaches and cuts in ahead of ego, and two background "
        "vehicles use safe non-core routes.",
        output_root=tmp_path,
        scenario_id="pipeline_freeway_cut_in_background_demo",
        use_llm=False,
        generate_missing_maps=False,
    )

    scenario_dir = tmp_path / "pipeline_freeway_cut_in_background_demo" / "scenario"
    primitive_plan = json.loads((scenario_dir / "primitive_composition_plan.json").read_text(encoding="utf-8"))
    composer_report = json.loads((scenario_dir / "primitive_composer_report.json").read_text(encoding="utf-8"))
    validation = json.loads((scenario_dir / "validation_report.json").read_text(encoding="utf-8"))
    bindings = composer_report["route_bindings"]
    background_lanes = {
        tuple(route["lane_sequence"])
        for actor_id, route in bindings.items()
        if actor_id.startswith("npc_bg_")
    }

    assert result.status == "ok"
    assert result.selected_map["road_type"] == "freeway_mainline"
    assert primitive_plan["scenario_type"] == "cut_in_risk"
    assert composer_report["risk"]["passed"] is True
    assert validation["passed"] is True
    assert len(background_lanes) >= 2
    assert Path(result.generation["trajectory_path"]).exists()


def test_pipeline_executes_five_vehicle_roundabout_exit_cut_in_with_background(tmp_path: Path) -> None:
    result = run_llm_pipeline(
        "\u751f\u6210\u4e00\u4e2a\u4e94\u8f66\u73af\u5c9b\u573a\u666f\uff1a\u4e3b\u8f66\u51c6\u5907\u9a76\u51fa\u73af\u5c9b\uff0c"
        "\u76f8\u90bb\u5185\u4fa7\u8f66\u8f86\u5feb\u901f\u63a5\u8fd1\u5e76\u5207\u5165\u51fa\u53e3\u8def\u5f84\uff0c"
        "\u80cc\u666f\u8f66\u5305\u542b\u5165\u73af\u3001\u73af\u884c\u548c\u9a76\u51fa\u3002",
        output_root=tmp_path,
        scenario_id="pipeline_roundabout_cut_in_existing_demo",
        use_llm=False,
        generate_missing_maps=False,
    )

    scenario_dir = tmp_path / "pipeline_roundabout_cut_in_existing_demo" / "scenario"
    primitive_plan = json.loads((scenario_dir / "primitive_composition_plan.json").read_text(encoding="utf-8"))
    composer_report = json.loads((scenario_dir / "primitive_composer_report.json").read_text(encoding="utf-8"))
    validation = json.loads((scenario_dir / "validation_report.json").read_text(encoding="utf-8"))
    ego_lanes = set(composer_report["route_bindings"]["ego"]["lane_sequence"])
    attack_lanes = set(composer_report["route_bindings"]["npc_attack"]["lane_sequence"])

    assert result.status == "ok"
    assert result.selected_map["road_type"] == "roundabout"
    assert primitive_plan["scenario_type"] == "cut_in_risk"
    assert len(primitive_plan["background_actors"]) == 3
    assert not ego_lanes & attack_lanes
    assert composer_report["risk"]["collision"] is False
    assert validation["passed"] is True


def test_pipeline_executes_four_vehicle_ramp_merge_with_background(tmp_path: Path) -> None:
    result = run_llm_pipeline(
        "Generate a 4 vehicle freeway ramp merge conflict scene: ego travels on the mainline, "
        "a ramp vehicle merges into the mainline near ego, and two background vehicles stay safe.",
        output_root=tmp_path,
        scenario_id="pipeline_ramp_merge_background_demo",
        use_llm=False,
        generate_missing_maps=False,
    )

    scenario_dir = tmp_path / "pipeline_ramp_merge_background_demo" / "scenario"
    primitive_plan = json.loads((scenario_dir / "primitive_composition_plan.json").read_text(encoding="utf-8"))
    composer_report = json.loads((scenario_dir / "primitive_composer_report.json").read_text(encoding="utf-8"))
    validation = json.loads((scenario_dir / "validation_report.json").read_text(encoding="utf-8"))

    assert result.status == "ok"
    assert result.selected_map["road_type"] == "freeway_ramp"
    assert primitive_plan["scenario_type"] == "merge_conflict"
    assert "merge" in primitive_plan["required_primitives"]
    assert composer_report["risk"]["passed"] is True
    assert validation["passed"] is True
    assert Path(result.generation["trajectory_path"]).exists()
    assert Path(result.generation["visualization_path"]).exists()


def test_pipeline_falls_back_to_rules_without_api_key(tmp_path: Path, monkeypatch) -> None:
    for name in [
        "DEEPSEEK_API_KEY",
        "ANTHROPIC_BASE_URL",
        "ANTHROPIC_AUTH_TOKEN",
        "ANTHROPIC_MODEL",
    ]:
        monkeypatch.delenv(name, raising=False)

    result = run_llm_pipeline(
        "主车跟随慢车后向左变道超车，目标车道后方快车接近形成风险",
        output_root=tmp_path,
        scenario_id="pipeline_no_key_fallback_demo",
        use_llm=True,
        generate_missing_maps=False,
    )

    assert result.status == "ok"
    assert result.expansion_source == "rules_fallback"
    assert result.query_source == "rules_fallback"
    assert result.llm_trace
    assert all(item["source"] == "failed" for item in result.llm_trace)
    assert (tmp_path / "pipeline_no_key_fallback_demo" / "pipeline_report.json").exists()


def test_pipeline_uses_scene_fragments_for_t_intersection(tmp_path: Path) -> None:
    result = run_llm_pipeline(
        "我需要生成一个有四辆车，在T字路口，主车从左向右转弯之后，被对向车撞击的场景",
        output_root=tmp_path,
        scenario_id="pipeline_t_intersection_primitive_demo",
        use_llm=False,
        generate_missing_maps=False,
    )

    scenario_dir = tmp_path / "pipeline_t_intersection_primitive_demo" / "scenario"
    validation = json.loads((scenario_dir / "validation_report.json").read_text(encoding="utf-8"))

    assert result.status == "ok"
    assert result.selected_map["road_type"] == "t_intersection"
    assert result.primitive_composition_source == "scene_fragment_composer"
    assert Path(result.generation["trajectory_path"]).exists()
    assert (scenario_dir / "primitive_composition_plan.json").exists()
    assert (scenario_dir / "primitive_composer_report.json").exists()
    assert (tmp_path / "pipeline_t_intersection_primitive_demo" / "actor_role_plan.json").exists()
    assert (tmp_path / "pipeline_t_intersection_primitive_demo" / "interaction_graph.json").exists()
    assert (tmp_path / "pipeline_t_intersection_primitive_demo" / "skill_retrieval_report.json").exists()
    assert (tmp_path / "pipeline_t_intersection_primitive_demo" / "scene_fragments.json").exists()
    assert (tmp_path / "pipeline_t_intersection_primitive_demo" / "resource_allocation_report.json").exists()
    assert validation["passed"] is True


def test_pipeline_executes_curve_opposite_intrusion_fragment(tmp_path: Path) -> None:
    result = run_llm_pipeline(
        "generate a bidirectional curved road scene where an oncoming vehicle intrudes into the ego lane",
        output_root=tmp_path,
        scenario_id="pipeline_curve_opposite_intrusion_demo",
        use_llm=False,
        generate_missing_maps=False,
    )

    scenario_dir = tmp_path / "pipeline_curve_opposite_intrusion_demo" / "scenario"
    primitive_plan = json.loads((scenario_dir / "primitive_composition_plan.json").read_text(encoding="utf-8"))
    composer_report = json.loads((scenario_dir / "primitive_composer_report.json").read_text(encoding="utf-8"))
    validation = json.loads((scenario_dir / "validation_report.json").read_text(encoding="utf-8"))

    assert result.status == "ok"
    assert result.selected_map["road_type"] == "curve_road"
    assert primitive_plan["scenario_type"] == "opposite_intrusion"
    assert "intrusion" in primitive_plan["required_primitives"]
    assert composer_report["risk"]["passed"] is True
    assert validation["passed"] is True
    assert Path(result.generation["trajectory_path"]).exists()
    assert Path(result.generation["temporal_visualization_path"]).exists()


def test_pipeline_writes_map_aware_expansion_and_uses_it_for_roles(tmp_path: Path) -> None:
    result = run_llm_pipeline(
        "生成一个T字路口转弯和直行车碰撞的场景",
        output_root=tmp_path,
        scenario_id="pipeline_map_aware_demo",
        use_llm=False,
        generate_missing_maps=False,
    )

    map_aware_path = tmp_path / "pipeline_map_aware_demo" / "map_aware_detailed_scenario_description.json"
    role_plan_path = tmp_path / "pipeline_map_aware_demo" / "actor_role_plan.json"
    refined = json.loads(map_aware_path.read_text(encoding="utf-8"))
    role_plan = json.loads(role_plan_path.read_text(encoding="utf-8"))

    assert result.status == "ok"
    assert result.map_aware_expansion_source == "rules"
    assert result.artifacts["map_aware_detailed_scenario_description_json"] == str(map_aware_path)
    assert refined["road_type_hint"] == "t_intersection"
    assert "selected map" in refined["detailed_description"].lower()
    assert role_plan["vehicle_count"] >= 4
    assert "npc_bg_1" in {actor["actor_id"] for actor in role_plan["actors"]}


def test_pipeline_executes_roundabout_entry_merge_without_fake_trajectory(tmp_path: Path) -> None:
    result = run_llm_pipeline(
        "生成一个环岛入口汇入冲突危险场景",
        output_root=tmp_path,
        scenario_id="pipeline_roundabout_entry_merge_demo",
        use_llm=False,
        generate_missing_maps=False,
    )

    scenario_dir = tmp_path / "pipeline_roundabout_entry_merge_demo" / "scenario"
    skill_report = json.loads(
        (tmp_path / "pipeline_roundabout_entry_merge_demo" / "skill_retrieval_report.json").read_text(encoding="utf-8")
    )
    validation = json.loads((scenario_dir / "validation_report.json").read_text(encoding="utf-8"))

    assert result.status == "ok"
    assert result.selected_map["road_type"] == "roundabout"
    assert any(item["executable"] for item in skill_report["items"])
    assert validation["passed"] is True
    assert (scenario_dir / "trajectory.json").exists()
    assert (scenario_dir / "visualization.png").exists()
    assert (scenario_dir / "temporal_visualization.png").exists()
