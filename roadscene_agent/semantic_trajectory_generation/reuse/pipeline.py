"""Default module-2 pipeline based on InteractionGraph and SceneFragments."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field

from roadscene_agent.llm.schemas import DetailedScenarioDescription
from roadscene_agent.road_rag.schemas import RetrievalResult, ScenarioQuery
from roadscene_agent.semantic_trajectory_generation.composer import compose_primitive_scenario
from roadscene_agent.semantic_trajectory_generation.export.writer import write_json_model
from roadscene_agent.semantic_trajectory_generation.reuse.actor_roles import build_actor_role_plan
from roadscene_agent.semantic_trajectory_generation.reuse.interaction_graph import build_interaction_graph
from roadscene_agent.semantic_trajectory_generation.reuse.lane_change_executor import execute_lane_change_overtake_fragment
from roadscene_agent.semantic_trajectory_generation.reuse.resource_allocator import allocate_resources
from roadscene_agent.semantic_trajectory_generation.reuse.scene_fragment_composer import (
    build_composed_scenario_plan,
    draft_scene_fragments,
    fragments_to_primitive_composition_plan,
)
from roadscene_agent.semantic_trajectory_generation.reuse.skill_retriever import retrieve_skills


class SceneReuseGenerationResult(BaseModel):
    scenario_id: str
    output_dir: str
    actor_role_plan_path: str
    interaction_graph_path: str
    skill_retrieval_report_path: str
    scene_fragments_path: str
    resource_allocation_report_path: str
    composed_scenario_plan_path: str
    primitive_composition_plan_path: str | None = None
    primitive_composer_report_path: str | None = None
    primitive_style_report_path: str | None = None
    anchor_plan_path: str | None = None
    frenet_path_path: str | None = None
    xy_path_path: str | None = None
    timing_plan_path: str | None = None
    trajectory_path: str | None = None
    validation_report_path: str | None = None
    visualization_path: str | None = None
    temporal_visualization_path: str | None = None
    validation_passed: bool = False
    composer_report: dict[str, Any] = Field(default_factory=dict)
    unsupported_reason: str | None = None


def generate_reusable_scene(
    request: str,
    detailed: DetailedScenarioDescription,
    query: ScenarioQuery,
    retrieval_result: RetrievalResult,
    output_dir: str | Path,
    scenario_id: str,
    dt: float = 0.1,
) -> SceneReuseGenerationResult:
    target_dir = Path(output_dir)
    target_dir.mkdir(parents=True, exist_ok=True)
    map_info = retrieval_result.map_info

    role_plan = build_actor_role_plan(scenario_id, detailed, query)
    graph = build_interaction_graph(scenario_id, role_plan, detailed, query)
    skill_report = retrieve_skills(graph, map_info, retrieval_result)
    fragments = draft_scene_fragments(scenario_id, role_plan, graph, skill_report, retrieval_result, detailed=detailed)
    fragments, allocation_report = allocate_resources(scenario_id, retrieval_result, fragments)
    composed_plan = build_composed_scenario_plan(scenario_id, map_info.map_id, fragments)
    primitive_plan = fragments_to_primitive_composition_plan(fragments, graph, map_info.road_type)

    actor_role_path = write_json_model(role_plan, target_dir / "actor_role_plan.json")
    graph_path = write_json_model(graph, target_dir / "interaction_graph.json")
    skill_report_path = write_json_model(skill_report, target_dir / "skill_retrieval_report.json")
    fragments_path = write_json_model(_SceneFragmentsModel(fragments=fragments), target_dir / "scene_fragments.json")
    allocation_path = write_json_model(allocation_report, target_dir / "resource_allocation_report.json")
    composed_path = write_json_model(composed_plan, target_dir / "composed_scenario_plan.json")

    if not fragments or not primitive_plan.supported:
        return SceneReuseGenerationResult(
            scenario_id=scenario_id,
            output_dir=str(target_dir),
            actor_role_plan_path=str(actor_role_path),
            interaction_graph_path=str(graph_path),
            skill_retrieval_report_path=str(skill_report_path),
            scene_fragments_path=str(fragments_path),
            resource_allocation_report_path=str(allocation_path),
            composed_scenario_plan_path=str(composed_path),
            unsupported_reason=primitive_plan.unsupported_reason or "No executable SceneFragment plan was produced.",
        )

    scenario_dir = target_dir / "scenario"
    if primitive_plan.scenario_type == "lane_change_overtake_risk":
        generation = execute_lane_change_overtake_fragment(scenario_id, scenario_dir, map_info, primitive_plan, dt=dt)
        timing_path = generation.interaction_timing_policy_path
    else:
        generation = compose_primitive_scenario(scenario_id, scenario_dir, map_info, retrieval_result, primitive_plan, dt=dt)
        timing_path = generation.interaction_timing_policy_path

    return SceneReuseGenerationResult(
        scenario_id=scenario_id,
        output_dir=str(target_dir),
        actor_role_plan_path=str(actor_role_path),
        interaction_graph_path=str(graph_path),
        skill_retrieval_report_path=str(skill_report_path),
        scene_fragments_path=str(fragments_path),
        resource_allocation_report_path=str(allocation_path),
        composed_scenario_plan_path=str(composed_path),
        primitive_composition_plan_path=generation.primitive_composition_plan_path,
        primitive_composer_report_path=generation.primitive_composer_report_path,
        primitive_style_report_path=generation.primitive_style_report_path,
        anchor_plan_path=generation.anchor_plan_path,
        frenet_path_path=generation.frenet_path_path,
        xy_path_path=generation.xy_path_path,
        timing_plan_path=timing_path,
        trajectory_path=generation.trajectory_path,
        validation_report_path=generation.validation_report_path,
        visualization_path=generation.visualization_path,
        temporal_visualization_path=generation.temporal_visualization_path,
        validation_passed=bool(generation.composer_report.get("validation_passed", False)),
        composer_report=generation.composer_report,
    )


class _SceneFragmentsModel(BaseModel):
    fragments: list
