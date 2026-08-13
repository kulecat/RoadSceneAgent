"""Direct experiment for metadata-only Skill rejection."""

from __future__ import annotations

import csv
from pathlib import Path

from pydantic import BaseModel, Field

from roadscene_agent.road_rag.schemas import MapInfo, RetrievalResult, RetrievalScore, RouteTemplate
from roadscene_agent.semantic_trajectory_generation.reuse.scene_fragment_composer import draft_scene_fragments
from roadscene_agent.semantic_trajectory_generation.reuse.schemas import (
    ActorRole,
    ActorRolePlan,
    InteractionEdge,
    InteractionGraph,
    InteractionNode,
    SkillMetadata,
)
from roadscene_agent.semantic_trajectory_generation.reuse.skill_retriever import retrieve_skills


class MetadataRejectionCaseResult(BaseModel):
    case_id: str
    declared_status: str
    expected_executable: bool
    selected_status: str | None = None
    retrieval_executable: bool
    listed_as_metadata_only: bool
    unsupported_edge: bool
    fragment_count: int
    decision_correct: bool


class MetadataRejectionReport(BaseModel):
    total_cases: int
    rejected_cases: int
    accepted_executable_cases: int
    correct_decisions: int
    decision_accuracy: float
    cases: list[MetadataRejectionCaseResult] = Field(default_factory=list)


def run_metadata_rejection_experiment() -> MetadataRejectionReport:
    retrieval = _probe_retrieval_result()
    role_plan = ActorRolePlan(
        scenario_id="metadata_rejection",
        vehicle_count=2,
        actors=[
            ActorRole(actor_id="ego", role="ego", semantic_role="reference_vehicle"),
            ActorRole(actor_id="npc_attack", role="risk_actor", semantic_role="risk_vehicle"),
        ],
        core_actor_ids=["ego", "npc_attack"],
    )
    specifications = [
        ("metadata_only_probe", "metadata_only", False),
        ("executable_probe", "executable", True),
    ]
    results: list[MetadataRejectionCaseResult] = []
    for case_id, status, expected_executable in specifications:
        interaction_type = f"{case_id}_interaction"
        graph = InteractionGraph(
            scenario_id=case_id,
            nodes=[
                InteractionNode(actor_id="ego", role="ego", semantic_role="reference_vehicle"),
                InteractionNode(actor_id="npc_attack", role="risk_actor", semantic_role="risk_vehicle"),
            ],
            edges=[
                InteractionEdge(
                    edge_id="edge_core_1",
                    actors=["ego", "npc_attack"],
                    interaction_type=interaction_type,
                    priority="dangerous",
                    target_ttc=1.2,
                    target_min_distance=1.0,
                )
            ],
        )
        skill = SkillMetadata(
            skill_name=case_id,
            skill_type="dangerous_interaction",
            actor_count=2,
            actor_roles=["ego", "risk_actor"],
            interaction_type=interaction_type,
            required_map_conditions={},
            required_primitives=["route_follow"],
            status=status,
        )
        skill_report = retrieve_skills(graph, retrieval.map_info, retrieval, registry=[skill])
        fragments = draft_scene_fragments(case_id, role_plan, graph, skill_report, retrieval)
        item = skill_report.items[0]
        listed_metadata = skill.skill_name in skill_report.metadata_only_skills
        unsupported = "edge_core_1" in skill_report.unsupported_edges
        decision_correct = bool(
            item.executable == expected_executable
            and bool(fragments) == expected_executable
            and (listed_metadata and unsupported if not expected_executable else not unsupported)
        )
        results.append(
            MetadataRejectionCaseResult(
                case_id=case_id,
                declared_status=status,
                expected_executable=expected_executable,
                selected_status=item.status,
                retrieval_executable=item.executable,
                listed_as_metadata_only=listed_metadata,
                unsupported_edge=unsupported,
                fragment_count=len(fragments),
                decision_correct=decision_correct,
            )
        )
    total = len(results)
    correct = sum(item.decision_correct for item in results)
    return MetadataRejectionReport(
        total_cases=total,
        rejected_cases=sum(not item.retrieval_executable for item in results),
        accepted_executable_cases=sum(item.retrieval_executable for item in results),
        correct_decisions=correct,
        decision_accuracy=round(correct / total, 6) if total else 0.0,
        cases=results,
    )


def write_metadata_rejection_outputs(output_dir: str | Path, report: MetadataRejectionReport) -> None:
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    (output / "metadata_rejection_report.json").write_text(report.model_dump_json(indent=2), encoding="utf-8")
    with (output / "metadata_rejection_matrix.csv").open("w", encoding="utf-8", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(
            [
                "case_id",
                "declared_status",
                "expected_executable",
                "selected_status",
                "retrieval_executable",
                "listed_as_metadata_only",
                "unsupported_edge",
                "fragment_count",
                "decision_correct",
            ]
        )
        for item in report.cases:
            writer.writerow(
                [
                    item.case_id,
                    item.declared_status,
                    item.expected_executable,
                    item.selected_status or "",
                    item.retrieval_executable,
                    item.listed_as_metadata_only,
                    item.unsupported_edge,
                    item.fragment_count,
                    item.decision_correct,
                ]
            )
    (output / "metadata_rejection_summary.md").write_text(_summary_markdown(report), encoding="utf-8")


def _probe_retrieval_result() -> RetrievalResult:
    route = RouteTemplate(name="route_straight_1", maneuver="straight", lane_sequence=["lane_1"])
    map_info = MapInfo(
        map_id="metadata_probe_map",
        road_type="multi_lane_straight",
        tags=["synthetic", "clean"],
        route_templates=[route],
    )
    return RetrievalResult(
        map_info=map_info,
        score=RetrievalScore(total=1.0, topology=1.0, tags=1.0, semantic=1.0, route_feasibility=1.0, map_quality=1.0),
        route_candidates=[route],
        conflict_points=[(10.0, 0.0)],
    )


def _summary_markdown(report: MetadataRejectionReport) -> str:
    lines = [
        "# Metadata-only Skill Rejection Experiment",
        "",
        f"- Correct decisions: {report.correct_decisions}/{report.total_cases}",
        f"- Metadata-only probes rejected: {report.rejected_cases}",
        f"- Executable probes accepted: {report.accepted_executable_cases}",
        "",
        "| Probe | Declared status | Retrieval executable | Fragments | Correct |",
        "| --- | --- | --- | ---: | --- |",
    ]
    for item in report.cases:
        lines.append(
            f"| {item.case_id} | {item.declared_status} | {item.retrieval_executable} | "
            f"{item.fragment_count} | {item.decision_correct} |"
        )
    lines.append("")
    return "\n".join(lines)
