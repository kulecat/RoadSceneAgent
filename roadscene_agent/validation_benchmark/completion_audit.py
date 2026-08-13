"""Audit experiment completion against the claims in deep-research-report.md."""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, Field


CompletionStatus = Literal["complete", "partial", "missing"]
EvidenceStrength = Literal["direct", "indirect", "none"]


class ExperimentRequirement(BaseModel):
    requirement_id: str
    rq: str
    title: str
    claim: str
    status: CompletionStatus
    evidence_strength: EvidenceStrength
    evidence_paths: list[str] = Field(default_factory=list)
    observed_summary: str
    next_action: str = ""


class ExperimentCompletionReport(BaseModel):
    source_roots: dict[str, str] = Field(default_factory=dict)
    requirements: list[ExperimentRequirement]
    complete_count: int
    partial_count: int
    missing_count: int
    completion_rate: float
    overall_status: Literal["complete", "incomplete"]


def audit_experiment_completion(
    benchmark_root: str | Path,
    ablation_root: str | Path | None = None,
    module_contribution_root: str | Path | None = None,
    module_sensitivity_root: str | Path | None = None,
    visual_audit_root: str | Path | None = None,
    failure_analysis_root: str | Path | None = None,
    figure_catalog_root: str | Path | None = None,
    paper_charts_root: str | Path | None = None,
    semantic_accuracy_root: str | Path | None = None,
    map_generation_root: str | Path | None = None,
    metadata_rejection_root: str | Path | None = None,
    primitive_coverage_root: str | Path | None = None,
    timing_analysis_root: str | Path | None = None,
    background_scaling_root: str | Path | None = None,
    human_visual_audit_root: str | Path | None = None,
    strict_module_ablation_root: str | Path | None = None,
    baseline_comparison_root: str | Path | None = None,
    live_llm_root: str | Path | None = None,
) -> ExperimentCompletionReport:
    """Evaluate authoritative evidence without promoting indirect evidence to completion."""

    benchmark = Path(benchmark_root)
    roots = {
        "benchmark": benchmark,
        "ablation": _optional_path(ablation_root),
        "module_contribution": _optional_path(module_contribution_root),
        "module_sensitivity": _optional_path(module_sensitivity_root),
        "visual_audit": _optional_path(visual_audit_root),
        "failure_analysis": _optional_path(failure_analysis_root),
        "figure_catalog": _optional_path(figure_catalog_root),
        "paper_charts": _optional_path(paper_charts_root),
        "semantic_accuracy": _optional_path(semantic_accuracy_root),
        "map_generation": _optional_path(map_generation_root),
        "metadata_rejection": _optional_path(metadata_rejection_root),
        "primitive_coverage": _optional_path(primitive_coverage_root),
        "timing_analysis": _optional_path(timing_analysis_root),
        "background_scaling": _optional_path(background_scaling_root),
        "human_visual_audit": _optional_path(human_visual_audit_root),
        "strict_module_ablation": _optional_path(strict_module_ablation_root),
        "baseline_comparison": _optional_path(baseline_comparison_root),
        "live_llm": _optional_path(live_llm_root),
    }
    benchmark_report_path = benchmark / "benchmark_report.json"
    benchmark_report = _read_json(benchmark_report_path)
    full_matrix_ok = _full_matrix_passes(benchmark_report)

    requirements = [
        _requirement(
            "benchmark.full_matrix",
            "Benchmark",
            "Full terrain and scenario matrix",
            "The deterministic full benchmark covers at least 9 terrains and 29 scenarios with every case passing.",
            "complete" if full_matrix_ok else "missing",
            "direct" if full_matrix_ok else "none",
            [benchmark_report_path] if benchmark_report_path.exists() else [],
            _full_matrix_summary(benchmark_report),
            "Run or repair the 29-case deterministic full benchmark." if not full_matrix_ok else "",
        ),
        _rq_group_requirement(
            benchmark,
            "RQ1_semantic",
            "rq1.structured_semantic_pipeline",
            "RQ1",
            "Structured semantic pipeline success",
            "All benchmark prompts produce the required structured semantic artifacts.",
        ),
        _external_report_requirement(
            roots["semantic_accuracy"],
            "semantic_accuracy_report.json",
            "rq1.human_labeled_field_accuracy",
            "RQ1",
            "Human-labeled field accuracy",
            "Road type, lane count, angles, actors, roles, and interaction edges are scored against human labels.",
            minimum_key="labeled_cases",
            minimum_value=1,
            missing_action="Create a human-labeled prompt set and compute per-field precision/recall or accuracy.",
        ),
        _rq_group_requirement(
            benchmark,
            "RQ2_map",
            "rq2.map_constraint_coverage",
            "RQ2",
            "Map retrieval and hard-constraint coverage",
            "All required terrains satisfy road type and explicit geometry constraints.",
        ),
        _external_report_requirement(
            roots["map_generation"],
            "map_generation_report.json",
            "rq2.retrieval_to_generation_fallback",
            "RQ2",
            "Controlled retrieval-to-generation fallback",
            "Cases with no matching stored map trigger generation, re-indexing, and successful re-retrieval.",
            minimum_key="successful_fallback_cases",
            minimum_value=1,
            fallback_status="partial" if _rq_group_passes(benchmark, "RQ2_map") else "missing",
            fallback_summary="The end-to-end map benchmark passes, but a controlled no-match-to-generation experiment is not archived.",
            missing_action="Force no-match map queries and record trigger rate, generation success, and re-retrieval success.",
        ),
        _map_ablation_requirement(roots["ablation"]),
        _module_evidence_requirement(benchmark, roots["module_contribution"]),
        _external_report_requirement(
            roots["metadata_rejection"],
            "metadata_rejection_report.json",
            "rq3.metadata_only_rejection",
            "RQ3",
            "Metadata-only Skill rejection",
            "Metadata-only skills are rejected in executable runs and never produce synthetic success artifacts.",
            minimum_key="rejected_cases",
            minimum_value=1,
            fallback_status="partial" if _rq_group_passes(benchmark, "RQ3_interaction") else "missing",
            fallback_summary="Schema and registry guards exist, but no dedicated experiment report measures metadata-only rejection rate.",
            missing_action="Run executable and metadata-only Skill probes and archive rejection outcomes.",
        ),
        _rq_group_requirement(
            benchmark,
            "RQ4_trajectory",
            "rq4.trajectory_legality",
            "RQ4",
            "Trajectory legality across the full matrix",
            "Generated trajectories pass geometry, directionality, continuity, and validation checks.",
        ),
        _primitive_coverage_requirement(
            roots["primitive_coverage"],
            fallback=bool(_rq_group_passes(benchmark, "RQ4_trajectory")),
        ),
        _rq_group_requirement(
            benchmark,
            "RQ5_risk",
            "rq5.core_risk_validity",
            "RQ5",
            "Core risk validity",
            "Risk outcomes and collision expectations pass for the full scenario matrix.",
        ),
        _timing_semantics_requirement(
            roots["timing_analysis"],
            fallback=bool(_rq_group_passes(benchmark, "RQ5_risk")),
        ),
        _rq_group_requirement(
            benchmark,
            "RQ6_background",
            "rq6.background_safety_and_diversity",
            "RQ6",
            "Background safety and diversity",
            "Full benchmark background traffic satisfies diversity, resource, and safety checks.",
        ),
        _external_report_requirement(
            roots["background_scaling"],
            "background_scaling_report.json",
            "rq6.controlled_density_scaling",
            "RQ6",
            "Controlled 0/2/4/6 background-vehicle scaling",
            "The same core interaction is evaluated under four controlled background densities.",
            minimum_key="density_levels",
            minimum_value=4,
            missing_action="Generate matched 0, 2, 4, and 6 background-vehicle variants and compare risk preservation.",
        ),
        _visual_integrity_requirement(roots["visual_audit"]),
        _human_visual_requirement(roots["human_visual_audit"]),
        _strict_module_ablation_requirement(roots["strict_module_ablation"], roots["module_sensitivity"]),
        _external_report_requirement(
            roots["baseline_comparison"],
            "baseline_comparison_report.json",
            "baseline.b0_to_b4",
            "Ablation",
            "B0-B4 baseline comparison",
            "Random-map, direct-LLM, scenario-specific Skill, no-timing, and no-resource baselines are rerun and compared.",
            minimum_key="baseline_count",
            minimum_value=5,
            missing_action="Implement and rerun B0-B4 under the same case matrix and validation metrics.",
        ),
        _live_llm_requirement(roots["live_llm"]),
        _failure_analysis_requirement(roots["failure_analysis"]),
        _paper_artifact_requirement(roots["figure_catalog"], roots["paper_charts"]),
    ]

    complete_count = sum(item.status == "complete" for item in requirements)
    partial_count = sum(item.status == "partial" for item in requirements)
    missing_count = sum(item.status == "missing" for item in requirements)
    return ExperimentCompletionReport(
        source_roots={name: str(path) for name, path in roots.items() if path is not None}
        | {"benchmark": str(benchmark)},
        requirements=requirements,
        complete_count=complete_count,
        partial_count=partial_count,
        missing_count=missing_count,
        completion_rate=round(complete_count / len(requirements), 6) if requirements else 0.0,
        overall_status="complete" if complete_count == len(requirements) else "incomplete",
    )


def write_experiment_completion_outputs(output_dir: str | Path, report: ExperimentCompletionReport) -> None:
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    (output / "experiment_completion_report.json").write_text(
        report.model_dump_json(indent=2), encoding="utf-8"
    )
    with (output / "experiment_completion_matrix.csv").open("w", encoding="utf-8", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(
            [
                "requirement_id",
                "rq",
                "title",
                "status",
                "evidence_strength",
                "observed_summary",
                "evidence_paths",
                "next_action",
            ]
        )
        for item in report.requirements:
            writer.writerow(
                [
                    item.requirement_id,
                    item.rq,
                    item.title,
                    item.status,
                    item.evidence_strength,
                    item.observed_summary,
                    ";".join(item.evidence_paths),
                    item.next_action,
                ]
            )
    (output / "experiment_completion_summary.md").write_text(
        _completion_summary_markdown(report), encoding="utf-8"
    )


def _requirement(
    requirement_id: str,
    rq: str,
    title: str,
    claim: str,
    status: CompletionStatus,
    evidence_strength: EvidenceStrength,
    evidence_paths: list[Path],
    observed_summary: str,
    next_action: str = "",
) -> ExperimentRequirement:
    return ExperimentRequirement(
        requirement_id=requirement_id,
        rq=rq,
        title=title,
        claim=claim,
        status=status,
        evidence_strength=evidence_strength,
        evidence_paths=[str(path) for path in evidence_paths],
        observed_summary=observed_summary,
        next_action=next_action,
    )


def _rq_group_requirement(
    benchmark: Path,
    group: str,
    requirement_id: str,
    rq: str,
    title: str,
    claim: str,
) -> ExperimentRequirement:
    path = benchmark / "experiments" / group / "metrics.json"
    payload = _read_json(path)
    passed = _rq_payload_passes(payload)
    summary = (
        f"{payload.get('passed_cases', 0)}/{payload.get('total_cases', 0)} cases passed."
        if payload
        else "No RQ metrics report was found."
    )
    return _requirement(
        requirement_id,
        rq,
        title,
        claim,
        "complete" if passed else "missing",
        "direct" if passed else "none",
        [path] if path.exists() else [],
        summary,
        f"Run and pass the {group} experiment group." if not passed else "",
    )


def _external_report_requirement(
    root: Path | None,
    file_name: str,
    requirement_id: str,
    rq: str,
    title: str,
    claim: str,
    minimum_key: str,
    minimum_value: int,
    missing_action: str,
    fallback_status: CompletionStatus = "missing",
    fallback_summary: str = "No dedicated experiment report was found.",
) -> ExperimentRequirement:
    path = root / file_name if root is not None else None
    payload = _read_json(path) if path is not None else {}
    value = payload.get(minimum_key, 0)
    if _count_value(value) >= minimum_value:
        return _requirement(
            requirement_id,
            rq,
            title,
            claim,
            "complete",
            "direct",
            [path] if path is not None else [],
            f"Dedicated report records {minimum_key}={value}.",
        )
    strength: EvidenceStrength = "indirect" if fallback_status == "partial" else "none"
    return _requirement(
        requirement_id,
        rq,
        title,
        claim,
        fallback_status,
        strength,
        [path] if path is not None and path.exists() else [],
        fallback_summary,
        missing_action,
    )


def _primitive_coverage_requirement(root: Path | None, fallback: bool) -> ExperimentRequirement:
    path = root / "primitive_coverage_report.json" if root is not None else None
    payload = _read_json(path) if path is not None else {}
    covered = _count_value(payload.get("covered_primitives", []))
    executed = _count_value(payload.get("execution_confirmed_primitives", []))
    declared_only = _count_value(payload.get("declared_only_primitives", []))
    complete = executed >= 13 and declared_only == 0
    partial = covered >= 13 or fallback
    return _requirement(
        "rq4.primitive_level_coverage",
        "RQ4",
        "Primitive-level legality coverage",
        "Every named primitive has direct execution, legality, and smoothness measurements on representative maps.",
        "complete" if complete else ("partial" if partial else "missing"),
        "direct" if path is not None and path.exists() else ("indirect" if fallback else "none"),
        [path] if path is not None and path.exists() else [],
        f"Covered={covered}, execution-confirmed={executed}, declared-only={declared_only}.",
        "Execute every declared primitive in a passing benchmark case and remove declared-only coverage."
        if not complete
        else "",
    )


def _timing_semantics_requirement(root: Path | None, fallback: bool) -> ExperimentRequirement:
    path = root / "timing_semantics_report.json" if root is not None else None
    payload = _read_json(path) if path is not None else {}
    analyzed = int(payload.get("analyzed_cases", 0) or 0)
    order_accuracy = float(payload.get("arrival_order_accuracy", 0.0) or 0.0)
    phase_accuracy = float(payload.get("risk_phase_accuracy", 0.0) or 0.0)
    joint_rate = float(payload.get("overall_pass_rate", 0.0) or 0.0)
    complete = analyzed > 0 and order_accuracy == 1.0 and phase_accuracy == 1.0 and joint_rate == 1.0
    partial = analyzed > 0 or fallback
    return _requirement(
        "rq5.arrival_order_and_phase_accuracy",
        "RQ5",
        "Arrival-order and risk-phase accuracy",
        "Arrival order, target timing window, and semantic risk phase are explicitly measured and all pass.",
        "complete" if complete else ("partial" if partial else "missing"),
        "direct" if path is not None and path.exists() else ("indirect" if fallback else "none"),
        [path] if path is not None and path.exists() else [],
        f"Analyzed={analyzed}, order={order_accuracy:.2%}, phase={phase_accuracy:.2%}, joint={joint_rate:.2%}.",
        "Repair timing calibration or phase execution until every analyzed core interaction passes."
        if not complete
        else "",
    )


def _map_ablation_requirement(root: Path | None) -> ExperimentRequirement:
    path = root / "ablation_report.json" if root is not None else None
    payload = _read_json(path) if path is not None else {}
    variants = payload.get("variants", [])
    names = {item.get("name") for item in variants if isinstance(item, dict)}
    passed = "ours_full" in names and any(str(name).startswith("without_map") for name in names)
    return _requirement(
        "ablation.map_constraints",
        "RQ2",
        "Map-constraint disable-run ablation",
        "Disabling explicit map constraints lowers benchmark performance under the same matrix.",
        "complete" if passed else "missing",
        "direct" if passed else "none",
        [path] if path is not None and path.exists() else [],
        f"Found variants: {', '.join(sorted(str(name) for name in names if name))}." if names else "No map ablation report found.",
        "Run a full baseline and a map-constraint-disabled variant." if not passed else "",
    )


def _module_evidence_requirement(benchmark: Path, root: Path | None) -> ExperimentRequirement:
    path = root / "module_contribution_report.json" if root is not None else None
    payload = _read_json(path) if path is not None else {}
    modules = payload.get("modules", [])
    complete = bool(modules) and all(float(item.get("evidence_rate", 0.0)) == 1.0 for item in modules if isinstance(item, dict))
    fallback = _rq_group_passes(benchmark, "RQ3_interaction")
    status: CompletionStatus = "complete" if complete else ("partial" if fallback else "missing")
    return _requirement(
        "rq3.interaction_graph_scene_fragments",
        "RQ3",
        "InteractionGraph and SceneFragment decomposition",
        "Every case exposes auditable interaction edges, fragments, and resource assignments.",
        status,
        "direct" if complete else ("indirect" if fallback else "none"),
        [path] if path is not None and path.exists() else [],
        f"Direct module evidence is complete for {len(modules)} modules." if complete else "Only aggregate RQ3 success is available.",
        "Generate a module contribution audit over all full-run cases." if not complete else "",
    )


def _visual_integrity_requirement(root: Path | None) -> ExperimentRequirement:
    path = root / "visual_audit_report.json" if root is not None else None
    payload = _read_json(path) if path is not None else {}
    total = int(payload.get("total_png", 0) or 0)
    valid = int(payload.get("valid_png", 0) or 0)
    nonblank = int(payload.get("nonblank_png", 0) or 0)
    complete = total > 0 and valid == total and nonblank == total
    return _requirement(
        "rq7.png_integrity",
        "RQ7",
        "PNG integrity and nonblank rendering",
        "All archived visualizations are readable, nonblank images with valid dimensions.",
        "complete" if complete else "missing",
        "direct" if complete else "none",
        [path] if path is not None and path.exists() else [],
        f"Valid PNG: {valid}/{total}; nonblank PNG: {nonblank}/{total}.",
        "Run the automated visualization integrity audit." if not complete else "",
    )


def _human_visual_requirement(root: Path | None) -> ExperimentRequirement:
    path = root / "human_visual_audit_report.json" if root is not None else None
    payload = _read_json(path) if path is not None else {}
    rated = int(payload.get("rated_images", 0) or 0)
    confirmed = payload.get("author_confirmed") is True
    pass_rate = float(payload.get("pass_rate", 0.0) or 0.0)
    complete = confirmed and rated >= 18 and pass_rate >= 0.8
    partial = rated > 0
    return _requirement(
        "rq7.human_readability_audit",
        "RQ7",
        "Human visual readability audit",
        "Direction arrows, road boundaries, labels, temporal markers, and risk annotations receive author-confirmed ratings.",
        "complete" if complete else ("partial" if partial else "missing"),
        "direct" if path is not None and path.exists() else "none",
        [path] if path is not None and path.exists() else [],
        f"Rated={rated}, author_confirmed={confirmed}, pass_rate={pass_rate:.2%}.",
        "Have the author review at least trajectory and temporal views for all nine terrains and set author_confirmed=true."
        if not complete
        else "",
    )


def _strict_module_ablation_requirement(strict_root: Path | None, sensitivity_root: Path | None) -> ExperimentRequirement:
    strict_path = strict_root / "strict_module_ablation_report.json" if strict_root is not None else None
    strict = _read_json(strict_path) if strict_path is not None else {}
    if _count_value(strict.get("rerun_variants", 0)) >= 4:
        return _requirement(
            "ablation.strict_module_disable_runs",
            "Ablation",
            "Strict module disable-run ablation",
            "InteractionGraph, SceneFragment, ResourceAllocator, Timing, and Refinement are disabled and rerun.",
            "complete",
            "direct",
            [strict_path] if strict_path is not None else [],
            f"Strict rerun variants: {strict.get('rerun_variants')}.",
        )
    sensitivity_path = sensitivity_root / "module_sensitivity_report.json" if sensitivity_root is not None else None
    sensitivity = _read_json(sensitivity_path) if sensitivity_path is not None else {}
    if sensitivity.get("variants"):
        return _requirement(
            "ablation.strict_module_disable_runs",
            "Ablation",
            "Strict module disable-run ablation",
            "InteractionGraph, SceneFragment, ResourceAllocator, Timing, and Refinement are disabled and rerun.",
            "partial",
            "indirect",
            [sensitivity_path] if sensitivity_path is not None else [],
            "An artifact-gate sensitivity audit exists, but modules were not disabled and rerun.",
            "Add pipeline ablation switches and rerun the same cases for each disabled module.",
        )
    return _requirement(
        "ablation.strict_module_disable_runs",
        "Ablation",
        "Strict module disable-run ablation",
        "InteractionGraph, SceneFragment, ResourceAllocator, Timing, and Refinement are disabled and rerun.",
        "missing",
        "none",
        [],
        "No strict rerun or sensitivity evidence was found.",
        "Add pipeline ablation switches and rerun the same cases for each disabled module.",
    )


def _live_llm_requirement(root: Path | None) -> ExperimentRequirement:
    if root is None:
        return _requirement(
            "robustness.live_llm_repeats",
            "Robustness",
            "Repeated live-LLM robustness",
            "Live LLM prompts are repeated with success rate, latency, and failure categories.",
            "missing",
            "none",
            [],
            "No live-LLM experiment archive supplied.",
            "Run repeated live-LLM trials with fixed prompts and archive aggregate statistics.",
        )
    stats_path = root / "live_llm_statistics.json"
    notes_path = root / "experiment_notes.md"
    stats = _read_json(stats_path)
    if int(stats.get("total_trials", 0) or 0) >= 20:
        return _requirement(
            "robustness.live_llm_repeats",
            "Robustness",
            "Repeated live-LLM robustness",
            "Live LLM prompts are repeated with success rate, latency, and failure categories.",
            "complete",
            "direct",
            [stats_path],
            f"Archived live trials: {stats.get('total_trials')}.",
        )
    return _requirement(
        "robustness.live_llm_repeats",
        "Robustness",
        "Repeated live-LLM robustness",
        "Live LLM prompts are repeated with success rate, latency, and failure categories.",
        "partial" if notes_path.exists() else "missing",
        "indirect" if notes_path.exists() else "none",
        [notes_path] if notes_path.exists() else [],
        "Live smoke observations exist, but no balanced repeated-trial statistics are archived.",
        "Repeat each live prompt multiple times and report success, fallback, latency, and variance.",
    )


def _failure_analysis_requirement(root: Path | None) -> ExperimentRequirement:
    path = root / "failure_analysis_report.json" if root is not None else None
    payload = _read_json(path) if path is not None else {}
    total = int(payload.get("total_failures", 0) or 0)
    complete = total > 0
    return _requirement(
        "analysis.failure_catalog",
        "Analysis",
        "Failure-case catalog",
        "Historical failures are categorized and linked to reproducible evidence.",
        "complete" if complete else "missing",
        "direct" if complete else "none",
        [path] if path is not None and path.exists() else [],
        f"Archived failure samples: {total}." if complete else "No failure catalog found.",
        "Collect failed runs with evidence manifests and root-cause categories." if not complete else "",
    )


def _paper_artifact_requirement(catalog_root: Path | None, charts_root: Path | None) -> ExperimentRequirement:
    catalog_path = catalog_root / "figure_catalog_report.json" if catalog_root is not None else None
    charts_path = charts_root / "paper_charts_report.json" if charts_root is not None else None
    catalog = _read_json(catalog_path) if catalog_path is not None else {}
    charts = _read_json(charts_path) if charts_path is not None else {}
    complete = int(catalog.get("total_selected", 0) or 0) > 0 and int(charts.get("total_charts", 0) or 0) >= 4
    paths = [path for path in (catalog_path, charts_path) if path is not None and path.exists()]
    return _requirement(
        "paper.figures_and_tables",
        "Paper",
        "Paper-facing figures and charts",
        "Representative figures and aggregate charts are archived with source data.",
        "complete" if complete else "missing",
        "direct" if complete else "none",
        paths,
        f"Selected figures: {catalog.get('total_selected', 0)}; charts: {charts.get('total_charts', 0)}.",
        "Build the figure catalog and paper chart package." if not complete else "",
    )


def _full_matrix_passes(report: dict[str, Any]) -> bool:
    terrains = report.get("terrain_board", {})
    scenarios = report.get("scenario_board", {})
    total = int(report.get("total_cases", 0) or 0)
    passed = int(report.get("passed_cases", 0) or 0)
    return (
        total >= 29
        and passed == total
        and isinstance(terrains, dict)
        and len(terrains) >= 9
        and all(value == "PASS" for value in terrains.values())
        and isinstance(scenarios, dict)
        and len(scenarios) >= 29
        and all(value == "PASS" for value in scenarios.values())
    )


def _full_matrix_summary(report: dict[str, Any]) -> str:
    return (
        f"Cases: {report.get('passed_cases', 0)}/{report.get('total_cases', 0)}; "
        f"terrains: {len(report.get('terrain_board', {}))}; scenarios: {len(report.get('scenario_board', {}))}."
    )


def _rq_group_passes(benchmark: Path, group: str) -> bool:
    return _rq_payload_passes(_read_json(benchmark / "experiments" / group / "metrics.json"))


def _rq_payload_passes(payload: dict[str, Any]) -> bool:
    total = int(payload.get("total_cases", 0) or 0)
    return total > 0 and int(payload.get("passed_cases", 0) or 0) == total


def _count_value(value: Any) -> int:
    if isinstance(value, (list, tuple, set, dict)):
        return len(value)
    try:
        return int(value)
    except (TypeError, ValueError):
        return 0


def _optional_path(value: str | Path | None) -> Path | None:
    return Path(value) if value is not None else None


def _read_json(path: Path | None) -> dict[str, Any]:
    if path is None or not path.exists():
        return {}
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError):
        return {}
    return payload if isinstance(payload, dict) else {}


def _completion_summary_markdown(report: ExperimentCompletionReport) -> str:
    lines = [
        "# Experiment Completion Audit",
        "",
        f"Overall status: **{report.overall_status}**",
        f"Complete: {report.complete_count}",
        f"Partial: {report.partial_count}",
        f"Missing: {report.missing_count}",
        f"Strict completion rate: {report.completion_rate:.2%}",
        "",
        "A requirement is complete only when direct experiment evidence exists. "
        "Aggregate pipeline success, post-hoc artifact gates, and file-integrity checks are not promoted "
        "to stronger claims than they directly support.",
        "",
        "| RQ | Requirement | Status | Strength | Evidence summary |",
        "| --- | --- | --- | --- | --- |",
    ]
    for item in report.requirements:
        lines.append(
            f"| {item.rq} | {item.title} | {item.status} | {item.evidence_strength} | {item.observed_summary} |"
        )
    unresolved = [item for item in report.requirements if item.status != "complete"]
    lines.extend(["", "## Next Experiments", ""])
    for index, item in enumerate(unresolved, start=1):
        lines.append(f"{index}. **{item.title}**: {item.next_action}")
    lines.append("")
    return "\n".join(lines)
