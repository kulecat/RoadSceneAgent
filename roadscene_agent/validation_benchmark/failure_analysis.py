from __future__ import annotations

import csv
import json
import shutil
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field


EVIDENCE_CANDIDATES = {
    "pipeline_report.json": ("pipeline_report.json",),
    "map_retrieval_report.json": ("map_retrieval_report.json",),
    "detailed_scenario_description.json": ("detailed_scenario_description.json",),
    "map_aware_detailed_scenario_description.json": ("map_aware_detailed_scenario_description.json",),
    "actor_role_plan.json": ("actor_role_plan.json",),
    "interaction_graph.json": ("interaction_graph.json",),
    "scene_fragments.json": ("scene_fragments.json",),
    "resource_allocation_report.json": ("resource_allocation_report.json",),
    "trajectory.json": ("trajectory.json", "scenario/trajectory.json"),
    "validation_report.json": ("validation_report.json", "scenario/validation_report.json"),
    "visualization.png": ("visualization.png", "scenario/visualization.png"),
    "temporal_visualization.png": ("temporal_visualization.png", "scenario/temporal_visualization.png"),
}


class FailureCaseRecord(BaseModel):
    record_id: str
    source_report: str
    run_id: str
    case_id: str
    terrain: str = ""
    scenario_name: str = ""
    status: str
    failure_stage: str
    failure_category: str
    failure_reasons: list[str] = Field(default_factory=list)
    output_dir: str = ""
    original_request: str = ""
    evidence_files: dict[str, str] = Field(default_factory=dict)
    missing_evidence: list[str] = Field(default_factory=list)


class FailureAnalysisReport(BaseModel):
    source_reports: list[str]
    total_failures: int
    category_counts: dict[str, int] = Field(default_factory=dict)
    stage_counts: dict[str, int] = Field(default_factory=dict)
    failures: list[FailureCaseRecord] = Field(default_factory=list)


def collect_failure_analysis(report_paths: list[str | Path]) -> FailureAnalysisReport:
    failures: list[FailureCaseRecord] = []
    source_reports = [str(Path(path)) for path in report_paths]
    for report_path_like in report_paths:
        report_path = Path(report_path_like)
        payload = _read_json(report_path)
        run_id = str(payload.get("run_id", report_path.parent.name))
        for case in payload.get("cases", []):
            if not isinstance(case, dict) or bool(case.get("passed")):
                continue
            output_dir = Path(str(case.get("output_dir", "")))
            if not output_dir.is_absolute():
                output_dir = Path.cwd() / output_dir
            evidence, missing = _evidence_files(output_dir)
            status = str(case.get("status", "failed"))
            reasons = [str(reason) for reason in case.get("failure_reasons", [])]
            category = _categorize_failure(status, reasons)
            record_id = _record_id(report_path.parent.name, str(case.get("case_id", "case")))
            failures.append(
                FailureCaseRecord(
                    record_id=record_id,
                    source_report=str(report_path),
                    run_id=run_id,
                    case_id=str(case.get("case_id", "")),
                    terrain=str(case.get("terrain", "")),
                    scenario_name=str(case.get("scenario_name", "")),
                    status=status,
                    failure_stage=status,
                    failure_category=category,
                    failure_reasons=reasons,
                    output_dir=str(output_dir),
                    original_request=_original_request(output_dir),
                    evidence_files=evidence,
                    missing_evidence=missing,
                )
            )

    category_counts: dict[str, int] = {}
    stage_counts: dict[str, int] = {}
    for record in failures:
        category_counts[record.failure_category] = category_counts.get(record.failure_category, 0) + 1
        stage_counts[record.failure_stage] = stage_counts.get(record.failure_stage, 0) + 1

    return FailureAnalysisReport(
        source_reports=source_reports,
        total_failures=len(failures),
        category_counts=dict(sorted(category_counts.items())),
        stage_counts=dict(sorted(stage_counts.items())),
        failures=failures,
    )


def write_failure_analysis_outputs(output_dir: str | Path, report: FailureAnalysisReport) -> None:
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    (output / "failure_analysis_report.json").write_text(report.model_dump_json(indent=2), encoding="utf-8")
    _write_matrix(output / "failure_analysis_matrix.csv", report)
    (output / "failure_analysis_summary.md").write_text(_summary_markdown(report), encoding="utf-8")

    cases_dir = output / "cases"
    cases_dir.mkdir(exist_ok=True)
    for record in report.failures:
        target = cases_dir / record.record_id
        target.mkdir(parents=True, exist_ok=True)
        (target / "evidence_manifest.json").write_text(record.model_dump_json(indent=2), encoding="utf-8")
        evidence_dir = target / "evidence"
        evidence_dir.mkdir(exist_ok=True)
        for name, path_text in record.evidence_files.items():
            source = Path(path_text)
            if source.exists() and source.is_file():
                shutil.copy2(source, evidence_dir / name)


def _evidence_files(output_dir: Path) -> tuple[dict[str, str], list[str]]:
    found: dict[str, str] = {}
    missing: list[str] = []
    for label, candidates in EVIDENCE_CANDIDATES.items():
        matched = next((output_dir / candidate for candidate in candidates if (output_dir / candidate).exists()), None)
        if matched is None:
            missing.append(label)
        else:
            found[label] = str(matched)
    return found, missing


def _original_request(output_dir: Path) -> str:
    payload = _read_json(output_dir / "pipeline_report.json")
    request = payload.get("request")
    return str(request) if request is not None else ""


def _categorize_failure(status: str, reasons: list[str]) -> str:
    joined = " ".join([status, *reasons]).lower()
    if (
        "map constraint" in joined
        or "angle" in joined
        or "150/150/60" in joined
        or "selected road_type" in joined
        or "expected road_type" in joined
    ):
        return "map_constraint_error"
    if "map retrieval" in joined or "no map satisfies" in joined:
        return "map_retrieval_error"
    if "direction" in joined or "reverse" in joined:
        return "route_direction_error"
    if "background" in joined:
        return "background_interference"
    if "skill" in joined or "unsupported" in joined:
        return "skill_missing"
    if "timing" in joined or "ttc" in joined:
        return "timing_error"
    if "visual" in joined:
        return "visualization_error"
    if "validation" in joined or "collision" in joined:
        return "validation_error"
    if "llm" in joined or "parse" in joined or "semantic" in joined:
        return "semantic_parse_error"
    return "other_failure"


def _record_id(source_name: str, case_id: str) -> str:
    safe_source = "".join(char if char.isalnum() or char in "-_" else "_" for char in source_name)
    safe_case = "".join(char if char.isalnum() or char in "-_" else "_" for char in case_id)
    return f"{safe_source}__{safe_case}"


def _write_matrix(path: Path, report: FailureAnalysisReport) -> None:
    with path.open("w", encoding="utf-8", newline="") as csv_file:
        writer = csv.writer(csv_file)
        writer.writerow(
            [
                "record_id",
                "run_id",
                "case_id",
                "terrain",
                "scenario_name",
                "status",
                "failure_category",
                "failure_reasons",
                "original_request",
                "evidence_count",
                "missing_evidence",
                "output_dir",
                "source_report",
            ]
        )
        for record in report.failures:
            writer.writerow(
                [
                    record.record_id,
                    record.run_id,
                    record.case_id,
                    record.terrain,
                    record.scenario_name,
                    record.status,
                    record.failure_category,
                    " | ".join(record.failure_reasons),
                    record.original_request,
                    len(record.evidence_files),
                    ";".join(record.missing_evidence),
                    record.output_dir,
                    record.source_report,
                ]
            )


def _summary_markdown(report: FailureAnalysisReport) -> str:
    lines = [
        "# Failure Analysis Catalog",
        "",
        f"Total failures: {report.total_failures}",
        "",
        "## Category Counts",
        "",
        "| Category | Count |",
        "| --- | ---: |",
    ]
    for category, count in report.category_counts.items():
        lines.append(f"| {category} | {count} |")
    lines.extend(["", "## Failure Cases", "", "| Case | Category | Status | Reasons |", "| --- | --- | --- | --- |"])
    for record in report.failures:
        reasons = " | ".join(record.failure_reasons)
        lines.append(f"| `{record.record_id}` | {record.failure_category} | {record.status} | {reasons} |")
    lines.append("")
    return "\n".join(lines)


def _read_json(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {}
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return {}
    return payload if isinstance(payload, dict) else {}
