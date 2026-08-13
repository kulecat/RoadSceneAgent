"""Controlled no-map retrieval to synthetic map generation experiment."""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any, Callable

from pydantic import BaseModel, Field

from roadscene_agent.pipeline.orchestrator import run_llm_pipeline
from roadscene_agent.pipeline.report import PipelineResult


PipelineRunner = Callable[..., PipelineResult]


class MapGenerationProbe(BaseModel):
    case_id: str
    request: str
    expected_road_type: str
    map_constraints: dict[str, Any] = Field(default_factory=dict)


class MapGenerationCaseResult(BaseModel):
    case_id: str
    expected_road_type: str
    initial_map_count: int
    final_map_count: int
    generation_triggered: bool
    generation_succeeded: bool
    re_retrieval_succeeded: bool
    selected_road_type: str | None = None
    selected_map_id: str | None = None
    pipeline_status: str
    passed: bool
    output_dir: str
    errors: list[str] = Field(default_factory=list)


class MapGenerationExperimentReport(BaseModel):
    total_cases: int
    triggered_cases: int
    successful_generation_cases: int
    successful_retrieval_cases: int
    successful_fallback_cases: int
    trigger_rate: float
    generation_success_rate: float
    fallback_success_rate: float
    cases: list[MapGenerationCaseResult] = Field(default_factory=list)


def run_map_generation_fallback_experiment(
    output_dir: str | Path,
    probes: list[MapGenerationProbe],
    pipeline_runner: PipelineRunner = run_llm_pipeline,
) -> MapGenerationExperimentReport:
    """Run each probe against an isolated empty map root."""

    root = Path(output_dir)
    root.mkdir(parents=True, exist_ok=True)
    case_results: list[MapGenerationCaseResult] = []

    for probe in probes:
        case_root = root / "cases" / probe.case_id
        maps_root = case_root / "isolated_maps"
        pipeline_root = case_root / "pipeline"
        maps_root.mkdir(parents=True, exist_ok=True)
        pipeline_root.mkdir(parents=True, exist_ok=True)
        initial_count = _map_info_count(maps_root)
        try:
            result = pipeline_runner(
                request=probe.request,
                output_root=pipeline_root,
                scenario_id=probe.case_id,
                maps_root=maps_root,
                top_k=3,
                use_llm=False,
                use_langchain=False,
                generate_missing_maps=True,
                map_constraints_override=probe.map_constraints,
            )
            final_count = _map_info_count(maps_root)
            selected_road_type = _string_or_none(result.selected_map.get("road_type"))
            selected_map_id = _string_or_none(result.selected_map.get("map_id"))
            retrieval_results = result.retrieval.get("results", []) if isinstance(result.retrieval, dict) else []
            triggered = initial_count == 0 and final_count > initial_count
            generated = final_count > initial_count
            re_retrieved = bool(retrieval_results) and selected_map_id is not None
            passed = bool(
                triggered
                and generated
                and re_retrieved
                and selected_road_type == probe.expected_road_type
                and result.status == "ok"
            )
            case_results.append(
                MapGenerationCaseResult(
                    case_id=probe.case_id,
                    expected_road_type=probe.expected_road_type,
                    initial_map_count=initial_count,
                    final_map_count=final_count,
                    generation_triggered=triggered,
                    generation_succeeded=generated,
                    re_retrieval_succeeded=re_retrieved,
                    selected_road_type=selected_road_type,
                    selected_map_id=selected_map_id,
                    pipeline_status=result.status,
                    passed=passed,
                    output_dir=result.output_dir,
                    errors=list(result.errors),
                )
            )
        except Exception as exc:  # noqa: BLE001 - experiment records failure and continues.
            case_results.append(
                MapGenerationCaseResult(
                    case_id=probe.case_id,
                    expected_road_type=probe.expected_road_type,
                    initial_map_count=initial_count,
                    final_map_count=_map_info_count(maps_root),
                    generation_triggered=False,
                    generation_succeeded=False,
                    re_retrieval_succeeded=False,
                    pipeline_status="exception",
                    passed=False,
                    output_dir=str(pipeline_root / probe.case_id),
                    errors=[str(exc)],
                )
            )

    total = len(case_results)
    triggered = sum(item.generation_triggered for item in case_results)
    generated = sum(item.generation_succeeded for item in case_results)
    re_retrieved = sum(item.re_retrieval_succeeded for item in case_results)
    successful = sum(item.passed for item in case_results)
    return MapGenerationExperimentReport(
        total_cases=total,
        triggered_cases=triggered,
        successful_generation_cases=generated,
        successful_retrieval_cases=re_retrieved,
        successful_fallback_cases=successful,
        trigger_rate=_rate(triggered, total),
        generation_success_rate=_rate(generated, triggered),
        fallback_success_rate=_rate(successful, total),
        cases=case_results,
    )


def write_map_generation_experiment_outputs(
    output_dir: str | Path,
    report: MapGenerationExperimentReport,
) -> None:
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    (output / "map_generation_report.json").write_text(report.model_dump_json(indent=2), encoding="utf-8")
    with (output / "map_generation_matrix.csv").open("w", encoding="utf-8", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(
            [
                "case_id",
                "expected_road_type",
                "selected_road_type",
                "initial_map_count",
                "final_map_count",
                "generation_triggered",
                "generation_succeeded",
                "re_retrieval_succeeded",
                "pipeline_status",
                "passed",
                "errors",
            ]
        )
        for item in report.cases:
            writer.writerow(
                [
                    item.case_id,
                    item.expected_road_type,
                    item.selected_road_type or "",
                    item.initial_map_count,
                    item.final_map_count,
                    item.generation_triggered,
                    item.generation_succeeded,
                    item.re_retrieval_succeeded,
                    item.pipeline_status,
                    item.passed,
                    " | ".join(item.errors),
                ]
            )
    (output / "map_generation_summary.md").write_text(_summary_markdown(report), encoding="utf-8")


def _map_info_count(root: Path) -> int:
    return sum(1 for path in root.rglob("map_info.json") if path.is_file())


def _string_or_none(value: Any) -> str | None:
    return str(value) if value not in (None, "") else None


def _rate(numerator: int, denominator: int) -> float:
    return round(numerator / denominator, 6) if denominator else 0.0


def _summary_markdown(report: MapGenerationExperimentReport) -> str:
    lines = [
        "# Controlled Map Generation Fallback Experiment",
        "",
        f"- Triggered: {report.triggered_cases}/{report.total_cases}",
        f"- Generated successfully: {report.successful_generation_cases}/{report.triggered_cases}",
        f"- Re-retrieved successfully: {report.successful_retrieval_cases}/{report.total_cases}",
        f"- End-to-end fallback passed: {report.successful_fallback_cases}/{report.total_cases}",
        "",
        "| Case | Expected map | Selected map | Empty before | Generated | Re-retrieved | Passed |",
        "| --- | --- | --- | --- | --- | --- | --- |",
    ]
    for item in report.cases:
        lines.append(
            f"| {item.case_id} | {item.expected_road_type} | {item.selected_road_type or '-'} | "
            f"{item.initial_map_count == 0} | {item.generation_succeeded} | "
            f"{item.re_retrieval_succeeded} | {item.passed} |"
        )
    lines.append("")
    return "\n".join(lines)
