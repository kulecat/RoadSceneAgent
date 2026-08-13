"""Controlled background-density experiment for core-risk preservation."""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any, Callable

from pydantic import BaseModel, Field

from roadscene_agent.pipeline.orchestrator import run_llm_pipeline
from roadscene_agent.pipeline.report import PipelineResult


PipelineRunner = Callable[..., PipelineResult]


class BackgroundDensityProbe(BaseModel):
    background_count: int
    request: str


class BackgroundScalingCaseResult(BaseModel):
    requested_background_count: int
    actual_background_count: int
    map_id: str | None = None
    selected_road_type: str | None = None
    pipeline_status: str
    validation_passed: bool
    resource_allocation_passed: bool
    resource_conflict_count: int
    risk_passed: bool
    core_risk_preserved: bool
    min_distance: float | None = None
    actual_min_ttc: float | None = None
    collision: bool | None = None
    collision_expected: bool | None = None
    passed: bool
    output_dir: str
    errors: list[str] = Field(default_factory=list)


class BackgroundScalingReport(BaseModel):
    density_levels: list[int]
    expected_road_type: str
    total_cases: int
    passed_cases: int
    core_risk_preserved_cases: int
    same_map_all_cases: bool
    background_count_match_rate: float
    core_risk_preservation_rate: float
    resource_conflict_rate: float
    max_min_distance_delta_from_baseline: float | None = None
    cases: list[BackgroundScalingCaseResult] = Field(default_factory=list)


def run_background_scaling_experiment(
    output_dir: str | Path,
    probes: list[BackgroundDensityProbe],
    expected_road_type: str,
    pipeline_runner: PipelineRunner = run_llm_pipeline,
    maps_root: str | Path = "data/generated_maps",
    map_constraints_override: dict[str, Any] | None = None,
) -> BackgroundScalingReport:
    root = Path(output_dir)
    root.mkdir(parents=True, exist_ok=True)
    results: list[BackgroundScalingCaseResult] = []

    for probe in sorted(probes, key=lambda item: item.background_count):
        scenario_id = f"background_density_{probe.background_count}"
        try:
            result = pipeline_runner(
                request=probe.request,
                output_root=root / "cases",
                scenario_id=scenario_id,
                maps_root=maps_root,
                top_k=3,
                use_llm=False,
                use_langchain=False,
                generate_missing_maps=True,
                map_constraints_override=map_constraints_override,
            )
            result_payload = _case_from_pipeline_result(probe, result, expected_road_type)
        except Exception as exc:  # noqa: BLE001 - experiment records and continues.
            result_payload = BackgroundScalingCaseResult(
                requested_background_count=probe.background_count,
                actual_background_count=0,
                pipeline_status="exception",
                validation_passed=False,
                resource_allocation_passed=False,
                resource_conflict_count=0,
                risk_passed=False,
                core_risk_preserved=False,
                passed=False,
                output_dir=str(root / "cases" / scenario_id),
                errors=[str(exc)],
            )
        results.append(result_payload)

    map_ids = {item.map_id for item in results if item.map_id}
    same_map = len(map_ids) == 1 and len(results) > 0
    if not same_map:
        for item in results:
            item.passed = False
            item.errors.append("controlled density variants did not use the same selected map")

    baseline = next((item.min_distance for item in results if item.requested_background_count == 0), None)
    deltas = [abs(item.min_distance - baseline) for item in results if baseline is not None and item.min_distance is not None]
    total = len(results)
    count_matches = sum(item.requested_background_count == item.actual_background_count for item in results)
    preserved = sum(item.core_risk_preserved for item in results)
    conflicts = sum(item.resource_conflict_count > 0 for item in results)
    return BackgroundScalingReport(
        density_levels=[item.background_count for item in sorted(probes, key=lambda value: value.background_count)],
        expected_road_type=expected_road_type,
        total_cases=total,
        passed_cases=sum(item.passed for item in results),
        core_risk_preserved_cases=preserved,
        same_map_all_cases=same_map,
        background_count_match_rate=_rate(count_matches, total),
        core_risk_preservation_rate=_rate(preserved, total),
        resource_conflict_rate=_rate(conflicts, total),
        max_min_distance_delta_from_baseline=round(max(deltas), 6) if deltas else None,
        cases=results,
    )


def write_background_scaling_outputs(output_dir: str | Path, report: BackgroundScalingReport) -> None:
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    (output / "background_scaling_report.json").write_text(report.model_dump_json(indent=2), encoding="utf-8")
    with (output / "background_scaling_matrix.csv").open("w", encoding="utf-8", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(
            [
                "requested_background_count",
                "actual_background_count",
                "map_id",
                "pipeline_status",
                "validation_passed",
                "resource_allocation_passed",
                "resource_conflict_count",
                "risk_passed",
                "core_risk_preserved",
                "min_distance",
                "actual_min_ttc",
                "collision",
                "collision_expected",
                "passed",
                "errors",
            ]
        )
        for item in report.cases:
            writer.writerow(
                [
                    item.requested_background_count,
                    item.actual_background_count,
                    item.map_id or "",
                    item.pipeline_status,
                    item.validation_passed,
                    item.resource_allocation_passed,
                    item.resource_conflict_count,
                    item.risk_passed,
                    item.core_risk_preserved,
                    item.min_distance if item.min_distance is not None else "",
                    item.actual_min_ttc if item.actual_min_ttc is not None else "",
                    item.collision if item.collision is not None else "",
                    item.collision_expected if item.collision_expected is not None else "",
                    item.passed,
                    " | ".join(item.errors),
                ]
            )
    (output / "background_scaling_summary.md").write_text(_summary_markdown(report), encoding="utf-8")


def _case_from_pipeline_result(
    probe: BackgroundDensityProbe,
    result: PipelineResult,
    expected_road_type: str,
) -> BackgroundScalingCaseResult:
    actor_payload = _read_generation_json(result, "actor_role_plan_path", "actor_role_plan.json")
    resource_payload = _read_generation_json(
        result, "resource_allocation_report_path", "resource_allocation_report.json"
    )
    validation_payload = _read_generation_json(result, "validation_report_path", "validation_report.json")
    risk = validation_payload.get("risk", {}) if isinstance(validation_payload.get("risk"), dict) else {}
    actual_count = len(actor_payload.get("background_actor_ids", []))
    conflicts = resource_payload.get("conflicts", [])
    conflict_count = len(conflicts) if isinstance(conflicts, list) else 0
    collision = _optional_bool(risk.get("collision"))
    collision_expected = _optional_bool(risk.get("collision_expected"))
    collision_match = collision_expected is None or collision == collision_expected
    risk_passed = bool(risk.get("passed") is True)
    core_preserved = bool(risk_passed and collision_match)
    validation_passed = bool(validation_payload.get("passed") is True)
    resource_passed = bool(resource_payload.get("passed") is True and conflict_count == 0)
    selected_road_type = _optional_string(result.selected_map.get("road_type"))
    passed = bool(
        result.status == "ok"
        and selected_road_type == expected_road_type
        and actual_count == probe.background_count
        and validation_passed
        and resource_passed
        and core_preserved
    )
    return BackgroundScalingCaseResult(
        requested_background_count=probe.background_count,
        actual_background_count=actual_count,
        map_id=_optional_string(result.selected_map.get("map_id")),
        selected_road_type=selected_road_type,
        pipeline_status=result.status,
        validation_passed=validation_passed,
        resource_allocation_passed=resource_passed,
        resource_conflict_count=conflict_count,
        risk_passed=risk_passed,
        core_risk_preserved=core_preserved,
        min_distance=_optional_float(risk.get("min_distance")),
        actual_min_ttc=_optional_float(risk.get("actual_min_ttc")),
        collision=collision,
        collision_expected=collision_expected,
        passed=passed,
        output_dir=result.output_dir,
        errors=list(result.errors),
    )


def _read_generation_json(result: PipelineResult, key: str, fallback_name: str) -> dict[str, Any]:
    value = result.generation.get(key) if isinstance(result.generation, dict) else None
    candidates = [Path(str(value))] if value else []
    output = Path(result.output_dir)
    candidates.extend([output / fallback_name, output / "scenario" / fallback_name])
    for path in candidates:
        if not path.exists():
            continue
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, OSError):
            continue
        if isinstance(payload, dict):
            return payload
    return {}


def _optional_string(value: Any) -> str | None:
    return str(value) if value not in (None, "") else None


def _optional_float(value: Any) -> float | None:
    if value is None:
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _optional_bool(value: Any) -> bool | None:
    return value if isinstance(value, bool) else None


def _rate(numerator: int, denominator: int) -> float:
    return round(numerator / denominator, 6) if denominator else 0.0


def _summary_markdown(report: BackgroundScalingReport) -> str:
    levels = " / ".join(str(value) for value in report.density_levels)
    lines = [
        "# Controlled Background Density Scaling",
        "",
        f"Density levels: **{levels}**",
        f"Same map for all variants: **{report.same_map_all_cases}**",
        f"Passed: **{report.passed_cases}/{report.total_cases}**",
        f"Core risk preserved: **{report.core_risk_preserved_cases}/{report.total_cases}**",
        f"Background count match rate: **{report.background_count_match_rate:.2%}**",
        f"Resource conflict rate: **{report.resource_conflict_rate:.2%}**",
        "",
        "| Requested background | Actual | Core risk | Resource safe | Min distance | TTC | Passed |",
        "| ---: | ---: | --- | --- | ---: | ---: | --- |",
    ]
    for item in report.cases:
        min_distance = "-" if item.min_distance is None else f"{item.min_distance:.3f}"
        ttc = "-" if item.actual_min_ttc is None else f"{item.actual_min_ttc:.3f}"
        lines.append(
            f"| {item.requested_background_count} | {item.actual_background_count} | "
            f"{item.core_risk_preserved} | {item.resource_allocation_passed} | "
            f"{min_distance} | {ttc} | {item.passed} |"
        )
    lines.append("")
    return "\n".join(lines)
