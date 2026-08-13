"""Run RoadSceneAgent capability benchmark cases."""

from __future__ import annotations

import csv
import json
import shutil
from collections import Counter
from pathlib import Path
from typing import Any, Callable

from pydantic import BaseModel, Field

from roadscene_agent.pipeline.orchestrator import run_llm_pipeline
from roadscene_agent.pipeline.report import PipelineResult
from roadscene_agent.validation_benchmark.analyzer import CaseReport, analyze_case_result
from roadscene_agent.validation_benchmark.cases import BenchmarkCase

PipelineRunner = Callable[..., PipelineResult]


class BenchmarkReport(BaseModel):
    run_id: str
    total_cases: int
    passed_cases: int
    failed_cases: int
    passed_rate: float
    status_counts: dict[str, int] = Field(default_factory=dict)
    terrain_board: dict[str, str] = Field(default_factory=dict)
    scenario_board: dict[str, str] = Field(default_factory=dict)
    background_board: dict[str, str] = Field(default_factory=dict)
    cases: list[CaseReport] = Field(default_factory=list)


def run_benchmark(
    cases: list[BenchmarkCase],
    output_dir: str | Path,
    pipeline_runner: PipelineRunner = run_llm_pipeline,
    maps_root: str | Path = "data/generated_maps",
    use_llm: bool = False,
    use_langchain: bool = False,
    generate_missing_maps: bool = True,
    keep_going: bool = True,
    top_k: int = 3,
    dt: float = 0.1,
    run_id: str = "benchmark_run",
) -> BenchmarkReport:
    target = Path(output_dir)
    target.mkdir(parents=True, exist_ok=True)
    case_root = target / "cases"
    case_root.mkdir(exist_ok=True)
    reports: list[CaseReport] = []

    for case in cases:
        try:
            result = pipeline_runner(
                request=case.request,
                output_root=case_root,
                scenario_id=case.case_id,
                maps_root=maps_root,
                top_k=top_k,
                use_llm=use_llm,
                use_langchain=use_langchain,
                generate_missing_maps=generate_missing_maps,
                map_constraints_override=case.expected_map_constraints,
                risk_requirements_override=_risk_requirements_override(case),
                dt=dt,
            )
            case_report = analyze_case_result(case, result)
        except Exception as exc:  # noqa: BLE001 - benchmark must classify failures and keep moving.
            case_report = CaseReport(
                case_id=case.case_id,
                terrain=case.terrain,
                scenario_name=case.scenario_name,
                status="failed_primitive_composition",
                passed=False,
                failure_reasons=[str(exc)],
                output_dir=str(case_root / case.case_id),
            )
            if not keep_going:
                _write_case_report(case_root, case_report)
                reports.append(case_report)
                break
        _write_case_report(case_root, case_report)
        reports.append(case_report)
        _copy_sample_visualization(target, case_report)
        if not case_report.passed and not keep_going:
            break

    report = _build_report(run_id, reports)
    _write_outputs(target, report)
    return report


def _write_case_report(case_root: Path, report: CaseReport) -> None:
    case_dir = case_root / report.case_id
    case_dir.mkdir(parents=True, exist_ok=True)
    (case_dir / "case_report.json").write_text(
        json.dumps(report.model_dump(mode="json"), ensure_ascii=False, indent=2),
        encoding="utf-8",
    )


def _risk_requirements_override(case: BenchmarkCase) -> dict[str, Any]:
    override: dict[str, Any] = {}
    if case.collision_expected is not None:
        override["collision_expected"] = case.collision_expected
    return override


def _build_report(run_id: str, reports: list[CaseReport]) -> BenchmarkReport:
    total = len(reports)
    passed = sum(1 for report in reports if report.passed)
    status_counts = Counter(report.status for report in reports)
    return BenchmarkReport(
        run_id=run_id,
        total_cases=total,
        passed_cases=passed,
        failed_cases=total - passed,
        passed_rate=round(passed / total, 6) if total else 0.0,
        status_counts=dict(sorted(status_counts.items())),
        terrain_board=_board(reports, "terrain"),
        scenario_board=_board(reports, "scenario_name"),
        background_board=_background_board(reports),
        cases=reports,
    )


def _board(reports: list[CaseReport], field_name: str) -> dict[str, str]:
    values = sorted({str(getattr(report, field_name)) for report in reports})
    board: dict[str, str] = {}
    for value in values:
        matching = [report for report in reports if str(getattr(report, field_name)) == value]
        board[value] = "PASS" if matching and all(report.passed for report in matching) else "FAIL"
    return board


def _background_board(reports: list[CaseReport]) -> dict[str, str]:
    buckets = {
        "4-car mixed background": [report for report in reports if "4" in report.case_id or report.metrics.get("background_actor_count", 0) >= 2],
        "6-car mixed background": [report for report in reports if "6" in report.case_id or report.metrics.get("background_actor_count", 0) >= 4],
        "8-car mixed background": [report for report in reports if "8" in report.case_id or report.metrics.get("background_actor_count", 0) >= 6],
    }
    return {
        name: "N/A" if not items else ("PASS" if all(item.passed for item in items) else "FAIL")
        for name, items in buckets.items()
    }


def _write_outputs(target: Path, report: BenchmarkReport) -> None:
    (target / "benchmark_report.json").write_text(
        json.dumps(report.model_dump(mode="json"), ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    _write_csv(target / "benchmark_matrix.csv", report)
    (target / "benchmark_summary.md").write_text(_summary_markdown(report), encoding="utf-8")
    _write_experiment_outputs(target / "experiments", report)


def _write_csv(path: Path, report: BenchmarkReport) -> None:
    with path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(
            fh,
            fieldnames=["case_id", "terrain", "scenario_name", "status", "passed", "failure_reasons"],
        )
        writer.writeheader()
        for case in report.cases:
            writer.writerow(
                {
                    "case_id": case.case_id,
                    "terrain": case.terrain,
                    "scenario_name": case.scenario_name,
                    "status": case.status,
                    "passed": case.passed,
                    "failure_reasons": " | ".join(case.failure_reasons),
                }
            )


def _summary_markdown(report: BenchmarkReport) -> str:
    lines = [
        f"# RoadSceneAgent Benchmark Summary",
        "",
        f"- Passed: {report.passed_cases}/{report.total_cases}",
        f"- Passed rate: {report.passed_rate:.2%}",
        "",
        "## Terrain Board",
        *[f"- {name}: {status}" for name, status in report.terrain_board.items()],
        "",
        "## Scenario Board",
        *[f"- {name}: {status}" for name, status in report.scenario_board.items()],
        "",
        "## Failed Cases",
    ]
    failed = [case for case in report.cases if not case.passed]
    if not failed:
        lines.append("- None")
    else:
        lines.extend(f"- {case.case_id}: {case.status} - {'; '.join(case.failure_reasons)}" for case in failed)
    return "\n".join(lines) + "\n"


def _copy_sample_visualization(target: Path, report: CaseReport) -> None:
    output_dir = Path(report.output_dir)
    if not output_dir.exists():
        return
    sample_dir = target / ("sample_visualizations" if report.passed else "failed_cases")
    sample_dir.mkdir(exist_ok=True)
    for relative in ["scenario/visualization.png", "scenario/temporal_visualization.png"]:
        source = output_dir / relative
        if source.exists() and source.stat().st_size > 0:
            shutil.copy2(source, sample_dir / f"{report.case_id}_{source.name}")


EXPERIMENT_GROUPS: dict[str, dict[str, Any]] = {
    "RQ1_semantic": {
        "title": "RQ1 Semantic Parsing and Interaction Structuring",
        "metric_keys": ["pipeline_status"],
    },
    "RQ2_map": {
        "title": "RQ2 Map Retrieval and Constraint Satisfaction",
        "metric_keys": ["expected_road_type", "selected_road_type"],
    },
    "RQ3_interaction": {
        "title": "RQ3 InteractionGraph and SceneFragment Reuse",
        "metric_keys": ["directionality_valid", "required_primitives"],
    },
    "RQ4_trajectory": {
        "title": "RQ4 Trajectory Feasibility and Geometry Validity",
        "metric_keys": ["validation_passed"],
    },
    "RQ5_risk": {
        "title": "RQ5 Risk Timing and Interaction Validity",
        "metric_keys": ["risk"],
    },
    "RQ6_background": {
        "title": "RQ6 Background Diversity and Resource Safety",
        "metric_keys": ["background_actor_count", "background_route_behaviors"],
    },
    "RQ7_visualization": {
        "title": "RQ7 Visualization Readability",
        "metric_keys": ["visualization_ok", "temporal_visualization_ok"],
    },
}


def _write_experiment_outputs(root: Path, report: BenchmarkReport) -> None:
    root.mkdir(parents=True, exist_ok=True)
    index: dict[str, Any] = {"run_id": report.run_id, "groups": {}}
    for group_id, config in EXPERIMENT_GROUPS.items():
        group_dir = root / group_id
        group_dir.mkdir(parents=True, exist_ok=True)
        metrics = _experiment_metrics(report, group_id, str(config["title"]))
        (group_dir / "metrics.json").write_text(
            json.dumps(metrics, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        _write_experiment_cases_csv(group_dir / "cases.csv", report.cases, config["metric_keys"])
        (group_dir / "summary.md").write_text(_experiment_summary_markdown(metrics), encoding="utf-8")
        index["groups"][group_id] = {
            "title": config["title"],
            "path": str(group_dir),
            "case_count": report.total_cases,
            "passed_rate": metrics["passed_rate"],
            "status_counts": metrics["status_counts"],
        }
    (root / "experiment_index.json").write_text(
        json.dumps(index, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )


def _experiment_metrics(report: BenchmarkReport, group_id: str, title: str) -> dict[str, Any]:
    status_counts = Counter(case.status for case in report.cases)
    failure_reasons = Counter(
        reason
        for case in report.cases
        for reason in case.failure_reasons
    )
    return {
        "group_id": group_id,
        "title": title,
        "run_id": report.run_id,
        "total_cases": report.total_cases,
        "passed_cases": report.passed_cases,
        "failed_cases": report.failed_cases,
        "passed_rate": report.passed_rate,
        "status_counts": dict(sorted(status_counts.items())),
        "top_failure_reasons": dict(failure_reasons.most_common(10)),
        "terrain_board": report.terrain_board,
        "scenario_board": report.scenario_board,
        "metric_summary": _metric_summary_for_group(group_id, report.cases),
    }


def _metric_summary_for_group(group_id: str, reports: list[CaseReport]) -> dict[str, Any]:
    if group_id == "RQ2_map":
        return {
            "road_type_match_rate": _rate(
                report.metrics.get("selected_road_type") == report.metrics.get("expected_road_type")
                for report in reports
            ),
        }
    if group_id == "RQ4_trajectory":
        return {
            "validation_pass_rate": _rate(bool(report.metrics.get("validation_passed")) for report in reports),
        }
    if group_id == "RQ5_risk":
        risks = [report.metrics.get("risk", {}) for report in reports if isinstance(report.metrics.get("risk"), dict)]
        return {
            "collision_match_available": sum("collision" in risk for risk in risks),
            "mean_min_distance": _mean_number(risk.get("min_distance") for risk in risks),
            "mean_actual_min_ttc": _mean_number(risk.get("actual_min_ttc") for risk in risks),
        }
    if group_id == "RQ6_background":
        return {
            "mean_background_actor_count": _mean_number(
                report.metrics.get("background_actor_count") for report in reports
            ),
            "background_diversity_failure_count": sum(
                1 for report in reports if report.status == "failed_background_diversity"
            ),
        }
    if group_id == "RQ7_visualization":
        return {
            "visualization_pass_rate": _rate(bool(report.metrics.get("visualization_ok")) for report in reports),
            "temporal_visualization_pass_rate": _rate(
                bool(report.metrics.get("temporal_visualization_ok")) for report in reports
            ),
        }
    if group_id == "RQ3_interaction":
        return {
            "directionality_evidence_rate": _rate(
                bool(report.metrics.get("directionality_valid")) for report in reports
            ),
        }
    return {
        "pipeline_ok_rate": _rate(report.metrics.get("pipeline_status") == "ok" for report in reports),
    }


def _write_experiment_cases_csv(path: Path, reports: list[CaseReport], metric_keys: list[str]) -> None:
    fieldnames = [
        "case_id",
        "terrain",
        "scenario_name",
        "status",
        "passed",
        "pipeline_status",
        "expected_road_type",
        "selected_road_type",
        "failure_reasons",
        *metric_keys,
    ]
    unique_fieldnames = list(dict.fromkeys(fieldnames))
    with path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=unique_fieldnames)
        writer.writeheader()
        for report in reports:
            row: dict[str, Any] = {
                "case_id": report.case_id,
                "terrain": report.terrain,
                "scenario_name": report.scenario_name,
                "status": report.status,
                "passed": report.passed,
                "pipeline_status": report.metrics.get("pipeline_status", ""),
                "expected_road_type": report.metrics.get("expected_road_type", ""),
                "selected_road_type": report.metrics.get("selected_road_type", ""),
                "failure_reasons": " | ".join(report.failure_reasons),
            }
            for key in metric_keys:
                row[key] = _csv_value(report.metrics.get(key, ""))
            writer.writerow(row)


def _experiment_summary_markdown(metrics: dict[str, Any]) -> str:
    lines = [
        f"# {metrics['title']}",
        "",
        f"- Run: `{metrics['run_id']}`",
        f"- Passed: {metrics['passed_cases']}/{metrics['total_cases']}",
        f"- Passed rate: {metrics['passed_rate']:.2%}",
        "",
        "## Status Counts",
        *[f"- {status}: {count}" for status, count in metrics["status_counts"].items()],
        "",
        "## Metric Summary",
    ]
    metric_summary = metrics.get("metric_summary", {})
    if metric_summary:
        lines.extend(f"- {name}: {value}" for name, value in metric_summary.items())
    else:
        lines.append("- No derived metrics available.")
    lines.extend(["", "## Top Failure Reasons"])
    top_reasons = metrics.get("top_failure_reasons", {})
    if top_reasons:
        lines.extend(f"- {reason}: {count}" for reason, count in top_reasons.items())
    else:
        lines.append("- None")
    return "\n".join(lines) + "\n"


def _rate(values) -> float:
    items = list(values)
    return round(sum(1 for item in items if item) / len(items), 6) if items else 0.0


def _mean_number(values) -> float | None:
    numbers = [float(value) for value in values if isinstance(value, int | float)]
    return round(sum(numbers) / len(numbers), 6) if numbers else None


def _csv_value(value: Any) -> str:
    if isinstance(value, list):
        return ";".join(str(item) for item in value)
    if isinstance(value, dict):
        return json.dumps(value, ensure_ascii=False, sort_keys=True)
    return str(value)
