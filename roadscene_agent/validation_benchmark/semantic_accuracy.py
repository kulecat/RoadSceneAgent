"""Evaluate structured outputs against frozen author-curated benchmark labels."""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any, Iterable

from pydantic import BaseModel, Field


class SemanticFieldAccuracy(BaseModel):
    field: str
    evaluated_labels: int
    correct_labels: int
    accuracy: float


class SemanticAccuracyCaseResult(BaseModel):
    case_id: str
    field_results: dict[str, bool] = Field(default_factory=dict)
    correct_fields: int
    evaluated_fields: int
    accuracy: float


class SemanticAccuracyReport(BaseModel):
    source_report: str
    label_source: str = "author_curated_benchmark_specification"
    labeled_cases: int
    total_field_labels: int
    correct_field_labels: int
    overall_field_accuracy: float
    fields: list[SemanticFieldAccuracy]
    cases: list[SemanticAccuracyCaseResult]


def evaluate_semantic_accuracy(
    benchmark_report_path: str | Path,
    labels: Iterable[dict[str, Any]],
) -> SemanticAccuracyReport:
    report_path = Path(benchmark_report_path)
    benchmark = _read_json(report_path)
    cases_by_id = {
        str(case.get("case_id")): case
        for case in benchmark.get("cases", [])
        if isinstance(case, dict)
    }
    results: list[SemanticAccuracyCaseResult] = []
    for label in labels:
        case_id = str(label.get("case_id", ""))
        case = cases_by_id.get(case_id)
        if case is None:
            continue
        metrics = case.get("metrics", {}) if isinstance(case.get("metrics"), dict) else {}
        case_dir = _case_dir(case, report_path.parent)
        actor_plan = _read_case_json(case_dir, "actor_role_plan.json")
        field_results = _field_results(label, metrics, actor_plan)
        correct = sum(field_results.values())
        total = len(field_results)
        results.append(
            SemanticAccuracyCaseResult(
                case_id=case_id,
                field_results=field_results,
                correct_fields=correct,
                evaluated_fields=total,
                accuracy=_ratio(correct, total),
            )
        )

    field_names = sorted({name for result in results for name in result.field_results})
    fields = []
    for name in field_names:
        values = [result.field_results[name] for result in results if name in result.field_results]
        correct = sum(values)
        fields.append(
            SemanticFieldAccuracy(
                field=name,
                evaluated_labels=len(values),
                correct_labels=correct,
                accuracy=_ratio(correct, len(values)),
            )
        )
    total = sum(item.evaluated_fields for item in results)
    correct = sum(item.correct_fields for item in results)
    return SemanticAccuracyReport(
        source_report=str(report_path),
        labeled_cases=len(results),
        total_field_labels=total,
        correct_field_labels=correct,
        overall_field_accuracy=_ratio(correct, total),
        fields=fields,
        cases=results,
    )


def write_semantic_accuracy_outputs(output_dir: str | Path, report: SemanticAccuracyReport) -> None:
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    (output / "semantic_accuracy_report.json").write_text(
        report.model_dump_json(indent=2), encoding="utf-8"
    )
    with (output / "semantic_accuracy_matrix.csv").open("w", encoding="utf-8", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(["case_id", "field", "correct"])
        for case in report.cases:
            for field, correct in sorted(case.field_results.items()):
                writer.writerow([case.case_id, field, correct])
    (output / "semantic_accuracy_summary.md").write_text(_summary(report), encoding="utf-8")


def _field_results(
    label: dict[str, Any],
    metrics: dict[str, Any],
    actor_plan: dict[str, Any],
) -> dict[str, bool]:
    results: dict[str, bool] = {}
    if label.get("expected_road_type") is not None:
        results["road_type"] = metrics.get("selected_road_type") == label.get("expected_road_type")
    if label.get("expected_vehicle_count") is not None:
        results["vehicle_count"] = int(actor_plan.get("vehicle_count", -1)) == int(label["expected_vehicle_count"])
    if label.get("collision_expected") is not None:
        risk = metrics.get("risk", {}) if isinstance(metrics.get("risk"), dict) else {}
        results["collision_expected"] = bool(risk.get("collision_expected")) == bool(label["collision_expected"])
    if label.get("requires_conflict_point"):
        results["conflict_point_presence"] = _has_point(metrics.get("conflict_point"))
    if label.get("requires_directionality"):
        results["directionality"] = metrics.get("directionality_valid") is True
    if label.get("min_background_actors") is not None:
        actual = len(actor_plan.get("background_actor_ids", []))
        results["background_actor_count"] = actual >= int(label["min_background_actors"])
    if label.get("min_background_route_behaviors") is not None:
        behaviors = metrics.get("background_route_behaviors", [])
        results["background_behavior_count"] = len(set(behaviors)) >= int(label["min_background_route_behaviors"])
    if label.get("expected_map_constraints"):
        results["map_constraints"] = metrics.get("map_constraint_pass") is True
    return results


def _case_dir(case: dict[str, Any], benchmark_root: Path) -> Path:
    if case.get("output_dir"):
        return Path(str(case["output_dir"]))
    return benchmark_root / "cases" / str(case.get("case_id", ""))


def _read_case_json(case_dir: Path, file_name: str) -> dict[str, Any]:
    direct = case_dir / file_name
    return _read_json(direct if direct.exists() else case_dir / "scenario" / file_name)


def _read_json(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {}
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}
    return value if isinstance(value, dict) else {}


def _has_point(value: Any) -> bool:
    return isinstance(value, (list, tuple)) and len(value) >= 2


def _ratio(correct: int, total: int) -> float:
    return round(correct / total, 6) if total else 0.0


def _summary(report: SemanticAccuracyReport) -> str:
    lines = [
        "# Structured Semantic Accuracy",
        "",
        f"- Label source: `{report.label_source}`",
        f"- Labeled cases: {report.labeled_cases}",
        f"- Field labels: {report.correct_field_labels}/{report.total_field_labels}",
        f"- Overall field accuracy: {report.overall_field_accuracy:.2%}",
        "",
        "| Field | Correct | Evaluated | Accuracy |",
        "| --- | ---: | ---: | ---: |",
    ]
    for field in report.fields:
        lines.append(
            f"| {field.field} | {field.correct_labels} | {field.evaluated_labels} | {field.accuracy:.2%} |"
        )
    lines.extend(
        [
            "",
            "These labels are frozen from the author-curated benchmark specification, not inferred from system output.",
            "",
        ]
    )
    return "\n".join(lines)
