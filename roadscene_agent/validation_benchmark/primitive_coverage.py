"""Aggregate primitive-level validation evidence from benchmark cases."""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field


TARGET_PRIMITIVES = (
    "lane_keep",
    "route_follow",
    "follow",
    "lane_change",
    "turn_left",
    "turn_right",
    "fast_approach",
    "merge",
    "cut_in",
    "intrusion",
    "roundabout_enter",
    "roundabout_circulate",
    "roundabout_exit",
)


class PrimitiveCoverageItem(BaseModel):
    primitive: str
    declared_case_count: int
    executed_case_count: int
    validated_case_count: int
    validation_rate: float
    case_ids: list[str] = Field(default_factory=list)
    executed_case_ids: list[str] = Field(default_factory=list)
    max_curvature_observed: float | None = None
    max_lateral_acc_observed: float | None = None
    max_heading_delta_observed: float | None = None


class PrimitiveCoverageReport(BaseModel):
    source_report: str
    target_primitives: list[str]
    covered_primitives: list[str]
    missing_primitives: list[str]
    execution_confirmed_primitives: list[str]
    declared_only_primitives: list[str]
    coverage_rate: float
    execution_confirmation_rate: float
    primitives: list[PrimitiveCoverageItem]


def analyze_primitive_coverage(benchmark_report_path: str | Path) -> PrimitiveCoverageReport:
    report_path = Path(benchmark_report_path)
    report = _read_json(report_path)
    benchmark_root = report_path.parent
    observations: dict[str, list[dict[str, Any]]] = {name: [] for name in TARGET_PRIMITIVES}

    for case in report.get("cases", []):
        if not isinstance(case, dict):
            continue
        case_id = str(case.get("case_id", ""))
        case_dir = _case_dir(case, benchmark_root)
        plan = _read_json(_scenario_path(case_dir, "primitive_composition_plan.json"))
        validation = _read_json(_scenario_path(case_dir, "validation_report.json"))
        declared = {str(value) for value in plan.get("required_primitives", [])}
        executed = _executed_primitives(plan)
        geometry = validation.get("geometry", {}) if isinstance(validation.get("geometry"), dict) else {}
        valid = bool(
            validation.get("passed") is True
            and geometry.get("passed") is True
            and geometry.get("lane_constraint_pass") is True
            and case.get("metrics", {}).get("directionality_valid") is True
        )
        for primitive in TARGET_PRIMITIVES:
            if primitive not in declared and primitive not in executed:
                continue
            observations[primitive].append(
                {
                    "case_id": case_id,
                    "declared": primitive in declared,
                    "executed": primitive in executed,
                    "valid": valid,
                    "max_curvature": _optional_float(geometry.get("max_curvature")),
                    "max_lateral_acc": _optional_float(geometry.get("max_lateral_acc")),
                    "max_heading_delta": _optional_float(geometry.get("max_heading_delta")),
                }
            )

    items: list[PrimitiveCoverageItem] = []
    covered: list[str] = []
    execution_confirmed: list[str] = []
    declared_only: list[str] = []
    for primitive in TARGET_PRIMITIVES:
        rows = observations[primitive]
        declared_rows = [row for row in rows if row["declared"]]
        executed_rows = [row for row in rows if row["executed"]]
        valid_rows = [row for row in rows if row["valid"]]
        if valid_rows:
            covered.append(primitive)
        if executed_rows and any(row["valid"] for row in executed_rows):
            execution_confirmed.append(primitive)
        elif valid_rows:
            declared_only.append(primitive)
        items.append(
            PrimitiveCoverageItem(
                primitive=primitive,
                declared_case_count=len({row["case_id"] for row in declared_rows}),
                executed_case_count=len({row["case_id"] for row in executed_rows}),
                validated_case_count=len({row["case_id"] for row in valid_rows}),
                validation_rate=round(len(valid_rows) / len(rows), 6) if rows else 0.0,
                case_ids=sorted({row["case_id"] for row in rows}),
                executed_case_ids=sorted({row["case_id"] for row in executed_rows}),
                max_curvature_observed=_max_metric(rows, "max_curvature"),
                max_lateral_acc_observed=_max_metric(rows, "max_lateral_acc"),
                max_heading_delta_observed=_max_metric(rows, "max_heading_delta"),
            )
        )
    missing = [primitive for primitive in TARGET_PRIMITIVES if primitive not in covered]
    return PrimitiveCoverageReport(
        source_report=str(report_path),
        target_primitives=list(TARGET_PRIMITIVES),
        covered_primitives=covered,
        missing_primitives=missing,
        execution_confirmed_primitives=execution_confirmed,
        declared_only_primitives=declared_only,
        coverage_rate=round(len(covered) / len(TARGET_PRIMITIVES), 6),
        execution_confirmation_rate=round(len(execution_confirmed) / len(TARGET_PRIMITIVES), 6),
        primitives=items,
    )


def write_primitive_coverage_outputs(output_dir: str | Path, report: PrimitiveCoverageReport) -> None:
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    (output / "primitive_coverage_report.json").write_text(report.model_dump_json(indent=2), encoding="utf-8")
    with (output / "primitive_coverage_matrix.csv").open("w", encoding="utf-8", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(
            [
                "primitive",
                "declared_case_count",
                "executed_case_count",
                "validated_case_count",
                "validation_rate",
                "max_curvature_observed",
                "max_lateral_acc_observed",
                "max_heading_delta_observed",
                "case_ids",
            ]
        )
        for item in report.primitives:
            writer.writerow(
                [
                    item.primitive,
                    item.declared_case_count,
                    item.executed_case_count,
                    item.validated_case_count,
                    item.validation_rate,
                    item.max_curvature_observed if item.max_curvature_observed is not None else "",
                    item.max_lateral_acc_observed if item.max_lateral_acc_observed is not None else "",
                    item.max_heading_delta_observed if item.max_heading_delta_observed is not None else "",
                    ";".join(item.case_ids),
                ]
            )
    (output / "primitive_coverage_summary.md").write_text(_summary_markdown(report), encoding="utf-8")


def _executed_primitives(plan: dict[str, Any]) -> set[str]:
    primitives: set[str] = set()
    for actor in plan.get("actors", []):
        if not isinstance(actor, dict):
            continue
        for step in actor.get("primitive_sequence", []):
            if isinstance(step, dict) and step.get("primitive"):
                primitives.add(str(step["primitive"]))
    for actor in plan.get("background_actors", []):
        if isinstance(actor, dict) and actor.get("behavior"):
            primitives.add(str(actor["behavior"]))
    return primitives


def _case_dir(case: dict[str, Any], benchmark_root: Path) -> Path:
    return Path(str(case.get("output_dir"))) if case.get("output_dir") else benchmark_root / "cases" / str(case.get("case_id", ""))


def _scenario_path(case_dir: Path, file_name: str) -> Path:
    direct = case_dir / file_name
    return direct if direct.exists() else case_dir / "scenario" / file_name


def _read_json(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {}
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError):
        return {}
    return payload if isinstance(payload, dict) else {}


def _optional_float(value: Any) -> float | None:
    if value is None:
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _max_metric(rows: list[dict[str, Any]], key: str) -> float | None:
    values = [float(row[key]) for row in rows if row.get(key) is not None]
    return round(max(values), 6) if values else None


def _summary_markdown(report: PrimitiveCoverageReport) -> str:
    lines = [
        "# Primitive Coverage and Legality",
        "",
        f"- Validated coverage: {len(report.covered_primitives)}/{len(report.target_primitives)} ({report.coverage_rate:.2%})",
        f"- Execution-confirmed: {len(report.execution_confirmed_primitives)}/{len(report.target_primitives)} "
        f"({report.execution_confirmation_rate:.2%})",
        f"- Missing: {', '.join(report.missing_primitives) if report.missing_primitives else 'none'}",
        f"- Declared only: {', '.join(report.declared_only_primitives) if report.declared_only_primitives else 'none'}",
        "",
        "| Primitive | Declared cases | Executed cases | Validated cases | Validation rate |",
        "| --- | ---: | ---: | ---: | ---: |",
    ]
    for item in report.primitives:
        lines.append(
            f"| {item.primitive} | {item.declared_case_count} | {item.executed_case_count} | "
            f"{item.validated_case_count} | {item.validation_rate:.2%} |"
        )
    lines.append("")
    return "\n".join(lines)
