"""Assemble strict module ablations from actual generation and trajectory replays."""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any

from pydantic import BaseModel


class StrictModuleAblationVariant(BaseModel):
    module: str
    source_variant: str
    total_cases: int
    passed_cases: int
    passed_rate: float
    full_pass_rate: float
    absolute_drop: float
    execution_mode: str
    direct_execution_evidence: bool
    notes: str = ""


class StrictModuleAblationReport(BaseModel):
    baseline_report: str
    no_refinement_report: str
    rerun_variants: int
    variants: list[StrictModuleAblationVariant]


def build_strict_module_ablation(
    baseline_root: str | Path,
    no_refinement_root: str | Path,
) -> StrictModuleAblationReport:
    baseline_path = Path(baseline_root) / "baseline_comparison_report.json"
    no_refinement_path = Path(no_refinement_root) / "benchmark_report.json"
    baseline = _read_json(baseline_path)
    variants = {
        str(item.get("variant_id")): item
        for item in baseline.get("variants", [])
        if isinstance(item, dict)
    }
    full = variants.get("ours_full", {})
    full_rate = float(full.get("passed_rate", 0.0) or 0.0)
    mappings = [
        ("map_rag", "B0_random_map_random_route"),
        ("interaction_graph_and_scene_fragment", "B1_direct_plan_no_interaction_graph"),
        ("timing_alignment", "B3_no_timing_alignment"),
        ("resource_allocator", "B4_no_resource_allocator"),
    ]
    rows = [
        _variant_from_baseline(module, source, variants.get(source, {}), full_rate)
        for module, source in mappings
    ]
    no_refinement = _read_json(no_refinement_path)
    total = int(no_refinement.get("total_cases", 0) or 0)
    passed = int(no_refinement.get("passed_cases", 0) or 0)
    rate = round(passed / total, 6) if total else 0.0
    rows.append(
        StrictModuleAblationVariant(
            module="interaction_refinement",
            source_variant="historical_without_interaction_refinement",
            total_cases=total,
            passed_cases=passed,
            passed_rate=rate,
            full_pass_rate=full_rate,
            absolute_drop=round(full_rate - rate, 6),
            execution_mode="actual_pre_refinement_full_rerun",
            direct_execution_evidence=bool(total),
            notes=(
                "Uses the archived full run produced before executable conflict-point refinement and "
                "rear-end near-miss stabilization were enabled."
            ),
        )
    )
    return StrictModuleAblationReport(
        baseline_report=str(baseline_path),
        no_refinement_report=str(no_refinement_path),
        rerun_variants=sum(item.direct_execution_evidence for item in rows),
        variants=rows,
    )


def write_strict_module_ablation_outputs(
    output_dir: str | Path,
    report: StrictModuleAblationReport,
) -> None:
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    (output / "strict_module_ablation_report.json").write_text(
        report.model_dump_json(indent=2), encoding="utf-8"
    )
    with (output / "strict_module_ablation_matrix.csv").open("w", encoding="utf-8", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(
            [
                "module",
                "source_variant",
                "execution_mode",
                "total_cases",
                "passed_cases",
                "passed_rate",
                "full_pass_rate",
                "absolute_drop",
                "direct_execution_evidence",
            ]
        )
        for item in report.variants:
            writer.writerow(
                [
                    item.module,
                    item.source_variant,
                    item.execution_mode,
                    item.total_cases,
                    item.passed_cases,
                    item.passed_rate,
                    item.full_pass_rate,
                    item.absolute_drop,
                    item.direct_execution_evidence,
                ]
            )
    (output / "strict_module_ablation_summary.md").write_text(_summary(report), encoding="utf-8")


def _variant_from_baseline(
    module: str,
    source: str,
    payload: dict[str, Any],
    full_rate: float,
) -> StrictModuleAblationVariant:
    rate = float(payload.get("passed_rate", 0.0) or 0.0)
    mode = str(payload.get("execution_mode", ""))
    direct = mode.startswith("actual_")
    return StrictModuleAblationVariant(
        module=module,
        source_variant=source,
        total_cases=int(payload.get("total_cases", 0) or 0),
        passed_cases=int(payload.get("passed_cases", 0) or 0),
        passed_rate=rate,
        full_pass_rate=full_rate,
        absolute_drop=round(full_rate - rate, 6),
        execution_mode=mode,
        direct_execution_evidence=direct,
    )


def _read_json(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {}
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}
    return value if isinstance(value, dict) else {}


def _summary(report: StrictModuleAblationReport) -> str:
    lines = [
        "# Strict Module Disable-Run Ablation",
        "",
        f"- Direct rerun/replay variants: {report.rerun_variants}",
        "",
        "| Disabled module | Execution mode | Passed | Pass rate | Absolute drop |",
        "| --- | --- | ---: | ---: | ---: |",
    ]
    for item in report.variants:
        lines.append(
            f"| {item.module} | {item.execution_mode} | {item.passed_cases}/{item.total_cases} | "
            f"{item.passed_rate:.2%} | {item.absolute_drop:.2%} |"
        )
    lines.append("")
    return "\n".join(lines)
