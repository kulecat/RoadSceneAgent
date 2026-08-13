from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field


class ModuleContributionItem(BaseModel):
    module_name: str
    contribution_claim: str
    total_cases: int
    evidence_cases: int
    evidence_rate: float
    evidence_case_ids: list[str] = Field(default_factory=list)
    missing_case_ids: list[str] = Field(default_factory=list)
    notes: str = ""


class ModuleContributionReport(BaseModel):
    source_report: str
    total_cases: int
    modules: list[ModuleContributionItem]


def summarize_module_contributions(benchmark_report_path: str | Path) -> ModuleContributionReport:
    """Summarize module-level evidence from already generated benchmark artifacts."""

    report_path = Path(benchmark_report_path)
    payload = _read_json(report_path)
    cases = [case for case in payload.get("cases", []) if isinstance(case, dict)]
    total_cases = int(payload.get("total_cases", len(cases)))
    benchmark_root = report_path.parent

    evaluators = [
        (
            "Map-RAG and map constraints",
            "Selected maps satisfy the expected road type and hard geometry constraints when present.",
            _has_map_evidence,
            "This complements disable-run map ablations by checking every full-run case for map evidence.",
        ),
        (
            "InteractionGraph",
            "Each executable scenario exposes explicit interaction edges for core risk and/or background traffic.",
            lambda case, case_dir: _interaction_graph_counts(case_dir)[0] > 0,
            "Dangerous/background edges are inspectable before primitive execution.",
        ),
        (
            "SceneFragment composition",
            "Interaction edges are instantiated as reusable dangerous/background scene fragments.",
            lambda case, case_dir: _scene_fragment_counts(case_dir)[0] > 0,
            "This is evidence for fragment-level reuse rather than monolithic scenario skills.",
        ),
        (
            "ResourceAllocator",
            "Generated fragments include reserved regions and pass the resource allocation report.",
            lambda case, case_dir: _has_resource_allocation_evidence(case_dir),
            "The report records core/background time windows and allocation conflicts.",
        ),
        (
            "Timing and risk validation",
            "Timed trajectories satisfy validation and risk metrics for the intended interaction.",
            lambda case, case_dir: _has_timing_and_risk_evidence(case, case_dir),
            "This checks the generated risk report, not just spatial path intersection.",
        ),
        (
            "Visualization and traceability",
            "Each case preserves visualization evidence and benchmark-level traceability artifacts.",
            lambda case, case_dir: _has_visual_trace_evidence(case, case_dir),
            "This connects paper figures back to the generated case directory.",
        ),
    ]

    modules: list[ModuleContributionItem] = []
    for name, claim, evaluator, notes in evaluators:
        evidence_ids: list[str] = []
        missing_ids: list[str] = []
        for case in cases:
            case_id = str(case.get("case_id", ""))
            case_dir = _case_dir(case, benchmark_root)
            if evaluator(case, case_dir):
                evidence_ids.append(case_id)
            else:
                missing_ids.append(case_id)
        modules.append(
            ModuleContributionItem(
                module_name=name,
                contribution_claim=claim,
                total_cases=len(cases),
                evidence_cases=len(evidence_ids),
                evidence_rate=round(len(evidence_ids) / len(cases), 6) if cases else 0.0,
                evidence_case_ids=evidence_ids,
                missing_case_ids=missing_ids,
                notes=notes,
            )
        )

    return ModuleContributionReport(source_report=str(report_path), total_cases=total_cases, modules=modules)


def write_module_contribution_outputs(output_dir: str | Path, report: ModuleContributionReport) -> None:
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    (output / "module_contribution_report.json").write_text(
        report.model_dump_json(indent=2),
        encoding="utf-8",
    )
    with (output / "module_contribution_matrix.csv").open("w", encoding="utf-8", newline="") as csv_file:
        writer = csv.writer(csv_file)
        writer.writerow(
            [
                "module_name",
                "evidence_cases",
                "total_cases",
                "evidence_rate",
                "missing_case_ids",
                "contribution_claim",
                "notes",
            ]
        )
        for item in report.modules:
            writer.writerow(
                [
                    item.module_name,
                    item.evidence_cases,
                    item.total_cases,
                    item.evidence_rate,
                    ";".join(item.missing_case_ids),
                    item.contribution_claim,
                    item.notes,
                ]
            )
    (output / "module_contribution_summary.md").write_text(_summary_markdown(report), encoding="utf-8")


def _has_map_evidence(case: dict[str, Any], case_dir: Path) -> bool:
    metrics = case.get("metrics", {})
    if not isinstance(metrics, dict):
        return False
    if metrics.get("selected_road_type") != metrics.get("expected_road_type"):
        return False
    if "map_constraint_pass" in metrics and not bool(metrics.get("map_constraint_pass")):
        return False
    return True


def _interaction_graph_counts(case_dir: Path) -> tuple[int, int, int]:
    payload = _read_json(case_dir / "interaction_graph.json")
    edges = payload.get("edges", [])
    if not isinstance(edges, list):
        return 0, 0, 0
    dangerous = sum(1 for edge in edges if isinstance(edge, dict) and edge.get("priority") == "dangerous")
    background = sum(1 for edge in edges if isinstance(edge, dict) and edge.get("priority") == "background")
    return len(edges), dangerous, background


def _scene_fragment_counts(case_dir: Path) -> tuple[int, int, int]:
    payload = _read_json(case_dir / "scene_fragments.json")
    fragments = payload.get("fragments", [])
    if not isinstance(fragments, list):
        return 0, 0, 0
    dangerous = sum(
        1 for fragment in fragments if isinstance(fragment, dict) and fragment.get("fragment_type") == "dangerous"
    )
    background = sum(
        1 for fragment in fragments if isinstance(fragment, dict) and fragment.get("fragment_type") == "background"
    )
    return len(fragments), dangerous, background


def _has_resource_allocation_evidence(case_dir: Path) -> bool:
    payload = _read_json(case_dir / "resource_allocation_report.json")
    regions = payload.get("reserved_regions", [])
    return bool(payload.get("passed") is True and isinstance(regions, list) and regions)


def _has_timing_and_risk_evidence(case: dict[str, Any], case_dir: Path) -> bool:
    metrics = case.get("metrics", {})
    risk = metrics.get("risk", {}) if isinstance(metrics, dict) else {}
    if isinstance(risk, dict) and risk.get("passed") is True and metrics.get("validation_passed") is True:
        return True
    payload = _read_json(case_dir / "validation_report.json")
    return bool(payload.get("passed") is True and payload.get("risk", {}).get("passed") is True)


def _has_visual_trace_evidence(case: dict[str, Any], case_dir: Path) -> bool:
    if not (case_dir / "pipeline_report.json").exists():
        return False
    if (case_dir / "visualization.png").exists() and (case_dir / "temporal_visualization.png").exists():
        return True
    return (case_dir / "scenario" / "visualization.png").exists() and (
        case_dir / "scenario" / "temporal_visualization.png"
    ).exists()


def _case_dir(case: dict[str, Any], benchmark_root: Path) -> Path:
    output_dir = case.get("output_dir")
    if output_dir:
        return Path(str(output_dir))
    case_id = str(case.get("case_id", ""))
    return benchmark_root / "cases" / case_id


def _read_json(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {}
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return {}
    return payload if isinstance(payload, dict) else {}


def _summary_markdown(report: ModuleContributionReport) -> str:
    lines = [
        "# Module Contribution Evidence",
        "",
        f"Source benchmark: `{report.source_report}`",
        f"Total cases: {report.total_cases}",
        "",
        "| Module | Evidence cases | Evidence rate | Missing cases |",
        "| --- | ---: | ---: | --- |",
    ]
    for item in report.modules:
        missing = ", ".join(item.missing_case_ids) if item.missing_case_ids else "-"
        lines.append(
            f"| {item.module_name} | {item.evidence_cases}/{item.total_cases} | "
            f"{item.evidence_rate:.2%} | {missing} |"
        )
    lines.extend(
        [
            "",
            "## Interpretation",
            "",
            "This table is a post-hoc evidence audit over successful benchmark artifacts. "
            "It complements disable-run ablations by showing which intermediate modules leave "
            "direct, inspectable evidence in each generated case.",
            "",
        ]
    )
    return "\n".join(lines)
