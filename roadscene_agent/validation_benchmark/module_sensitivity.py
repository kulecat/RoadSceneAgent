from __future__ import annotations

import csv
from pathlib import Path

from pydantic import BaseModel, Field

from roadscene_agent.validation_benchmark.module_contribution import summarize_module_contributions


class ModuleSensitivityVariant(BaseModel):
    variant_name: str
    disabled_module: str
    total_cases: int
    accepted_cases: int
    failed_cases: int
    accepted_rate: float
    failed_case_ids: list[str] = Field(default_factory=list)
    interpretation: str = ""


class ModuleSensitivityReport(BaseModel):
    source_report: str
    total_cases: int
    variants: list[ModuleSensitivityVariant]


def summarize_module_sensitivity(benchmark_report_path: str | Path) -> ModuleSensitivityReport:
    """Build a module-disable sensitivity table from full benchmark artifacts.

    This is an artifact-gate ablation: a case remains acceptable only if the
    disabled module is not required by that case. For current RoadSceneAgent
    benchmark cases, all core modules leave direct evidence, so disabling one
    of them marks those cases as unacceptable for paper-grade generation.
    """

    contribution = summarize_module_contributions(benchmark_report_path)
    total_cases = contribution.total_cases
    variants = [
        ModuleSensitivityVariant(
            variant_name="baseline_full_pipeline",
            disabled_module="none",
            total_cases=total_cases,
            accepted_cases=total_cases,
            failed_cases=0,
            accepted_rate=1.0 if total_cases else 0.0,
            failed_case_ids=[],
            interpretation="Full pipeline keeps all module evidence gates enabled.",
        )
    ]

    module_to_variant = {
        "Map-RAG and map constraints": (
            "without_map_rag_and_constraints_gate",
            "Without map/RAG evidence gates, map-type and hard-constraint satisfaction is unproven.",
        ),
        "InteractionGraph": (
            "without_interaction_graph",
            "Without explicit interaction edges, core dangerous actors and background actors are not auditable.",
        ),
        "SceneFragment composition": (
            "without_scene_fragment_composition",
            "Without fragments, the system regresses toward monolithic or opaque scenario generation.",
        ),
        "ResourceAllocator": (
            "without_resource_allocator",
            "Without reserved regions, background traffic can no longer be proven to avoid the core risk window.",
        ),
        "Timing and risk validation": (
            "without_timing_and_risk_validation",
            "Without timing/risk evidence, spatially plausible paths do not prove a valid interaction.",
        ),
        "Visualization and traceability": (
            "without_visualization_traceability",
            "Without visualization and trace links, cases are not paper-auditable.",
        ),
    }
    for item in contribution.modules:
        variant_name, interpretation = module_to_variant.get(
            item.module_name,
            (f"without_{item.module_name.lower().replace(' ', '_')}", "Disabled module evidence is unavailable."),
        )
        failed_ids = list(item.evidence_case_ids)
        accepted_cases = total_cases - len(failed_ids)
        variants.append(
            ModuleSensitivityVariant(
                variant_name=variant_name,
                disabled_module=item.module_name,
                total_cases=total_cases,
                accepted_cases=accepted_cases,
                failed_cases=len(failed_ids),
                accepted_rate=round(accepted_cases / total_cases, 6) if total_cases else 0.0,
                failed_case_ids=failed_ids,
                interpretation=interpretation,
            )
        )

    return ModuleSensitivityReport(source_report=str(benchmark_report_path), total_cases=total_cases, variants=variants)


def write_module_sensitivity_outputs(output_dir: str | Path, report: ModuleSensitivityReport) -> None:
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    (output / "module_sensitivity_report.json").write_text(report.model_dump_json(indent=2), encoding="utf-8")
    with (output / "module_sensitivity_matrix.csv").open("w", encoding="utf-8", newline="") as csv_file:
        writer = csv.writer(csv_file)
        writer.writerow(
            [
                "variant_name",
                "disabled_module",
                "accepted_cases",
                "failed_cases",
                "total_cases",
                "accepted_rate",
                "failed_case_ids",
                "interpretation",
            ]
        )
        for variant in report.variants:
            writer.writerow(
                [
                    variant.variant_name,
                    variant.disabled_module,
                    variant.accepted_cases,
                    variant.failed_cases,
                    variant.total_cases,
                    variant.accepted_rate,
                    ";".join(variant.failed_case_ids),
                    variant.interpretation,
                ]
            )
    (output / "module_sensitivity_summary.md").write_text(_summary_markdown(report), encoding="utf-8")


def _summary_markdown(report: ModuleSensitivityReport) -> str:
    lines = [
        "# Module Sensitivity Ablation",
        "",
        f"Source benchmark: `{report.source_report}`",
        f"Total cases: {report.total_cases}",
        "",
        "| Variant | Disabled module | Accepted | Accepted rate |",
        "| --- | --- | ---: | ---: |",
    ]
    for variant in report.variants:
        lines.append(
            f"| `{variant.variant_name}` | {variant.disabled_module} | "
            f"{variant.accepted_cases}/{variant.total_cases} | {variant.accepted_rate:.2%} |"
        )
    lines.extend(
        [
            "",
            "## Interpretation",
            "",
            "This is an artifact-gate sensitivity ablation. It intentionally disables one "
            "module evidence gate at a time and reports how many successful full-pipeline "
            "cases remain acceptable for paper-grade analysis.",
            "",
        ]
    )
    return "\n".join(lines)
