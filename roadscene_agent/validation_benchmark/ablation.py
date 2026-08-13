"""Summarize benchmark ablation runs for paper-ready comparison tables."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field


class AblationVariantSpec(BaseModel):
    """Input pointer for one already-run benchmark variant."""

    name: str
    report_path: Path
    description: str = ""


class AblationVariantSummary(BaseModel):
    """Normalized benchmark summary for one variant."""

    name: str
    description: str = ""
    report_path: str
    run_id: str
    total_cases: int
    passed_cases: int
    failed_cases: int
    passed_rate: float
    pass_rate_delta: float = 0.0
    passed_cases_delta: int = 0
    status_counts: dict[str, int] = Field(default_factory=dict)
    failed_case_ids: list[str] = Field(default_factory=list)
    newly_failed_case_ids: list[str] = Field(default_factory=list)
    recovered_case_ids: list[str] = Field(default_factory=list)
    failed_cases_detail: list[dict[str, Any]] = Field(default_factory=list)


class AblationComparison(BaseModel):
    """Comparison of multiple benchmark variants against a baseline."""

    baseline_name: str
    variants: list[AblationVariantSummary]


def summarize_ablation_variants(
    specs: list[AblationVariantSpec],
    baseline_name: str,
) -> AblationComparison:
    """Load benchmark reports and compute deltas relative to the baseline variant."""

    if not specs:
        raise ValueError("At least one ablation variant is required.")

    raw_variants = [_load_variant(spec) for spec in specs]
    baseline = next((variant for variant in raw_variants if variant.name == baseline_name), None)
    if baseline is None:
        available = ", ".join(variant.name for variant in raw_variants)
        raise ValueError(f"Baseline variant {baseline_name!r} not found. Available variants: {available}")

    baseline_failed = set(baseline.failed_case_ids)
    compared: list[AblationVariantSummary] = []
    for variant in raw_variants:
        failed = set(variant.failed_case_ids)
        compared.append(
            variant.model_copy(
                update={
                    "pass_rate_delta": round(variant.passed_rate - baseline.passed_rate, 6),
                    "passed_cases_delta": variant.passed_cases - baseline.passed_cases,
                    "newly_failed_case_ids": sorted(failed - baseline_failed),
                    "recovered_case_ids": sorted(baseline_failed - failed),
                }
            )
        )
    return AblationComparison(baseline_name=baseline_name, variants=compared)


def write_ablation_outputs(output_dir: str | Path, comparison: AblationComparison) -> None:
    """Write JSON, CSV, and Markdown outputs for an ablation comparison."""

    target = Path(output_dir)
    target.mkdir(parents=True, exist_ok=True)
    (target / "ablation_report.json").write_text(
        json.dumps(comparison.model_dump(mode="json"), ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    _write_matrix_csv(target / "ablation_matrix.csv", comparison)
    (target / "ablation_summary.md").write_text(_summary_markdown(comparison), encoding="utf-8")


def _load_variant(spec: AblationVariantSpec) -> AblationVariantSummary:
    report_path = Path(spec.report_path)
    payload = json.loads(report_path.read_text(encoding="utf-8"))
    cases = payload.get("cases", [])
    failed_cases = [case for case in cases if not bool(case.get("passed"))]
    failed_case_ids = sorted(str(case.get("case_id", "")) for case in failed_cases if case.get("case_id"))
    status_counts = dict(payload.get("status_counts", {}))
    if not status_counts:
        for case in cases:
            status = str(case.get("status", "unknown"))
            status_counts[status] = status_counts.get(status, 0) + 1
    total_cases = int(payload.get("total_cases", len(cases)))
    passed_cases = int(payload.get("passed_cases", sum(1 for case in cases if case.get("passed"))))
    failed_count = int(payload.get("failed_cases", total_cases - passed_cases))
    passed_rate = float(payload.get("passed_rate", round(passed_cases / total_cases, 6) if total_cases else 0.0))
    return AblationVariantSummary(
        name=spec.name,
        description=spec.description,
        report_path=str(report_path),
        run_id=str(payload.get("run_id", spec.name)),
        total_cases=total_cases,
        passed_cases=passed_cases,
        failed_cases=failed_count,
        passed_rate=round(passed_rate, 6),
        status_counts=dict(sorted((str(key), int(value)) for key, value in status_counts.items())),
        failed_case_ids=failed_case_ids,
        failed_cases_detail=[
            {
                "case_id": case.get("case_id"),
                "terrain": case.get("terrain"),
                "scenario_name": case.get("scenario_name"),
                "status": case.get("status"),
                "failure_reasons": case.get("failure_reasons", []),
            }
            for case in failed_cases
        ],
    )


def _write_matrix_csv(path: Path, comparison: AblationComparison) -> None:
    fieldnames = [
        "variant",
        "description",
        "run_id",
        "total_cases",
        "passed_cases",
        "failed_cases",
        "passed_rate",
        "pass_rate_delta",
        "passed_cases_delta",
        "status_counts",
        "failed_case_ids",
        "newly_failed_case_ids",
        "recovered_case_ids",
        "report_path",
    ]
    with path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        for variant in comparison.variants:
            writer.writerow(
                {
                    "variant": variant.name,
                    "description": variant.description,
                    "run_id": variant.run_id,
                    "total_cases": variant.total_cases,
                    "passed_cases": variant.passed_cases,
                    "failed_cases": variant.failed_cases,
                    "passed_rate": variant.passed_rate,
                    "pass_rate_delta": variant.pass_rate_delta,
                    "passed_cases_delta": variant.passed_cases_delta,
                    "status_counts": json.dumps(variant.status_counts, ensure_ascii=False, sort_keys=True),
                    "failed_case_ids": ";".join(variant.failed_case_ids),
                    "newly_failed_case_ids": ";".join(variant.newly_failed_case_ids),
                    "recovered_case_ids": ";".join(variant.recovered_case_ids),
                    "report_path": variant.report_path,
                }
            )


def _summary_markdown(comparison: AblationComparison) -> str:
    lines = [
        "# RoadSceneAgent Ablation Summary",
        "",
        f"- Baseline: `{comparison.baseline_name}`",
        "",
        "## Variant Matrix",
        "",
        "| Variant | Passed | Passed Rate | Passed rate delta | Newly failed cases |",
        "| --- | ---: | ---: | ---: | --- |",
    ]
    for variant in comparison.variants:
        newly_failed = ", ".join(variant.newly_failed_case_ids) if variant.newly_failed_case_ids else "-"
        lines.append(
            f"| `{variant.name}` | {variant.passed_cases}/{variant.total_cases} | "
            f"{variant.passed_rate:.2%} | {variant.pass_rate_delta:+.2%} | {newly_failed} |"
        )

    lines.extend(["", "## Failed Case Details"])
    any_failed = False
    for variant in comparison.variants:
        if not variant.failed_cases_detail:
            continue
        any_failed = True
        lines.extend(["", f"### {variant.name}"])
        for item in variant.failed_cases_detail:
            reasons = "; ".join(str(reason) for reason in item.get("failure_reasons", [])) or str(item.get("status"))
            lines.append(
                f"- `{item.get('case_id')}` ({item.get('terrain')}, {item.get('scenario_name')}): "
                f"{item.get('status')} - {reasons}"
            )
    if not any_failed:
        lines.append("- None")
    return "\n".join(lines) + "\n"


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Summarize RoadSceneAgent benchmark ablation runs.")
    parser.add_argument("--output-dir", required=True, help="Directory for ablation_report.json/csv/md.")
    parser.add_argument("--baseline", required=True, help="Baseline variant name.")
    parser.add_argument(
        "--variant",
        action="append",
        default=[],
        help="Variant in the form name=path/to/benchmark_report.json. Repeat for each variant.",
    )
    parser.add_argument(
        "--description",
        action="append",
        default=[],
        help="Optional description in the form name=description. Repeat as needed.",
    )
    return parser


def main() -> int:
    args = build_parser().parse_args()
    descriptions = _parse_key_values(args.description)
    specs = [
        AblationVariantSpec(name=name, report_path=Path(path), description=descriptions.get(name, ""))
        for name, path in _parse_key_values(args.variant).items()
    ]
    comparison = summarize_ablation_variants(specs, baseline_name=args.baseline)
    write_ablation_outputs(args.output_dir, comparison)
    print(json.dumps(comparison.model_dump(mode="json"), ensure_ascii=False, indent=2))
    return 0


def _parse_key_values(items: list[str]) -> dict[str, str]:
    parsed: dict[str, str] = {}
    for item in items:
        if "=" not in item:
            raise ValueError(f"Expected KEY=VALUE, got {item!r}")
        key, value = item.split("=", 1)
        parsed[key] = value
    return parsed


if __name__ == "__main__":
    raise SystemExit(main())
