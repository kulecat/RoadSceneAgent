"""Aggregate repeated real-LLM pipeline runs into robustness statistics."""

from __future__ import annotations

import csv
import json
from collections import Counter
from pathlib import Path
from typing import Any, Iterable

from pydantic import BaseModel, Field


class LiveLLMTrial(BaseModel):
    source_root: str
    report_path: str
    scenario_id: str
    status: str
    success: bool
    query_source: str = ""
    expansion_source: str = ""
    map_aware_expansion_source: str = ""
    stage_count: int = 0
    llm_latency_s: float = 0.0
    used_fallback: bool = False
    failure_category: str = ""
    errors: list[str] = Field(default_factory=list)


class LiveLLMStatisticsReport(BaseModel):
    source_roots: list[str]
    total_trials: int
    successful_trials: int
    failed_trials: int
    success_rate: float
    total_llm_stages: int
    fallback_trials: int
    fallback_rate: float
    repeated_prompt_groups: int
    mean_latency_s: float
    p50_latency_s: float
    p95_latency_s: float
    failure_categories: dict[str, int] = Field(default_factory=dict)
    trials: list[LiveLLMTrial]


def collect_live_llm_statistics(roots: Iterable[str | Path]) -> LiveLLMStatisticsReport:
    source_roots = [Path(root) for root in roots]
    trials: list[LiveLLMTrial] = []
    for root in source_roots:
        for path in sorted(root.rglob("pipeline_report.json")):
            payload = _read_json(path)
            if not payload:
                trials.append(
                    LiveLLMTrial(
                        source_root=str(root),
                        report_path=str(path),
                        scenario_id=path.parent.name,
                        status="report_parse_error",
                        success=False,
                        failure_category="report_parse_error",
                    )
                )
                continue
            traces = payload.get("llm_trace", [])
            if not isinstance(traces, list):
                traces = []
            sources = [str(trace.get("source", "")) for trace in traces if isinstance(trace, dict)]
            stage_latency = sum(float(trace.get("elapsed_s", 0.0) or 0.0) for trace in traces if isinstance(trace, dict))
            query_source = str(payload.get("query_source", ""))
            expansion_source = str(payload.get("expansion_source", ""))
            map_aware_source = str(payload.get("map_aware_expansion_source", ""))
            used_fallback = any(
                "fallback" in source.lower()
                for source in [query_source, expansion_source, map_aware_source, *sources]
            )
            status = str(payload.get("status", "unknown"))
            generation = payload.get("generation", {}) if isinstance(payload.get("generation"), dict) else {}
            validation = generation.get("validation_passed")
            success = status == "ok" and validation is not False
            errors = [str(value) for value in payload.get("errors", [])]
            trials.append(
                LiveLLMTrial(
                    source_root=str(root),
                    report_path=str(path),
                    scenario_id=str(payload.get("scenario_id", path.parent.name)),
                    status=status,
                    success=success,
                    query_source=query_source,
                    expansion_source=expansion_source,
                    map_aware_expansion_source=map_aware_source,
                    stage_count=len(traces),
                    llm_latency_s=round(stage_latency, 6),
                    used_fallback=used_fallback,
                    failure_category="" if success else _failure_category(status, errors),
                    errors=errors,
                )
            )
    total = len(trials)
    successful = sum(item.success for item in trials)
    fallback = sum(item.used_fallback for item in trials)
    latencies = sorted(item.llm_latency_s for item in trials if item.llm_latency_s > 0.0)
    scenario_counts = Counter(item.scenario_id for item in trials)
    failure_categories = Counter(item.failure_category for item in trials if item.failure_category)
    return LiveLLMStatisticsReport(
        source_roots=[str(root) for root in source_roots],
        total_trials=total,
        successful_trials=successful,
        failed_trials=total - successful,
        success_rate=_ratio(successful, total),
        total_llm_stages=sum(item.stage_count for item in trials),
        fallback_trials=fallback,
        fallback_rate=_ratio(fallback, total),
        repeated_prompt_groups=sum(count >= 2 for count in scenario_counts.values()),
        mean_latency_s=round(sum(latencies) / len(latencies), 6) if latencies else 0.0,
        p50_latency_s=_percentile(latencies, 0.5),
        p95_latency_s=_percentile(latencies, 0.95),
        failure_categories=dict(sorted(failure_categories.items())),
        trials=trials,
    )


def write_live_llm_statistics_outputs(
    output_dir: str | Path,
    report: LiveLLMStatisticsReport,
) -> None:
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    (output / "live_llm_statistics.json").write_text(report.model_dump_json(indent=2), encoding="utf-8")
    with (output / "live_llm_trials.csv").open("w", encoding="utf-8", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(
            [
                "scenario_id",
                "source_root",
                "status",
                "success",
                "stage_count",
                "llm_latency_s",
                "used_fallback",
                "failure_category",
                "report_path",
            ]
        )
        for item in report.trials:
            writer.writerow(
                [
                    item.scenario_id,
                    item.source_root,
                    item.status,
                    item.success,
                    item.stage_count,
                    item.llm_latency_s,
                    item.used_fallback,
                    item.failure_category,
                    item.report_path,
                ]
            )
    (output / "live_llm_statistics_summary.md").write_text(_summary(report), encoding="utf-8")


def _read_json(path: Path) -> dict[str, Any]:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError, UnicodeDecodeError):
        return {}
    return value if isinstance(value, dict) else {}


def _failure_category(status: str, errors: list[str]) -> str:
    text = " ".join([status, *errors]).lower()
    if "timeout" in text:
        return "timeout"
    if "map_retrieval" in text or "no map" in text:
        return "map_retrieval"
    if "unsupported" in text or "skill" in text or "fragment" in text:
        return "planning_unsupported"
    if "validation" in text:
        return "validation"
    if "json" in text or "parse" in text:
        return "response_parse"
    return "other"


def _percentile(values: list[float], fraction: float) -> float:
    if not values:
        return 0.0
    index = min(len(values) - 1, max(0, round((len(values) - 1) * fraction)))
    return round(values[index], 6)


def _ratio(value: int, total: int) -> float:
    return round(value / total, 6) if total else 0.0


def _summary(report: LiveLLMStatisticsReport) -> str:
    lines = [
        "# Repeated Live-LLM Robustness",
        "",
        f"- Real pipeline trials: {report.total_trials}",
        f"- Successful: {report.successful_trials}/{report.total_trials} ({report.success_rate:.2%})",
        f"- Repeated prompt groups: {report.repeated_prompt_groups}",
        f"- LLM stages: {report.total_llm_stages}",
        f"- Fallback trials: {report.fallback_trials} ({report.fallback_rate:.2%})",
        f"- Mean / p50 / p95 latency: {report.mean_latency_s:.2f}s / {report.p50_latency_s:.2f}s / {report.p95_latency_s:.2f}s",
        "",
        "| Failure category | Count |",
        "| --- | ---: |",
    ]
    for category, count in report.failure_categories.items():
        lines.append(f"| {category} | {count} |")
    lines.append("")
    return "\n".join(lines)
