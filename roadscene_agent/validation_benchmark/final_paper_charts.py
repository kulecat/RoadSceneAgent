"""Build paper-facing charts for the final experiment set."""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any

from roadscene_agent.validation_benchmark.paper_charts import (
    ChartDataPoint,
    PaperChartItem,
    PaperChartsReport,
    _draw_bar_chart,
)


def build_final_paper_charts(
    *,
    baseline_report: str | Path,
    semantic_report: str | Path,
    timing_report: str | Path,
    primitive_report: str | Path,
    background_report: str | Path,
) -> PaperChartsReport:
    baseline = _read_json(Path(baseline_report))
    semantic = _read_json(Path(semantic_report))
    timing = _read_json(Path(timing_report))
    primitive = _read_json(Path(primitive_report))
    background = _read_json(Path(background_report))
    charts = [
        PaperChartItem(
            chart_name="baseline_comparison",
            file_name="baseline_comparison.png",
            title="B0-B4 Baseline Comparison",
            value_label="pass rate",
            data=[
                ChartDataPoint(label=str(item.get("variant_id", "")), value=float(item.get("passed_rate", 0.0)))
                for item in baseline.get("variants", [])
                if isinstance(item, dict)
            ],
        ),
        PaperChartItem(
            chart_name="semantic_field_accuracy",
            file_name="semantic_field_accuracy.png",
            title="Structured Semantic Accuracy by Field",
            value_label="accuracy",
            data=[
                ChartDataPoint(label=str(item.get("field", "")), value=float(item.get("accuracy", 0.0)))
                for item in semantic.get("fields", [])
                if isinstance(item, dict)
            ],
        ),
        PaperChartItem(
            chart_name="timing_semantics_accuracy",
            file_name="timing_semantics_accuracy.png",
            title="Interaction Timing and Risk-Phase Accuracy",
            value_label="accuracy",
            data=[
                ChartDataPoint(label="arrival_order", value=float(timing.get("arrival_order_accuracy", 0.0))),
                ChartDataPoint(label="delta_t_window", value=float(timing.get("arrival_window_accuracy", 0.0))),
                ChartDataPoint(label="risk_phase", value=float(timing.get("risk_phase_accuracy", 0.0))),
                ChartDataPoint(label="joint_pass", value=float(timing.get("overall_pass_rate", 0.0))),
            ],
        ),
        PaperChartItem(
            chart_name="primitive_validation_rate",
            file_name="primitive_validation_rate.png",
            title="Primitive Execution Validation Rate",
            value_label="validation rate",
            data=[
                ChartDataPoint(label=str(item.get("primitive", "")), value=float(item.get("validation_rate", 0.0)))
                for item in primitive.get("primitives", [])
                if isinstance(item, dict) and int(item.get("executed_case_count", 0) or 0) > 0
            ],
        ),
        PaperChartItem(
            chart_name="background_risk_stability",
            file_name="background_risk_stability.png",
            title="Core-Risk Stability under Background Density",
            value_label="metric value",
            data=_background_points(background),
        ),
    ]
    return PaperChartsReport(total_charts=len(charts), charts=charts)


def write_final_paper_charts_outputs(output_dir: str | Path, report: PaperChartsReport) -> None:
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    for chart in report.charts:
        _draw_bar_chart(chart, output / chart.file_name)
    report_text = report.model_dump_json(indent=2)
    (output / "final_paper_charts_report.json").write_text(report_text, encoding="utf-8")
    (output / "paper_charts_report.json").write_text(report_text, encoding="utf-8")
    matrix_rows: list[list[object]] = []
    with (output / "final_paper_charts_matrix.csv").open("w", encoding="utf-8", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(["chart_name", "file_name", "label", "value"])
        for chart in report.charts:
            for point in chart.data:
                row = [chart.chart_name, chart.file_name, point.label, point.value]
                writer.writerow(row)
                matrix_rows.append(row)
    with (output / "paper_charts_matrix.csv").open("w", encoding="utf-8", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(["chart_name", "file_name", "label", "value"])
        writer.writerows(matrix_rows)
    lines = ["# Final Paper Charts", "", f"Total charts: {report.total_charts}", ""]
    for chart in report.charts:
        lines.extend([f"- `{chart.file_name}`: {chart.title}", ""])
    summary = "\n".join(lines)
    (output / "final_paper_charts_summary.md").write_text(summary, encoding="utf-8")
    (output / "paper_charts_summary.md").write_text(summary, encoding="utf-8")


def _background_points(payload: dict[str, Any]) -> list[ChartDataPoint]:
    points: list[ChartDataPoint] = []
    for item in payload.get("cases", []):
        if not isinstance(item, dict):
            continue
        count = int(item.get("requested_background_count", 0) or 0)
        if item.get("min_distance") is not None:
            points.append(ChartDataPoint(label=f"N={count} min_dist", value=float(item["min_distance"])))
        if item.get("actual_min_ttc") is not None:
            points.append(ChartDataPoint(label=f"N={count} TTC", value=float(item["actual_min_ttc"])))
    return points


def _read_json(path: Path) -> dict[str, Any]:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}
    return value if isinstance(value, dict) else {}
