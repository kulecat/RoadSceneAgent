from __future__ import annotations

import csv
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from PIL import Image, ImageDraw
from pydantic import BaseModel, Field


class ChartDataPoint(BaseModel):
    label: str
    value: float


class PaperChartItem(BaseModel):
    chart_name: str
    file_name: str
    title: str
    value_label: str
    data: list[ChartDataPoint] = Field(default_factory=list)


class PaperChartsReport(BaseModel):
    total_charts: int
    charts: list[PaperChartItem] = Field(default_factory=list)


def build_paper_charts(
    main_benchmark_table: str | Path,
    background_metrics_table: str | Path,
    ablation_matrix: str | Path,
    failure_matrix: str | Path,
) -> PaperChartsReport:
    charts = [
        PaperChartItem(
            chart_name="terrain_success_rate",
            file_name="terrain_success_rate.png",
            title="Benchmark Success Rate by Terrain",
            value_label="pass rate",
            data=_terrain_success_data(Path(main_benchmark_table)),
        ),
        PaperChartItem(
            chart_name="ablation_pass_rate",
            file_name="ablation_pass_rate.png",
            title="Ablation Pass Rate",
            value_label="pass rate",
            data=_ablation_pass_rate_data(Path(ablation_matrix)),
        ),
        PaperChartItem(
            chart_name="failure_category_counts",
            file_name="failure_category_counts.png",
            title="Failure Category Counts",
            value_label="count",
            data=_failure_category_data(Path(failure_matrix)),
        ),
        PaperChartItem(
            chart_name="background_behavior_diversity",
            file_name="background_behavior_diversity.png",
            title="Average Background Behavior Diversity by Terrain",
            value_label="avg behavior types",
            data=_background_diversity_data(Path(background_metrics_table)),
        ),
    ]
    return PaperChartsReport(total_charts=len(charts), charts=charts)


def write_paper_charts_outputs(output_dir: str | Path, report: PaperChartsReport) -> None:
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    for chart in report.charts:
        _draw_bar_chart(chart, output / chart.file_name)
    (output / "paper_charts_report.json").write_text(report.model_dump_json(indent=2), encoding="utf-8")
    _write_matrix(output / "paper_charts_matrix.csv", report)
    (output / "paper_charts_summary.md").write_text(_summary_markdown(report), encoding="utf-8")


def _terrain_success_data(path: Path) -> list[ChartDataPoint]:
    totals: dict[str, int] = defaultdict(int)
    passed: dict[str, int] = defaultdict(int)
    for row in _read_csv(path):
        terrain = row.get("terrain", "")
        if not terrain:
            continue
        totals[terrain] += 1
        if _truthy(row.get("passed", "")):
            passed[terrain] += 1
    return [
        ChartDataPoint(label=terrain, value=round(passed[terrain] / totals[terrain], 6))
        for terrain in sorted(totals)
        if totals[terrain]
    ]


def _ablation_pass_rate_data(path: Path) -> list[ChartDataPoint]:
    points: list[ChartDataPoint] = []
    for row in _read_csv(path):
        variant = row.get("variant", "")
        if not variant:
            continue
        points.append(ChartDataPoint(label=variant, value=float(row.get("passed_rate", 0.0) or 0.0)))
    return points


def _failure_category_data(path: Path) -> list[ChartDataPoint]:
    counts: Counter[str] = Counter()
    for row in _read_csv(path):
        category = row.get("failure_category", "")
        if category:
            counts[category] += 1
    return [ChartDataPoint(label=label, value=float(count)) for label, count in sorted(counts.items())]


def _background_diversity_data(path: Path) -> list[ChartDataPoint]:
    totals: dict[str, float] = defaultdict(float)
    counts: dict[str, int] = defaultdict(int)
    for row in _read_csv(path):
        terrain = row.get("terrain", "")
        if not terrain:
            continue
        behaviors = [item for item in row.get("background_route_behaviors", "").split(";") if item]
        if not behaviors:
            continue
        totals[terrain] += len(set(behaviors))
        counts[terrain] += 1
    return [
        ChartDataPoint(label=terrain, value=round(totals[terrain] / counts[terrain], 6))
        for terrain in sorted(counts)
        if counts[terrain]
    ]


def _draw_bar_chart(chart: PaperChartItem, path: Path) -> None:
    width = 1100
    height = 680
    margin_left = 210
    margin_right = 70
    margin_top = 80
    margin_bottom = 120
    plot_width = width - margin_left - margin_right
    plot_height = height - margin_top - margin_bottom
    image = Image.new("RGB", (width, height), color="white")
    draw = ImageDraw.Draw(image)
    draw.text((margin_left, 24), chart.title, fill=(0, 0, 0))

    if not chart.data:
        draw.text((margin_left, margin_top), "No data", fill=(0, 0, 0))
        image.save(path)
        return

    max_value = max(point.value for point in chart.data) or 1.0
    max_axis = 1.0 if max_value <= 1.0 else max_value
    bar_gap = 8
    bar_height = max(18, int((plot_height - bar_gap * (len(chart.data) - 1)) / len(chart.data)))
    for index, point in enumerate(chart.data):
        y = margin_top + index * (bar_height + bar_gap)
        bar_width = int(plot_width * (point.value / max_axis))
        color = _palette(index)
        draw.rectangle([margin_left, y, margin_left + bar_width, y + bar_height], fill=color)
        draw.rectangle([margin_left, y, margin_left + plot_width, y + bar_height], outline=(210, 210, 210))
        label = _short_label(point.label)
        draw.text((14, y + 2), label, fill=(0, 0, 0))
        value_text = _format_chart_value(point.value, chart.value_label, max_axis)
        draw.text((margin_left + min(bar_width + 8, plot_width - 50), y + 2), value_text, fill=(0, 0, 0))

    draw.line([margin_left, margin_top, margin_left, margin_top + plot_height], fill=(0, 0, 0))
    draw.line([margin_left, margin_top + plot_height, margin_left + plot_width, margin_top + plot_height], fill=(0, 0, 0))
    draw.text((margin_left, height - 44), chart.value_label, fill=(0, 0, 0))
    image.save(path)


def _write_matrix(path: Path, report: PaperChartsReport) -> None:
    with path.open("w", encoding="utf-8", newline="") as csv_file:
        writer = csv.writer(csv_file)
        writer.writerow(["chart_name", "file_name", "title", "label", "value"])
        for chart in report.charts:
            for point in chart.data:
                writer.writerow([chart.chart_name, chart.file_name, chart.title, point.label, point.value])


def _summary_markdown(report: PaperChartsReport) -> str:
    lines = ["# Paper Charts", "", f"Total charts: {report.total_charts}", ""]
    for chart in report.charts:
        lines.extend([f"## {chart.chart_name}", "", f"- File: `{chart.file_name}`", f"- Data points: {len(chart.data)}", ""])
    return "\n".join(lines)


def _read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as csv_file:
        return list(csv.DictReader(csv_file))


def _truthy(value: Any) -> bool:
    return str(value).strip().lower() in {"true", "1", "yes", "passed"}


def _short_label(label: str, limit: int = 28) -> str:
    return label if len(label) <= limit else f"{label[: limit - 3]}..."


def _format_chart_value(value: float, value_label: str, max_axis: float) -> str:
    if value_label.startswith("avg") or value_label == "metric value":
        return f"{value:.2f}"
    return f"{value:.0f}" if max_axis > 1.0 else f"{value:.0%}"


def _palette(index: int) -> tuple[int, int, int]:
    colors = [
        (62, 116, 196),
        (230, 126, 34),
        (46, 160, 67),
        (180, 83, 165),
        (203, 67, 53),
        (39, 174, 96),
        (52, 152, 219),
        (125, 102, 170),
    ]
    return colors[index % len(colors)]
