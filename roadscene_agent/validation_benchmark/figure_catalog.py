from __future__ import annotations

import csv
import json
import shutil
from pathlib import Path

from PIL import Image, ImageDraw
from pydantic import BaseModel, Field


DEFAULT_SELECTED_FILES = [
    "smoke_multi_lane_straight_lane_change_visualization.png",
    "smoke_multi_lane_straight_lane_change_temporal_visualization.png",
    "smoke_four_way_left_turn_visualization.png",
    "smoke_four_way_left_turn_temporal_visualization.png",
    "smoke_y_asymmetric_turn_collision_visualization.png",
    "smoke_y_asymmetric_turn_collision_temporal_visualization.png",
    "smoke_roundabout_exit_cut_in_visualization.png",
    "smoke_roundabout_exit_cut_in_temporal_visualization.png",
    "full_ramp_yield_near_miss_visualization.png",
    "full_roundabout_background_visualization.png",
    "full_t_background_visualization.png",
    "full_y_background_visualization.png",
]


class FigureCatalogItem(BaseModel):
    index: int
    file_name: str
    role: str
    case_key: str
    source_path: str
    output_file_name: str
    caption: str
    available: bool


class FigureCatalogReport(BaseModel):
    source_dir: str
    total_requested: int
    total_selected: int
    missing_files: list[str] = Field(default_factory=list)
    items: list[FigureCatalogItem] = Field(default_factory=list)


def build_figure_catalog(
    source_dir: str | Path,
    selected_files: list[str] | None = None,
) -> FigureCatalogReport:
    source = Path(source_dir)
    requested = selected_files or DEFAULT_SELECTED_FILES
    items: list[FigureCatalogItem] = []
    missing: list[str] = []
    selected_index = 1
    for file_name in requested:
        source_path = source / file_name
        available = source_path.exists()
        if not available:
            missing.append(file_name)
            continue
        output_file_name = f"{selected_index:02d}_{file_name}"
        items.append(
            FigureCatalogItem(
                index=selected_index,
                file_name=file_name,
                role=_figure_role(file_name),
                case_key=_case_key(file_name),
                source_path=str(source_path),
                output_file_name=output_file_name,
                caption=_caption_for(file_name),
                available=True,
            )
        )
        selected_index += 1
    return FigureCatalogReport(
        source_dir=str(source),
        total_requested=len(requested),
        total_selected=len(items),
        missing_files=missing,
        items=items,
    )


def write_figure_catalog_outputs(output_dir: str | Path, report: FigureCatalogReport) -> None:
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    selected_dir = output / "selected_figures"
    selected_dir.mkdir(exist_ok=True)

    for item in report.items:
        shutil.copy2(Path(item.source_path), selected_dir / item.output_file_name)

    (output / "figure_catalog_report.json").write_text(report.model_dump_json(indent=2), encoding="utf-8")
    _write_matrix(output / "figure_catalog_matrix.csv", report)
    (output / "figure_catalog_summary.md").write_text(_summary_markdown(report), encoding="utf-8")
    _write_contact_sheet(selected_dir, report.items, output / "contact_sheet.png")


def _figure_role(file_name: str) -> str:
    if "temporal_visualization" in file_name:
        return "temporal_visualization"
    if "visualization" in file_name:
        return "trajectory_visualization"
    return "figure"


def _case_key(file_name: str) -> str:
    return file_name.replace("_temporal_visualization.png", "").replace("_visualization.png", "")


def _caption_for(file_name: str) -> str:
    case_key = _case_key(file_name).replace("_", " ")
    role = "temporal" if "temporal" in file_name else "trajectory"
    return f"{case_key}: {role} view"


def _write_matrix(path: Path, report: FigureCatalogReport) -> None:
    with path.open("w", encoding="utf-8", newline="") as csv_file:
        writer = csv.writer(csv_file)
        writer.writerow(["index", "case_key", "role", "file_name", "output_file_name", "caption", "source_path"])
        for item in report.items:
            writer.writerow(
                [
                    item.index,
                    item.case_key,
                    item.role,
                    item.file_name,
                    item.output_file_name,
                    item.caption,
                    item.source_path,
                ]
            )


def _summary_markdown(report: FigureCatalogReport) -> str:
    lines = [
        "# Paper Figure Catalog",
        "",
        f"Source directory: `{report.source_dir}`",
        f"Selected figures: {report.total_selected}/{report.total_requested}",
        "",
        "| Index | Role | File | Suggested caption |",
        "| ---: | --- | --- | --- |",
    ]
    for item in report.items:
        lines.append(f"| {item.index} | {item.role} | `{item.output_file_name}` | {item.caption} |")
    if report.missing_files:
        lines.extend(["", "## Missing Requested Files", ""])
        lines.extend(f"- `{file_name}`" for file_name in report.missing_files)
    lines.append("")
    return "\n".join(lines)


def _write_contact_sheet(selected_dir: Path, items: list[FigureCatalogItem], output_path: Path) -> None:
    if not items:
        Image.new("RGB", (640, 360), color="white").save(output_path)
        return

    thumb_width = 360
    thumb_height = 220
    caption_height = 42
    columns = 2
    rows = (len(items) + columns - 1) // columns
    sheet = Image.new("RGB", (columns * thumb_width, rows * (thumb_height + caption_height)), color="white")
    draw = ImageDraw.Draw(sheet)

    for position, item in enumerate(items):
        image_path = selected_dir / item.output_file_name
        with Image.open(image_path) as image:
            image.thumbnail((thumb_width - 12, thumb_height - 12))
            x = (position % columns) * thumb_width + (thumb_width - image.width) // 2
            y = (position // columns) * (thumb_height + caption_height) + 6
            sheet.paste(image.convert("RGB"), (x, y))
        caption_x = (position % columns) * thumb_width + 8
        caption_y = (position // columns) * (thumb_height + caption_height) + thumb_height + 4
        draw.text((caption_x, caption_y), f"{item.index}. {item.caption[:48]}", fill=(0, 0, 0))

    sheet.save(output_path)
