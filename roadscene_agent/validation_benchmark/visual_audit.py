from __future__ import annotations

import csv
import json
from pathlib import Path

from PIL import Image
from pydantic import BaseModel, Field


class VisualizationAuditItem(BaseModel):
    path: str
    file_name: str
    file_size: int
    valid: bool
    width: int | None = None
    height: int | None = None
    nonblank: bool = False
    error: str = ""


class VisualizationAuditReport(BaseModel):
    source_dir: str
    total_png: int
    valid_png: int
    nonblank_png: int
    min_width: int | None = None
    min_height: int | None = None
    items: list[VisualizationAuditItem] = Field(default_factory=list)


def audit_visualization_folder(source_dir: str | Path) -> VisualizationAuditReport:
    source = Path(source_dir)
    items: list[VisualizationAuditItem] = []

    for image_path in sorted(source.glob("*.png")):
        file_size = image_path.stat().st_size
        try:
            with Image.open(image_path) as image:
                image.verify()
            with Image.open(image_path) as image:
                width, height = image.size
            items.append(
                VisualizationAuditItem(
                    path=str(image_path),
                    file_name=image_path.name,
                    file_size=file_size,
                    valid=True,
                    width=width,
                    height=height,
                    nonblank=file_size > 0 and width > 0 and height > 0,
                )
            )
        except Exception as exc:  # pragma: no cover - defensive audit path
            items.append(
                VisualizationAuditItem(
                    path=str(image_path),
                    file_name=image_path.name,
                    file_size=file_size,
                    valid=False,
                    error=str(exc),
                )
            )

    valid_items = [item for item in items if item.valid and item.width is not None and item.height is not None]
    return VisualizationAuditReport(
        source_dir=str(source),
        total_png=len(items),
        valid_png=sum(1 for item in items if item.valid),
        nonblank_png=sum(1 for item in items if item.nonblank),
        min_width=min((item.width for item in valid_items), default=None),
        min_height=min((item.height for item in valid_items), default=None),
        items=items,
    )


def write_visual_audit_outputs(output_dir: str | Path, report: VisualizationAuditReport) -> None:
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)

    (output / "visual_audit_report.json").write_text(
        report.model_dump_json(indent=2),
        encoding="utf-8",
    )

    with (output / "visual_audit_matrix.csv").open("w", encoding="utf-8", newline="") as csv_file:
        writer = csv.writer(csv_file)
        writer.writerow(["file_name", "valid", "nonblank", "width", "height", "file_size", "error"])
        for item in report.items:
            writer.writerow(
                [
                    item.file_name,
                    item.valid,
                    item.nonblank,
                    item.width,
                    item.height,
                    item.file_size,
                    item.error,
                ]
            )

    summary = [
        "# Visualization Audit Summary",
        "",
        f"Source: `{report.source_dir}`",
        f"Total PNG: {report.total_png}",
        f"Valid PNG: {report.valid_png}/{report.total_png}",
        f"Nonblank PNG: {report.nonblank_png}/{report.total_png}",
        f"Minimum size: {report.min_width} x {report.min_height}",
        "",
    ]
    if report.valid_png != report.total_png:
        summary.append("## Invalid Files")
        summary.append("")
        for item in report.items:
            if not item.valid:
                summary.append(f"- `{item.file_name}`: {item.error}")
        summary.append("")

    (output / "visual_audit_summary.md").write_text("\n".join(summary), encoding="utf-8")
