"""Audit publication-facing PNG dimensions and print resolution."""

from __future__ import annotations

import csv
from pathlib import Path

from PIL import Image
from pydantic import BaseModel, Field


class PublicationRenderItem(BaseModel):
    image_path: str
    width: int
    height: int
    dpi_x: float
    dpi_y: float
    size_passed: bool
    dpi_passed: bool
    publication_ready: bool


class PublicationRenderAuditReport(BaseModel):
    source_dir: str
    total_images: int
    publication_ready_images: int
    pass_rate: float
    minimum_width: int
    minimum_height: int
    minimum_dpi: float
    items: list[PublicationRenderItem] = Field(default_factory=list)


def audit_publication_render_folder(
    source_dir: str | Path,
    *,
    minimum_width: int = 1800,
    minimum_height: int = 760,
    minimum_dpi: float = 299.0,
) -> PublicationRenderAuditReport:
    source = Path(source_dir)
    items: list[PublicationRenderItem] = []
    for path in sorted(source.glob("*.png")):
        with Image.open(path) as image:
            width, height = image.size
            dpi = image.info.get("dpi") or (0.0, 0.0)
            dpi_x = float(dpi[0])
            dpi_y = float(dpi[1])
        size_passed = width >= minimum_width and height >= minimum_height
        dpi_passed = dpi_x >= minimum_dpi and dpi_y >= minimum_dpi
        items.append(
            PublicationRenderItem(
                image_path=str(path),
                width=width,
                height=height,
                dpi_x=round(dpi_x, 3),
                dpi_y=round(dpi_y, 3),
                size_passed=size_passed,
                dpi_passed=dpi_passed,
                publication_ready=size_passed and dpi_passed,
            )
        )
    ready = sum(item.publication_ready for item in items)
    return PublicationRenderAuditReport(
        source_dir=str(source),
        total_images=len(items),
        publication_ready_images=ready,
        pass_rate=round(ready / len(items), 6) if items else 0.0,
        minimum_width=minimum_width,
        minimum_height=minimum_height,
        minimum_dpi=minimum_dpi,
        items=items,
    )


def write_publication_render_outputs(
    output_dir: str | Path,
    report: PublicationRenderAuditReport,
) -> None:
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    (output / "publication_render_audit.json").write_text(report.model_dump_json(indent=2), encoding="utf-8")
    with (output / "publication_render_audit.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(
            [
                "image_path",
                "width",
                "height",
                "dpi_x",
                "dpi_y",
                "size_passed",
                "dpi_passed",
                "publication_ready",
            ]
        )
        for item in report.items:
            writer.writerow(
                [
                    item.image_path,
                    item.width,
                    item.height,
                    item.dpi_x,
                    item.dpi_y,
                    item.size_passed,
                    item.dpi_passed,
                    item.publication_ready,
                ]
            )
    (output / "publication_render_audit.md").write_text(_summary(report), encoding="utf-8")


def _summary(report: PublicationRenderAuditReport) -> str:
    return "\n".join(
        [
            "# Publication Render Audit",
            "",
            f"- Source: `{report.source_dir}`",
            f"- Publication-ready PNGs: {report.publication_ready_images}/{report.total_images} ({report.pass_rate:.2%})",
            f"- Minimum canvas: {report.minimum_width} x {report.minimum_height}",
            f"- Minimum print resolution: {report.minimum_dpi:.0f} DPI",
            "",
        ]
    )
