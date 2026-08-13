"""Publication composition and caption export for showcase panels."""

from __future__ import annotations

import base64
import io
from pathlib import Path

from PIL import Image, ImageDraw

from roadscene_agent.paper_showcase.models import (
    CandidateEvaluation,
    MasterScenarioManifest,
    RenderedPanel,
    ShowcaseArtifacts,
)
from roadscene_agent.semantic_trajectory_generation.visualization.plot import publication_fonts

PANEL_TITLES = {
    "a": "Map & roles",
    "b": "Interaction structure",
    "c": "Primitive paths",
    "d": "Timed near-miss",
}


def _fit_image(image: Image.Image, size: tuple[int, int]) -> Image.Image:
    copy = image.copy()
    copy.thumbnail(size, Image.Resampling.LANCZOS)
    return copy


def _panel_data_uri(path: Path) -> str:
    data = path.read_bytes()
    return "data:image/png;base64," + base64.b64encode(data).decode("ascii")


def _horizontal_geometry() -> tuple[tuple[int, int], list[tuple[int, int, int, int]]]:
    canvas = (5400, 1450)
    outer = 36
    gutter = 24
    slot_width = (canvas[0] - outer * 2 - gutter * 3) // 4
    slots = [
        (outer + index * (slot_width + gutter), 76, slot_width, 1120)
        for index in range(4)
    ]
    return canvas, slots


def _grid_geometry() -> tuple[tuple[int, int], list[tuple[int, int, int, int]]]:
    canvas = (3600, 2400)
    return canvas, [
        (50, 86, 1725, 1040),
        (1825, 86, 1725, 1040),
        (50, 1260, 1725, 1040),
        (1825, 1260, 1725, 1040),
    ]


def _compose_png(
    panels: dict[str, RenderedPanel],
    manifest: MasterScenarioManifest,
    output_dir: Path,
    layout: str,
) -> Path:
    if layout not in {"horizontal", "grid"}:
        raise ValueError("layout must be 'horizontal' or 'grid'")
    canvas_size, slots = _horizontal_geometry() if layout == "horizontal" else _grid_geometry()
    image = Image.new("RGB", canvas_size, (255, 255, 255))
    draw = ImageDraw.Draw(image)
    fonts = publication_fonts()
    for index, panel_id in enumerate("abcd"):
        x, y, width, height = slots[index]
        with Image.open(panels[panel_id].image_path) as source:
            fitted = _fit_image(source.convert("RGB"), (width, height))
        paste_x = x + (width - fitted.width) // 2
        paste_y = y + (height - fitted.height) // 2
        image.paste(fitted, (paste_x, paste_y))
        draw.text((x + 8, 20 if layout == "horizontal" else y - 48), f"({panel_id})", fill=(20, 25, 30), font=fonts.title)
        title_box = draw.textbbox((0, 0), PANEL_TITLES[panel_id], font=fonts.body)
        draw.text(
            (x + width - (title_box[2] - title_box[0]) - 8, 27 if layout == "horizontal" else y - 42),
            PANEL_TITLES[panel_id],
            fill=(72, 82, 92),
            font=fonts.body,
        )
        draw.rounded_rectangle((x, y, x + width, y + height), radius=4, outline=(205, 211, 217), width=2)

    metrics = manifest.selected_metrics
    footer = (
        f"Selected legal near-miss | d_min={metrics.min_distance_m:.2f} m | "
        f"display TTC={metrics.display_ttc_s:.2f} s | collision=false | same frozen MasterScenario"
    )
    footer_box = draw.textbbox((0, 0), footer, font=fonts.metric)
    draw.text(
        ((canvas_size[0] - (footer_box[2] - footer_box[0])) // 2, canvas_size[1] - 68),
        footer,
        fill=(45, 54, 63),
        font=fonts.metric,
    )
    target = output_dir / "showcase_figure_300dpi.png"
    image.save(target, dpi=(300, 300), optimize=True)
    return target


def _compose_svg(
    panels: dict[str, RenderedPanel],
    manifest: MasterScenarioManifest,
    output_dir: Path,
    layout: str,
) -> Path:
    canvas_size, slots = _horizontal_geometry() if layout == "horizontal" else _grid_geometry()
    elements = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{canvas_size[0]}" height="{canvas_size[1]}" viewBox="0 0 {canvas_size[0]} {canvas_size[1]}">',
        '<rect width="100%" height="100%" fill="white"/>',
    ]
    for index, panel_id in enumerate("abcd"):
        x, y, width, height = slots[index]
        href = _panel_data_uri(panels[panel_id].image_path)
        label_y = 46 if layout == "horizontal" else y - 26
        elements.extend(
            [
                f'<text x="{x + 8}" y="{label_y}" font-family="Arial" font-size="34" font-weight="700" fill="#151a1f">({panel_id})</text>',
                f'<text x="{x + width - 12}" y="{label_y}" text-anchor="end" font-family="Arial" font-size="24" fill="#4c5863">{PANEL_TITLES[panel_id]}</text>',
                f'<image x="{x}" y="{y}" width="{width}" height="{height}" preserveAspectRatio="xMidYMid meet" href="{href}"/>',
                f'<rect x="{x}" y="{y}" width="{width}" height="{height}" rx="4" fill="none" stroke="#cdd3d9" stroke-width="2"/>',
            ]
        )
    metrics = manifest.selected_metrics
    footer = (
        f"Selected legal near-miss | d_min={metrics.min_distance_m:.2f} m | "
        f"display TTC={metrics.display_ttc_s:.2f} s | collision=false | same frozen MasterScenario"
    )
    elements.append(
        f'<text x="{canvas_size[0] / 2:.0f}" y="{canvas_size[1] - 34}" text-anchor="middle" font-family="Arial" font-size="25" font-weight="700" fill="#2d363f">{footer}</text>'
    )
    elements.append("</svg>")
    target = output_dir / "showcase_figure.svg"
    target.write_text("\n".join(elements), encoding="utf-8")
    return target


def _create_contact_sheet(
    evaluations: list[CandidateEvaluation],
    output_dir: Path,
) -> Path:
    passing = sorted(
        (item for item in evaluations if item.gate.passed),
        key=lambda item: item.score.total,
        reverse=True,
    )[:8]
    tile_size = (760, 560)
    sheet = Image.new("RGB", (tile_size[0] * 4, tile_size[1] * 2), (245, 247, 249))
    draw = ImageDraw.Draw(sheet)
    fonts = publication_fonts()
    for index in range(8):
        x = (index % 4) * tile_size[0]
        y = (index // 4) * tile_size[1]
        if index >= len(passing):
            draw.text((x + 30, y + 40), "No additional passing candidate", fill=(100, 108, 116), font=fonts.body)
            continue
        evaluation = passing[index]
        preview = Path(evaluation.output_dir) / "visualization.png"
        if preview.exists():
            with Image.open(preview) as source:
                fitted = _fit_image(source.convert("RGB"), (720, 470))
            sheet.paste(fitted, (x + 20, y + 52))
        title = (
            f"{evaluation.parameters.candidate_id} | score {evaluation.score.total:.1f} | "
            f"d {evaluation.metrics.min_distance_m:.2f} m | TTC {evaluation.metrics.display_ttc_s:.2f} s"
        )
        draw.text((x + 20, y + 18), title, fill=(30, 37, 44), font=fonts.small)
        draw.rectangle((x + 8, y + 8, x + tile_size[0] - 8, y + tile_size[1] - 8), outline=(190, 197, 204), width=2)
    target = output_dir / "candidate_contact_sheet.png"
    sheet.save(target, dpi=(200, 200), optimize=True)
    return target


def _write_caption(manifest: MasterScenarioManifest, output_dir: Path) -> Path:
    metrics = manifest.selected_metrics
    caption = f"""**中文图注。** 同一四岔路口近失场景的逐层生成结果。(a) 固定地图、车辆初始状态与角色；(b) 在相同场景上加入核心危险交互边与背景场景片段；(c) 加入由运动原语生成的空间路径和交互锚点；(d) 经交互感知时序校准后的近失结果。核心车辆沿合法方向行驶，在不发生碰撞的条件下达到最小中心距离 {metrics.min_distance_m:.2f} m 和展示时刻 TTC {metrics.display_ttc_s:.2f} s。该图为按照预定义合法性、风险和可读性标准筛选的定性案例，定量结论来自独立的固定基准实验。

**English caption.** Progressive generation of the same near-miss scenario at a four-way intersection. (a) The fixed map, initial actor states, and semantic roles. (b) The core dangerous interaction edge and background scene fragments overlaid on the same scene. (c) Spatial paths and the interaction anchor generated by motion primitives. (d) The temporally calibrated near miss. Both core actors follow legal route directions and reach a minimum center distance of {metrics.min_distance_m:.2f} m with a displayed TTC of {metrics.display_ttc_s:.2f} s without collision. This is a selected qualitative example under predefined legality, risk, and readability criteria; quantitative claims are reported using the separate frozen benchmark.
"""
    target = output_dir / "showcase_caption_zh_en.md"
    target.write_text(caption, encoding="utf-8")
    return target


def compose_showcase_figure(
    panels: dict[str, RenderedPanel],
    manifest: MasterScenarioManifest,
    evaluations: list[CandidateEvaluation],
    output_dir: Path,
    layout: str = "horizontal",
) -> ShowcaseArtifacts:
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    if set(panels) != set("abcd"):
        raise ValueError("Exactly panels a, b, c, and d are required.")
    camera_hashes = {panel.camera_hash for panel in panels.values()}
    master_hashes = {panel.master_hash for panel in panels.values()}
    if len(camera_hashes) != 1 or len(master_hashes) != 1:
        raise ValueError("All panels must share camera and master hashes.")

    png_path = _compose_png(panels, manifest, output_dir, layout)
    svg_path = _compose_svg(panels, manifest, output_dir, layout)
    _create_contact_sheet(evaluations, output_dir)
    caption_path = _write_caption(manifest, output_dir)
    return ShowcaseArtifacts(
        output_dir=str(output_dir),
        manifest_path=str(output_dir / "master_scenario_manifest.json"),
        selection_report_path=str(output_dir / "showcase_selection_report.json"),
        panel_paths={key: str(value.image_path) for key, value in panels.items()},
        figure_svg_path=str(svg_path),
        figure_png_path=str(png_path),
        caption_path=str(caption_path),
    )
