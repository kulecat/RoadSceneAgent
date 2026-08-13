"""Native-SVG rendering for the selected paper showcase scenario."""

from __future__ import annotations

import argparse
import hashlib
import html
import json
import math
import shutil
import subprocess
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from PIL import Image
from shapely.geometry import Polygon

from roadscene_agent.paper_showcase.models import MasterScenarioManifest
from roadscene_agent.paper_showcase.pipeline import verify_master_hashes
from roadscene_agent.road_rag.schemas import MapInfo
from roadscene_agent.semantic_trajectory_generation.schemas import (
    AnchorPlan,
    TimedTrajectory,
    XYPath,
)
from roadscene_agent.semantic_trajectory_generation.visualization.plot import (
    lane_direction_arrow_lanes,
    lane_render_paths,
    road_surface_render_polygons,
)


PANEL_TITLES_V2 = {
    "a": "Map grounding",
    "b": "Interaction planning",
    "c": "Primitive paths",
    "d": "Timed near-miss validation",
}

COLORS = {
    "ego": "#1677B8",
    "risk": "#D4472E",
    "background": "#4E8B69",
    "interaction": "#F59E0B",
    "danger": "#B4233D",
    "road": "#4B5563",
    "lane": "#AAB3BC",
    "text": "#17212B",
    "muted": "#5D6975",
}

CANVAS_SIZE = (4200, 2640)
HORIZONTAL_CANVAS_SIZE = (7200, 1800)
RISK_POSE_GLYPH_SCALE = 0.40
V3_RISK_POSE_SCALE = 0.50
PANEL_SLOTS = {
    "a": (35, 35, 2045, 1245),
    "b": (2120, 35, 2045, 1245),
    "c": (35, 1355, 2045, 1245),
    "d": (2120, 1355, 2045, 1245),
}
HORIZONTAL_PANEL_SLOTS = {
    "a": (40, 40, 1740, 1720),
    "b": (1820, 40, 1740, 1720),
    "c": (3600, 40, 1740, 1720),
    "d": (5380, 40, 1780, 1720),
}


def publication_panel_layers() -> dict[str, set[str]]:
    return {
        "a": {"map", "roles", "prompt", "conflict_region"},
        "b": {"map", "roles", "interaction_graph", "interaction_anchor"},
        "c": {"map", "roles", "scene_fragment", "spatial_paths", "interaction_anchor"},
        "d": {"map", "spatial_paths", "timed_risk", "interaction_anchor", "validation"},
    }


def interaction_graph_spec() -> dict[str, list[tuple[str, str]]]:
    return {"dangerous_edges": [("ego", "npc_attack")], "background_edges": []}


@dataclass(frozen=True)
class PublicationScene:
    manifest_path: Path
    master_dir: Path
    manifest: MasterScenarioManifest
    map_info: MapInfo
    xy_path: XYPath
    timed: TimedTrajectory
    anchors: AnchorPlan
    composer_report: dict
    primitive_plan: dict
    hash_mismatches: list[str]


@dataclass(frozen=True)
class PanelTransform:
    plot_x: float
    plot_y: float
    plot_width: float
    plot_height: float
    min_x: float
    min_y: float
    max_x: float
    max_y: float
    scale: float
    offset_x: float
    offset_y: float

    def __call__(self, point: tuple[float, float]) -> tuple[float, float]:
        x, y = point
        return (
            self.offset_x + (x - self.min_x) * self.scale,
            self.offset_y + (self.max_y - y) * self.scale,
        )


def metric_lines(
    *, min_distance: float, arrival_delta: float, ttc: float
) -> list[str]:
    return [
        f"d_min(center) = {min_distance:.2f} m",
        f"Delta t_arrival = {arrival_delta:.2f} s",
        f"TTC* = {ttc:.2f} s",
        "collision = false",
        "Validation passed",
    ]


def zoom_camera_bounds(
    bounds: tuple[float, float, float, float], *, scale: float = 0.80
) -> tuple[float, float, float, float]:
    if not 0.0 < scale <= 1.0:
        raise ValueError("scale must be in (0, 1]")
    min_x, min_y, max_x, max_y = bounds
    center_x = (min_x + max_x) / 2.0
    center_y = (min_y + max_y) / 2.0
    half_width = (max_x - min_x) * scale / 2.0
    half_height = (max_y - min_y) * scale / 2.0
    return (
        center_x - half_width,
        center_y - half_height,
        center_x + half_width,
        center_y + half_height,
    )


def load_publication_scene(manifest_path: str | Path) -> PublicationScene:
    manifest_path = Path(manifest_path)
    manifest = MasterScenarioManifest.model_validate_json(
        manifest_path.read_text(encoding="utf-8")
    )
    master_dir = manifest_path.parent / "master"
    mismatches = verify_master_hashes(master_dir, manifest.shared_hashes)
    if mismatches:
        raise RuntimeError(f"Frozen MasterScenario artifacts changed: {mismatches}")
    return PublicationScene(
        manifest_path=manifest_path,
        master_dir=master_dir,
        manifest=manifest,
        map_info=MapInfo.model_validate_json(
            (master_dir / "map_info.json").read_text(encoding="utf-8")
        ),
        xy_path=XYPath.model_validate_json(
            (master_dir / "XYPath.json").read_text(encoding="utf-8")
        ),
        timed=TimedTrajectory.model_validate_json(
            (master_dir / "trajectory.json").read_text(encoding="utf-8")
        ),
        anchors=AnchorPlan.model_validate_json(
            (master_dir / "AnchorPlan.json").read_text(encoding="utf-8")
        ),
        composer_report=json.loads(
            (master_dir / "primitive_composer_report.json").read_text(encoding="utf-8")
        ),
        primitive_plan=json.loads(
            (master_dir / "primitive_composition_plan.json").read_text(encoding="utf-8")
        ),
        hash_mismatches=mismatches,
    )


def _actor_color(actor_id: str) -> str:
    if actor_id == "ego":
        return COLORS["ego"]
    if actor_id == "npc_attack":
        return COLORS["risk"]
    return COLORS["background"]


def _path(points: list[tuple[float, float]], transform: PanelTransform) -> str:
    if not points:
        return ""
    screen = [transform(point) for point in points]
    return "M " + " L ".join(f"{x:.2f} {y:.2f}" for x, y in screen)


def _polyline_sample(
    points: list[tuple[float, float]], fraction: float
) -> tuple[tuple[float, float], tuple[float, float]] | None:
    if len(points) < 2:
        return None
    lengths = [math.dist(first, second) for first, second in zip(points, points[1:])]
    total = sum(lengths)
    if total <= 1e-9:
        return None
    target = max(0.0, min(1.0, fraction)) * total
    travelled = 0.0
    for index, length in enumerate(lengths):
        if travelled + length >= target and length > 1e-9:
            ratio = (target - travelled) / length
            first, second = points[index], points[index + 1]
            position = (
                first[0] + (second[0] - first[0]) * ratio,
                first[1] + (second[1] - first[1]) * ratio,
            )
            direction = ((second[0] - first[0]) / length, (second[1] - first[1]) / length)
            return position, direction
        travelled += length
    return None


def _make_transform(
    slot: tuple[int, int, int, int], bounds: tuple[float, float, float, float]
) -> PanelTransform:
    slot_x, slot_y, slot_width, slot_height = slot
    plot_x = slot_x + 18
    plot_y = slot_y + 68
    plot_width = slot_width - 36
    plot_height = slot_height - 82
    min_x, min_y, max_x, max_y = bounds
    world_width = max_x - min_x
    world_height = max_y - min_y
    scale = min(plot_width / world_width, plot_height / world_height)
    rendered_width = world_width * scale
    rendered_height = world_height * scale
    offset_x = plot_x + (plot_width - rendered_width) / 2.0
    offset_y = plot_y + (plot_height - rendered_height) / 2.0
    return PanelTransform(
        plot_x,
        plot_y,
        plot_width,
        plot_height,
        min_x,
        min_y,
        max_x,
        max_y,
        scale,
        offset_x,
        offset_y,
    )


def v3_panel_transform(scene: PublicationScene, panel_id: str) -> PanelTransform:
    return _make_transform(PANEL_SLOTS[panel_id], scene.manifest.camera_bounds)


def _closed_svg_path(
    points: list[tuple[float, float]], transform: PanelTransform
) -> str:
    if len(points) < 3:
        return ""
    screen = [transform(point) for point in points]
    return "M " + " L ".join(f"{x:.2f} {y:.2f}" for x, y in screen) + " Z"


def build_v3_road_surface_svg(
    scene: PublicationScene,
    transform: PanelTransform,
    *,
    stroke_scale: float = 1.0,
) -> str:
    """Render the production road union and junction shape as native SVG."""

    elements: list[str] = []
    surface_polygons = road_surface_render_polygons(scene.map_info)
    for exterior, holes in surface_polygons:
        path_data = _closed_svg_path(exterior, transform)
        path_data += " " + " ".join(
            _closed_svg_path(hole, transform) for hole in holes if len(hole) >= 3
        )
        elements.append(
            f'<path data-layer="road-surface" d="{path_data.strip()}" fill="#F1F4F6" '
            f'fill-rule="evenodd" stroke="#4F5B66" stroke-width="{3.0 * stroke_scale:.2f}" '
            'stroke-linejoin="round"/>'
        )

    for render_path in lane_render_paths(scene.map_info):
        for boundary in (render_path.boundary_left, render_path.boundary_right):
            if len(boundary) >= 2:
                elements.append(
                    f'<path d="{_path(boundary, transform)}" fill="none" stroke="#66727D" '
                    f'stroke-width="{1.35 * stroke_scale:.2f}" stroke-linejoin="round" opacity="0.88"/>'
                )
        if len(render_path.centerline) >= 2:
            elements.append(
                f'<path d="{_path(render_path.centerline, transform)}" fill="none" stroke="#B8C0C7" '
                f'stroke-width="{1.15 * stroke_scale:.2f}" stroke-dasharray="8 9" opacity="0.82"/>'
            )

    for lane in lane_direction_arrow_lanes(scene.map_info):
        sample = _polyline_sample(lane.centerline, 0.56)
        if not sample:
            continue
        (x, y), (dx, dy) = sample
        start = transform((x - dx * 0.42, y - dy * 0.42))
        end = transform((x + dx * 0.72, y + dy * 0.72))
        elements.append(
            f'<line x1="{start[0]:.2f}" y1="{start[1]:.2f}" x2="{end[0]:.2f}" y2="{end[1]:.2f}" '
            f'stroke="#7D8790" stroke-width="{1.5 * stroke_scale:.2f}" '
            'marker-end="url(#arrow-gray)" opacity="0.82"/>'
        )
    return "".join(elements)


def _oriented_pose_polygon(point: Any, scale: float) -> Polygon:
    length = 3.2 * scale
    width = 1.35 * scale
    cosine, sine = math.cos(point.yaw), math.sin(point.yaw)
    corners = []
    for dx, dy in (
        (length / 2.0, width / 2.0),
        (length / 2.0, -width / 2.0),
        (-length / 2.0, -width / 2.0),
        (-length / 2.0, width / 2.0),
    ):
        corners.append(
            (
                point.x + dx * cosine - dy * sine,
                point.y + dx * sine + dy * cosine,
            )
        )
    return Polygon(corners)


def v3_pose_polygons(scene: PublicationScene) -> tuple[Polygon, Polygon]:
    closest_t = scene.manifest.selected_metrics.closest_time_s
    actors = {actor.actor_id: actor for actor in scene.timed.actors}
    ego = _nearest_point(actors["ego"], closest_t)
    risk = _nearest_point(actors["npc_attack"], closest_t)
    return (
        _oriented_pose_polygon(ego, V3_RISK_POSE_SCALE),
        _oriented_pose_polygon(risk, V3_RISK_POSE_SCALE),
    )


def v3_pose_clearance(scene: PublicationScene) -> float:
    ego, risk = v3_pose_polygons(scene)
    return float(ego.distance(risk))


def _defs() -> str:
    markers = []
    for name, color in (
        ("gray", "#727D87"),
        ("blue", COLORS["ego"]),
        ("red", COLORS["risk"]),
        ("green", COLORS["background"]),
        ("danger", COLORS["danger"]),
    ):
        markers.append(
            f'<marker id="arrow-{name}" markerWidth="9" markerHeight="9" refX="8" refY="4.5" '
            f'orient="auto" markerUnits="strokeWidth"><path d="M 0 0 L 9 4.5 L 0 9 z" fill="{color}"/></marker>'
        )
        markers.append(
            f'<marker id="arrow-small-{name}" markerWidth="6" markerHeight="6" refX="5.3" refY="3" '
            f'orient="auto" markerUnits="strokeWidth"><path d="M 0 0 L 6 3 L 0 6 z" fill="{color}"/></marker>'
        )
    return "<defs>" + "".join(markers) + "</defs>"


def _text(
    x: float,
    y: float,
    content: str,
    *,
    size: float,
    color: str = COLORS["text"],
    weight: str = "400",
    anchor: str = "start",
) -> str:
    return (
        f'<text x="{x:.2f}" y="{y:.2f}" font-family="Arial, sans-serif" font-size="{size:.1f}" '
        f'font-weight="{weight}" fill="{color}" text-anchor="{anchor}">{html.escape(content)}</text>'
    )


def _label(
    x: float,
    y: float,
    content: str,
    *,
    color: str,
    size: float = 25.0,
    dx: float = 12.0,
    dy: float = -12.0,
    weight: str = "600",
) -> str:
    box_x = x + dx
    box_y = y + dy - size
    width = max(72.0, len(content) * size * 0.55 + 24.0)
    height = size + 18.0
    return (
        f'<g><rect x="{box_x:.2f}" y="{box_y:.2f}" width="{width:.2f}" height="{height:.2f}" rx="7" '
        f'fill="white" fill-opacity="0.94" stroke="{color}" stroke-width="2"/>'
        f'{_text(box_x + 12, box_y + size + 1, content, size=size, weight=weight)}</g>'
    )


def _multiline_box(
    x: float,
    y: float,
    lines: list[str],
    *,
    width: float,
    border: str,
    title_color: str = COLORS["text"],
    font_size: float = 25.0,
) -> str:
    line_height = font_size * 1.35
    height = 24 + line_height * len(lines)
    text_lines = []
    for index, line in enumerate(lines):
        text_lines.append(
            _text(
                x + 18,
                y + 15 + line_height * (index + 0.78),
                line,
                size=font_size,
                color=title_color,
                weight="700" if index == 0 else "500",
            )
        )
    return (
        f'<g><rect x="{x:.2f}" y="{y:.2f}" width="{width:.2f}" height="{height:.2f}" rx="10" '
        f'fill="white" fill-opacity="0.95" stroke="{border}" stroke-width="2.5"/>'
        + "".join(text_lines)
        + "</g>"
    )


def _vehicle(point: Any, transform: PanelTransform, color: str, *, alpha: float = 1.0, scale: float = 1.0) -> str:
    x, y = transform((point.x, point.y))
    length = 3.2 * transform.scale * scale
    width = 1.35 * transform.scale * scale
    angle = -math.degrees(point.yaw)
    return (
        f'<g transform="translate({x:.2f} {y:.2f}) rotate({angle:.2f})" opacity="{alpha:.3f}">'
        f'<rect x="{-length / 2:.2f}" y="{-width / 2:.2f}" width="{length:.2f}" height="{width:.2f}" '
        f'rx="3" fill="{color}" stroke="white" stroke-width="2"/>'
        f'<line x1="0" y1="0" x2="{length * 0.42:.2f}" y2="0" stroke="white" stroke-width="2.2"/>'
        "</g>"
    )


def _draw_map(scene: PublicationScene, transform: PanelTransform) -> str:
    elements = []
    for lane in scene.map_info.lanes:
        for boundary in (lane.boundary_left, lane.boundary_right):
            if len(boundary) >= 2:
                elements.append(
                    f'<path d="{_path(boundary, transform)}" fill="none" stroke="{COLORS["road"]}" '
                    'stroke-width="2.1" stroke-linejoin="round" opacity="0.88"/>'
                )
        if len(lane.centerline) >= 2:
            elements.append(
                f'<path d="{_path(lane.centerline, transform)}" fill="none" stroke="{COLORS["lane"]}" '
                'stroke-width="1.5" stroke-dasharray="10 10" opacity="0.82"/>'
            )
            sample = _polyline_sample(lane.centerline, 0.56)
            if sample:
                (x, y), (dx, dy) = sample
                start = transform((x - dx * 0.65, y - dy * 0.65))
                end = transform((x + dx * 1.25, y + dy * 1.25))
                elements.append(
                    f'<line x1="{start[0]:.2f}" y1="{start[1]:.2f}" x2="{end[0]:.2f}" y2="{end[1]:.2f}" '
                    'stroke="#727D87" stroke-width="2" marker-end="url(#arrow-gray)" opacity="0.85"/>'
                )
    return "".join(elements)


def _conflict_region(scene: PublicationScene, transform: PanelTransform, *, label: bool = False) -> str:
    x, y = transform(scene.xy_path.interaction_point)
    radius = 3.2 * transform.scale
    result = (
        f'<circle cx="{x:.2f}" cy="{y:.2f}" r="{radius:.2f}" fill="{COLORS["interaction"]}" '
        f'fill-opacity="0.10" stroke="{COLORS["interaction"]}" stroke-width="2" stroke-opacity="0.55"/>'
    )
    if label:
        result += _text(x, y + radius + 28, "conflict region", size=23, color="#8A5800", anchor="middle")
    return result


def _anchor(scene: PublicationScene, transform: PanelTransform, *, label: bool = False) -> str:
    x, y = transform(scene.xy_path.interaction_point)
    points = []
    for index in range(10):
        radius = 18 if index % 2 == 0 else 8
        angle = -math.pi / 2 + index * math.pi / 5
        points.append((x + math.cos(angle) * radius, y + math.sin(angle) * radius))
    polygon = " ".join(f"{px:.2f},{py:.2f}" for px, py in points)
    result = f'<polygon points="{polygon}" fill="{COLORS["interaction"]}" stroke="white" stroke-width="2.5"/>'
    if label:
        result += _label(x, y, "anchor", color=COLORS["interaction"], size=23, dx=38, dy=76)
    return result


def _initial_actors(scene: PublicationScene, transform: PanelTransform, *, labels: bool = True) -> str:
    offsets = {
        "ego": (14, 42),
        "npc_attack": (14, -10),
        "npc_bg_1": (-80, -10),
        "npc_bg_2": (-60, -10),
        "npc_bg_3": (14, 42),
    }
    names = {"ego": "ego | left turn", "npc_attack": "risk | straight", "npc_bg_1": "bg1", "npc_bg_2": "bg2", "npc_bg_3": "bg3"}
    elements = []
    for actor in scene.timed.actors:
        point = actor.trajectory[0]
        color = _actor_color(actor.actor_id)
        elements.append(_vehicle(point, transform, color, scale=1.05 if actor.actor_id in {"ego", "npc_attack"} else 0.90))
        if labels:
            x, y = transform((point.x, point.y))
            dx, dy = offsets.get(actor.actor_id, (12, -8))
            elements.append(
                _label(
                    x,
                    y,
                    names.get(actor.actor_id, actor.actor_id),
                    color=color,
                    size=23 if actor.actor_id.startswith("npc_bg_") else 25,
                    dx=dx,
                    dy=dy,
                )
            )
    return "".join(elements)


def _route_markers(scene: PublicationScene, transform: PanelTransform) -> str:
    lanes = scene.map_info.lane_by_id()
    bindings = scene.composer_report["route_bindings"]
    elements = []
    for actor_id in ("ego", "npc_attack"):
        route = bindings[actor_id]
        start = lanes[route["lane_sequence"][0]].centerline[0]
        end = lanes[route["lane_sequence"][-1]].centerline[-1]
        color = _actor_color(actor_id)
        short = "ego" if actor_id == "ego" else "risk"
        for kind, point in (("in", start), ("out", end)):
            x, y = transform(point)
            elements.append(f'<circle cx="{x:.2f}" cy="{y:.2f}" r="7" fill="{color}" stroke="white" stroke-width="2"/>')
            if kind == "out":
                elements.append(_text(x + 12, y + 28, f"{short} out", size=23, color=color, weight="700"))
    return "".join(elements)


def _graph_inset(
    transform: PanelTransform,
    *,
    background_caption: str = "background actors (no invented edges)",
) -> str:
    width, height = 650, 285
    x = transform.plot_x + transform.plot_width - width - 24
    y = transform.plot_y + 18
    ego = (x + 145, y + 145)
    risk = (x + 505, y + 145)
    elements = [
        f'<rect x="{x}" y="{y}" width="{width}" height="{height}" rx="12" fill="white" fill-opacity="0.95" stroke="#AAB3BC" stroke-width="2.5"/>',
        _text(x + 18, y + 37, "InteractionGraph", size=28, weight="700"),
        f'<line x1="{ego[0] + 65}" y1="{ego[1]}" x2="{risk[0] - 65}" y2="{risk[1]}" stroke="{COLORS["danger"]}" stroke-width="4" marker-end="url(#arrow-danger)"/>',
        _text((ego[0] + risk[0]) / 2, ego[1] - 16, "dangerous", size=22, color=COLORS["danger"], weight="700", anchor="middle"),
    ]
    for px, color, line1, line2 in (
        (ego[0], COLORS["ego"], "ego", "left turn"),
        (risk[0], COLORS["risk"], "risk", "straight"),
    ):
        elements.append(f'<circle cx="{px}" cy="{ego[1]}" r="62" fill="{color}" stroke="white" stroke-width="3"/>')
        elements.append(_text(px, ego[1] - 5, line1, size=22, color="white", weight="700", anchor="middle"))
        elements.append(_text(px, ego[1] + 23, line2, size=20, color="white", weight="600", anchor="middle"))
    for index, px in enumerate((x + 250, x + 325, x + 400), start=1):
        elements.append(f'<circle cx="{px}" cy="{y + 239}" r="22" fill="{COLORS["background"]}" stroke="white" stroke-width="2"/>')
        elements.append(_text(px, y + 247, str(index), size=18, color="white", weight="700", anchor="middle"))
    elements.append(
        _text(
            x + 325,
            y + 277,
            background_caption,
            size=19,
            color=COLORS["muted"],
            anchor="middle",
        )
    )
    return "".join(elements)


def _spatial_paths(scene: PublicationScene, transform: PanelTransform, *, muted: bool = False) -> str:
    elements = []
    marker_names = {"ego": "blue", "npc_attack": "red"}
    for actor in scene.xy_path.actors:
        points = [(point.x, point.y) for point in actor.points]
        color = _actor_color(actor.actor_id)
        core = actor.actor_id in {"ego", "npc_attack"}
        width = 8 if core and not muted else 5
        opacity = 0.92 if core and not muted else (0.48 if core else 0.54)
        path_data = _path(points, transform)
        elements.append(f'<path d="{path_data}" fill="none" stroke="white" stroke-width="{width + 6}" opacity="0.82" stroke-linejoin="round"/>')
        elements.append(f'<path d="{path_data}" fill="none" stroke="{color}" stroke-width="{width}" opacity="{opacity}" stroke-linejoin="round"/>')
        sample = _polyline_sample(points, 0.62)
        if sample:
            (px, py), (dx, dy) = sample
            start = transform((px - dx * 0.8, py - dy * 0.8))
            end = transform((px + dx * 1.1, py + dy * 1.1))
            marker = marker_names.get(actor.actor_id, "green")
            elements.append(f'<line x1="{start[0]:.2f}" y1="{start[1]:.2f}" x2="{end[0]:.2f}" y2="{end[1]:.2f}" stroke="{color}" stroke-width="{max(4, width - 1)}" marker-end="url(#arrow-{marker})" opacity="{opacity}"/>')
    return "".join(elements)


def _spatial_paths_v3(
    scene: PublicationScene,
    transform: PanelTransform,
    *,
    muted: bool = False,
    stroke_scale: float = 1.0,
) -> str:
    elements: list[str] = []
    marker_names = {"ego": "blue", "npc_attack": "red"}
    for actor in scene.xy_path.actors:
        points = [(point.x, point.y) for point in actor.points]
        color = _actor_color(actor.actor_id)
        core = actor.actor_id in {"ego", "npc_attack"}
        width = (5.2 if core else 3.2) * stroke_scale
        opacity = 0.92 if core and not muted else (0.52 if core else 0.44)
        path_data = _path(points, transform)
        elements.append(
            f'<path data-layer="v3-spatial-path" data-actor="{actor.actor_id}" d="{path_data}" '
            f'fill="none" stroke="white" stroke-width="{width + 3.0 * stroke_scale:.1f}" '
            'opacity="0.72" stroke-linejoin="round"/>'
        )
        elements.append(
            f'<path data-layer="v3-spatial-path" data-actor="{actor.actor_id}" d="{path_data}" '
            f'fill="none" stroke="{color}" stroke-width="{width:.1f}" opacity="{opacity:.2f}" stroke-linejoin="round"/>'
        )
        sample = _polyline_sample(points, 0.62)
        if sample:
            (px, py), (dx, dy) = sample
            start = transform((px - dx * 0.38, py - dy * 0.38))
            end = transform((px + dx * 0.55, py + dy * 0.55))
            marker = marker_names.get(actor.actor_id, "green")
            elements.append(
                f'<line data-layer="v3-path-arrow" x1="{start[0]:.2f}" y1="{start[1]:.2f}" '
                f'x2="{end[0]:.2f}" y2="{end[1]:.2f}" stroke="{color}" '
                f'stroke-width="{2.4 * stroke_scale:.2f}" '
                f'marker-end="url(#arrow-small-{marker})" opacity="{opacity:.2f}"/>'
            )
    return "".join(elements)


def _primitive_labels(scene: PublicationScene, transform: PanelTransform) -> str:
    actor_by_id = {actor.actor_id: actor for actor in scene.xy_path.actors}
    primitive_by_id = {
        actor["actor_id"]: actor["primitive_sequence"][0]["primitive"]
        for actor in scene.primitive_plan["actors"]
    }
    elements = []
    for actor_id, fraction, dx, dy in (("ego", 0.23, 14, -12), ("npc_attack", 0.23, 14, -12)):
        actor = actor_by_id[actor_id]
        index = round((len(actor.points) - 1) * fraction)
        point = actor.points[index]
        x, y = transform((point.x, point.y))
        elements.append(_label(x, y, primitive_by_id[actor_id], color=_actor_color(actor_id), size=25, dx=dx, dy=dy))
    elements.append(
        _multiline_box(
            transform.plot_x + 24,
            transform.plot_y + 18,
            ["Core fragment", "left-turn conflict"],
            width=360,
            border=COLORS["danger"],
            font_size=25,
        )
    )
    return "".join(elements)


def _nearest_point(actor: Any, target_t: float) -> Any:
    return min(actor.trajectory, key=lambda point: abs(point.t - target_t))


def _timed_risk(scene: PublicationScene, transform: PanelTransform) -> str:
    closest_t = scene.manifest.selected_metrics.closest_time_s
    actors = {actor.actor_id: actor for actor in scene.timed.actors}
    elements = []
    for actor in scene.timed.actors:
        history = [point for point in actor.trajectory if point.t <= closest_t]
        if len(history) >= 2:
            path_data = _path([(point.x, point.y) for point in history], transform)
            core = actor.actor_id in {"ego", "npc_attack"}
            elements.append(
                f'<path d="{path_data}" fill="none" stroke="{_actor_color(actor.actor_id)}" '
                f'stroke-width="{7 if core else 4}" opacity="{0.48 if core else 0.25}" stroke-linejoin="round"/>'
            )
        pose = _nearest_point(actor, closest_t)
        elements.append(
            _vehicle(
                pose,
                transform,
                _actor_color(actor.actor_id),
                alpha=1.0 if actor.actor_id in {"ego", "npc_attack"} else 0.68,
                scale=RISK_POSE_GLYPH_SCALE
                if actor.actor_id in {"ego", "npc_attack"}
                else 0.88,
            )
        )
    ego = _nearest_point(actors["ego"], closest_t)
    risk = _nearest_point(actors["npc_attack"], closest_t)
    first = transform((ego.x, ego.y))
    second = transform((risk.x, risk.y))
    elements.extend(
        [
            f'<line x1="{first[0]:.2f}" y1="{first[1]:.2f}" x2="{second[0]:.2f}" y2="{second[1]:.2f}" stroke="white" stroke-width="18" stroke-linecap="round"/>',
            f'<line x1="{first[0]:.2f}" y1="{first[1]:.2f}" x2="{second[0]:.2f}" y2="{second[1]:.2f}" stroke="{COLORS["danger"]}" stroke-width="9" stroke-linecap="round"/>',
        ]
    )
    midpoint = ((first[0] + second[0]) / 2, (first[1] + second[1]) / 2)
    elements.append(
        _label(
            midpoint[0],
            midpoint[1],
            "closest pair",
            color=COLORS["danger"],
            size=23,
            dx=42,
            dy=-34,
        )
    )
    metrics = scene.manifest.selected_metrics
    elements.append(
        _multiline_box(
            transform.plot_x + 24,
            transform.plot_y + 18,
            [
                "Risk moment",
                f"d_min(center) = {metrics.min_distance_m:.2f} m",
                f"Delta t_arrival = {metrics.arrival_delta_s:.2f} s",
                f"TTC* (risk moment) = {metrics.display_ttc_s:.2f} s",
                "collision = false",
                "Validation passed",
            ],
            width=505,
            border=COLORS["danger"],
            font_size=25,
        )
    )
    elements.append(_text(transform.plot_x + transform.plot_width - 12, transform.plot_y + transform.plot_height - 16, f"risk moment  t = {closest_t:.2f} s", size=23, color=COLORS["muted"], weight="700", anchor="end"))
    return "".join(elements)


def _timed_risk_v3(scene: PublicationScene, transform: PanelTransform) -> str:
    closest_t = scene.manifest.selected_metrics.closest_time_s
    actors = {actor.actor_id: actor for actor in scene.timed.actors}
    ego_pose = _nearest_point(actors["ego"], closest_t)
    risk_pose = _nearest_point(actors["npc_attack"], closest_t)
    elements: list[str] = []

    for actor_id in ("ego", "npc_attack"):
        actor = actors[actor_id]
        color = _actor_color(actor_id)
        for delta in (-1.0, 1.0):
            pose = _nearest_point(actor, closest_t + delta)
            elements.append(
                f'<g data-layer="ghost-pose" data-actor="{actor_id}" data-delta="{delta:+.1f}">'
                f'{_vehicle(pose, transform, color, alpha=0.22, scale=V3_RISK_POSE_SCALE)}</g>'
            )

    first = transform((ego_pose.x, ego_pose.y))
    second = transform((risk_pose.x, risk_pose.y))
    elements.extend(
        [
            f'<line data-layer="closest-connector" x1="{first[0]:.2f}" y1="{first[1]:.2f}" '
            f'x2="{second[0]:.2f}" y2="{second[1]:.2f}" stroke="white" stroke-width="14" stroke-linecap="round"/>',
            f'<line data-layer="closest-connector" x1="{first[0]:.2f}" y1="{first[1]:.2f}" '
            f'x2="{second[0]:.2f}" y2="{second[1]:.2f}" stroke="{COLORS["danger"]}" '
            'stroke-width="6" stroke-linecap="round"/>',
        ]
    )
    elements.append(
        f'<g data-layer="risk-pose" data-actor="ego">'
        f'{_vehicle(ego_pose, transform, COLORS["ego"], scale=V3_RISK_POSE_SCALE)}</g>'
    )
    elements.append(
        f'<g data-layer="risk-pose" data-actor="npc_attack">'
        f'{_vehicle(risk_pose, transform, COLORS["risk"], scale=V3_RISK_POSE_SCALE)}</g>'
    )

    for actor in scene.timed.actors:
        if actor.actor_id in {"ego", "npc_attack"}:
            continue
        pose = _nearest_point(actor, closest_t)
        elements.append(_vehicle(pose, transform, COLORS["background"], alpha=0.60, scale=0.72))

    midpoint = ((first[0] + second[0]) / 2.0, (first[1] + second[1]) / 2.0)
    elements.append(
        _label(
            midpoint[0],
            midpoint[1],
            "closest pair",
            color=COLORS["danger"],
            size=22,
            dx=36,
            dy=-30,
        )
    )
    metrics = scene.manifest.selected_metrics
    elements.append(
        _multiline_box(
            transform.plot_x + 24,
            transform.plot_y + 18,
            [
                "Risk moment",
                f"d_min(center) = {metrics.min_distance_m:.2f} m",
                f"Delta t_arrival = {metrics.arrival_delta_s:.2f} s",
                f"TTC* (risk moment) = {metrics.display_ttc_s:.2f} s",
                "collision = false",
                "Validation passed",
            ],
            width=505,
            border=COLORS["danger"],
            font_size=25,
        )
    )
    elements.append(
        _text(
            transform.plot_x + transform.plot_width - 12,
            transform.plot_y + transform.plot_height - 16,
            f"risk moment  t = {closest_t:.2f} s",
            size=23,
            color=COLORS["muted"],
            weight="700",
            anchor="end",
        )
    )
    return "".join(elements)


def _panel(scene: PublicationScene, panel_id: str) -> str:
    slot = PANEL_SLOTS[panel_id]
    transform = _make_transform(slot, scene.manifest.camera_bounds)
    x, y, _, _ = slot
    elements = [
        _text(x + 10, y + 45, f"({panel_id})  {PANEL_TITLES_V2[panel_id]}", size=38, weight="700"),
        _draw_map(scene, transform),
    ]
    if panel_id == "a":
        elements.extend(
            [
                _conflict_region(scene, transform, label=True),
                _initial_actors(scene, transform),
                _route_markers(scene, transform),
                _multiline_box(
                    transform.plot_x + 24,
                    transform.plot_y + 18,
                    ["Prompt / map constraint", "Four-way left-turn near-miss"],
                    width=455,
                    border="#8B98A5",
                    font_size=25,
                ),
            ]
        )
    elif panel_id == "b":
        elements.extend(
            [
                _conflict_region(scene, transform),
                _anchor(scene, transform),
                _initial_actors(scene, transform),
                _graph_inset(transform),
            ]
        )
    elif panel_id == "c":
        elements.extend(
            [
                _spatial_paths(scene, transform),
                _anchor(scene, transform, label=True),
                _initial_actors(scene, transform, labels=False),
                _primitive_labels(scene, transform),
            ]
        )
    elif panel_id == "d":
        elements.extend(
            [
                _spatial_paths(scene, transform, muted=True),
                _anchor(scene, transform),
                _timed_risk(scene, transform),
            ]
        )
    return "".join(elements)


def build_v3_panel_svg(scene: PublicationScene, panel_id: str) -> str:
    slot = PANEL_SLOTS[panel_id]
    transform = v3_panel_transform(scene, panel_id)
    x, y, _, _ = slot
    elements = [
        _text(
            x + 10,
            y + 45,
            f"({panel_id})  {PANEL_TITLES_V2[panel_id]}",
            size=38,
            weight="700",
        ),
        build_v3_road_surface_svg(scene, transform),
    ]
    if panel_id == "a":
        elements.extend(
            [
                _initial_actors(scene, transform),
                _route_markers(scene, transform),
                _multiline_box(
                    transform.plot_x + 24,
                    transform.plot_y + 18,
                    ["Prompt / map constraint", "Four-way left-turn near-miss"],
                    width=455,
                    border="#8B98A5",
                    font_size=25,
                ),
            ]
        )
    elif panel_id == "b":
        elements.extend(
            [
                _anchor(scene, transform),
                _initial_actors(scene, transform),
                _graph_inset(
                    transform,
                    background_caption="background: independent safe fragments",
                ),
            ]
        )
    elif panel_id == "c":
        elements.extend(
            [
                _spatial_paths_v3(scene, transform),
                _anchor(scene, transform, label=True),
                _initial_actors(scene, transform, labels=False),
                _primitive_labels(scene, transform),
            ]
        )
    elif panel_id == "d":
        elements.extend(
            [
                _spatial_paths_v3(scene, transform, muted=True),
                _anchor(scene, transform),
                _timed_risk_v3(scene, transform),
            ]
        )
    return "".join(elements)


def build_v3_svg(scene: PublicationScene) -> str:
    width, height = CANVAS_SIZE
    return "\n".join(
        [
            f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
            _defs(),
            f'<rect width="{width}" height="{height}" fill="white"/>',
            *[build_v3_panel_svg(scene, panel_id) for panel_id in "abcd"],
            "</svg>",
        ]
    )


def horizontal_layout_geometry(panel_id: str) -> dict[str, float]:
    slot_x, slot_y, slot_width, slot_height = HORIZONTAL_PANEL_SLOTS[panel_id]
    return {
        "title_bottom": slot_y + 86,
        "annotation_top": slot_y + 100,
        "annotation_bottom": slot_y + 430,
        "map_top": slot_y + 460,
        "map_bottom": slot_y + slot_height - 20,
        "panel_x": slot_x,
        "panel_width": slot_width,
    }


def horizontal_panel_transform(scene: PublicationScene, panel_id: str) -> PanelTransform:
    slot_x, slot_y, slot_width, slot_height = HORIZONTAL_PANEL_SLOTS[panel_id]
    plot_slot = (slot_x + 4, slot_y + 392, slot_width - 8, slot_height - 398)
    return _make_transform(plot_slot, scene.manifest.camera_bounds)


def _horizontal_initial_actors(
    scene: PublicationScene,
    transform: PanelTransform,
    *,
    labels: set[str] | None = None,
) -> str:
    labels = labels if labels is not None else {actor.actor_id for actor in scene.timed.actors}
    offsets = {
        "ego": (16, 70),
        "npc_attack": (92, -10),
        "npc_bg_1": (-110, -10),
        "npc_bg_2": (-98, -10),
        "npc_bg_3": (18, 70),
    }
    names = {
        "ego": "ego | left turn",
        "npc_attack": "risk | straight",
        "npc_bg_1": "background x3",
        "npc_bg_2": "bg2",
        "npc_bg_3": "bg3",
    }
    elements: list[str] = []
    for actor in scene.timed.actors:
        point = actor.trajectory[0]
        color = _actor_color(actor.actor_id)
        core = actor.actor_id in {"ego", "npc_attack"}
        elements.append(_vehicle(point, transform, color, scale=1.08 if core else 0.86))
        if actor.actor_id in labels:
            x, y = transform((point.x, point.y))
            dx, dy = offsets[actor.actor_id]
            elements.append(
                _label(
                    x,
                    y,
                    names[actor.actor_id],
                    color=color,
                    size=44 if core else 40,
                    dx=dx,
                    dy=dy,
                )
            )
    return "".join(elements)


def _horizontal_route_markers(scene: PublicationScene, transform: PanelTransform) -> str:
    lanes = scene.map_info.lane_by_id()
    bindings = scene.composer_report["route_bindings"]
    elements: list[str] = []
    for actor_id in ("ego", "npc_attack"):
        route = bindings[actor_id]
        end = lanes[route["lane_sequence"][-1]].centerline[-1]
        color = _actor_color(actor_id)
        x, y = transform(end)
        short = "ego out" if actor_id == "ego" else "risk out"
        elements.append(
            f'<circle cx="{x:.2f}" cy="{y:.2f}" r="10" fill="{color}" '
            'stroke="white" stroke-width="3"/>'
        )
        elements.append(_text(x + 18, y + 44, short, size=39, color=color, weight="700"))
    return "".join(elements)


def _horizontal_graph_inset(
    transform: PanelTransform,
    *,
    origin: tuple[float, float] | None = None,
) -> str:
    width, height = 760, 330
    if origin is None:
        x = transform.plot_x + transform.plot_width - width - 10
        y = transform.plot_y + 12
    else:
        x, y = origin
    ego = (x + 165, y + 162)
    risk = (x + 595, y + 162)
    elements = [
        f'<rect x="{x:.2f}" y="{y:.2f}" width="{width}" height="{height}" rx="14" '
        'fill="white" fill-opacity="0.96" stroke="#9BA7B2" stroke-width="4"/>',
        _text(x + 22, y + 54, "InteractionGraph", size=46, weight="700"),
        f'<line x1="{ego[0] + 68}" y1="{ego[1]}" x2="{risk[0] - 68}" y2="{risk[1]}" '
        f'stroke="{COLORS["danger"]}" stroke-width="7" marker-end="url(#arrow-danger)"/>',
        _text((ego[0] + risk[0]) / 2, ego[1] - 24, "dangerous", size=38, color=COLORS["danger"], weight="700", anchor="middle"),
        f'<circle cx="{ego[0]}" cy="{ego[1]}" r="68" fill="{COLORS["ego"]}"/>',
        f'<circle cx="{risk[0]}" cy="{risk[1]}" r="68" fill="{COLORS["risk"]}"/>',
        _text(ego[0], ego[1] - 4, "ego", size=38, color="white", weight="700", anchor="middle"),
        _text(ego[0], ego[1] + 38, "left turn", size=32, color="white", weight="700", anchor="middle"),
        _text(risk[0], risk[1] - 4, "risk", size=38, color="white", weight="700", anchor="middle"),
        _text(risk[0], risk[1] + 38, "straight", size=32, color="white", weight="700", anchor="middle"),
        _text(x + width / 2, y + height - 22, "background: independent safe fragments", size=31, color=COLORS["muted"], anchor="middle"),
    ]
    return "".join(elements)


def _horizontal_primitive_labels(
    scene: PublicationScene,
    transform: PanelTransform,
    *,
    box_origin: tuple[float, float] | None = None,
) -> str:
    actor_by_id = {actor.actor_id: actor for actor in scene.xy_path.actors}
    primitive_by_id = {
        actor["actor_id"]: actor["primitive_sequence"][0]["primitive"]
        for actor in scene.primitive_plan["actors"]
    }
    box_x, box_y = box_origin or (transform.plot_x + 12, transform.plot_y + 12)
    elements = [
        _multiline_box(
            box_x,
            box_y,
            ["Core SceneFragment", "left-turn conflict"],
            width=610,
            border=COLORS["danger"],
            font_size=45,
        )
    ]
    for actor_id, fraction, dx, dy in (
        ("ego", 0.28, 22, -18),
        ("npc_attack", 0.24, 22, -18),
    ):
        actor = actor_by_id[actor_id]
        point = actor.points[round((len(actor.points) - 1) * fraction)]
        x, y = transform((point.x, point.y))
        elements.append(
            _label(
                x,
                y,
                primitive_by_id[actor_id],
                color=_actor_color(actor_id),
                size=45,
                dx=dx,
                dy=dy,
            )
        )
    return "".join(elements)


def _horizontal_timed_risk(
    scene: PublicationScene,
    transform: PanelTransform,
    *,
    box_origin: tuple[float, float] | None = None,
) -> str:
    closest_t = scene.manifest.selected_metrics.closest_time_s
    actors = {actor.actor_id: actor for actor in scene.timed.actors}
    ego_pose = _nearest_point(actors["ego"], closest_t)
    risk_pose = _nearest_point(actors["npc_attack"], closest_t)
    elements: list[str] = []
    for actor_id in ("ego", "npc_attack"):
        actor = actors[actor_id]
        color = _actor_color(actor_id)
        for delta in (-1.0, 1.0):
            pose = _nearest_point(actor, closest_t + delta)
            elements.append(
                f'<g data-layer="ghost-pose" data-actor="{actor_id}" data-delta="{delta:+.1f}">'
                f'{_vehicle(pose, transform, color, alpha=0.23, scale=V3_RISK_POSE_SCALE)}</g>'
            )
    first = transform((ego_pose.x, ego_pose.y))
    second = transform((risk_pose.x, risk_pose.y))
    elements.extend(
        [
            f'<line data-layer="closest-connector" x1="{first[0]:.2f}" y1="{first[1]:.2f}" '
            f'x2="{second[0]:.2f}" y2="{second[1]:.2f}" stroke="white" stroke-width="22" stroke-linecap="round"/>',
            f'<line data-layer="closest-connector" x1="{first[0]:.2f}" y1="{first[1]:.2f}" '
            f'x2="{second[0]:.2f}" y2="{second[1]:.2f}" stroke="{COLORS["danger"]}" '
            'stroke-width="10" stroke-linecap="round"/>',
            f'<g data-layer="risk-pose" data-actor="ego">{_vehicle(ego_pose, transform, COLORS["ego"], scale=V3_RISK_POSE_SCALE)}</g>',
            f'<g data-layer="risk-pose" data-actor="npc_attack">{_vehicle(risk_pose, transform, COLORS["risk"], scale=V3_RISK_POSE_SCALE)}</g>',
        ]
    )
    for actor in scene.timed.actors:
        if actor.actor_id in {"ego", "npc_attack"}:
            continue
        pose = _nearest_point(actor, closest_t)
        elements.append(_vehicle(pose, transform, COLORS["background"], alpha=0.62, scale=0.72))
    midpoint = ((first[0] + second[0]) / 2.0, (first[1] + second[1]) / 2.0)
    elements.append(
        _label(midpoint[0], midpoint[1], "closest pair", color=COLORS["danger"], size=42, dx=40, dy=-34)
    )
    metrics = scene.manifest.selected_metrics
    box_x, box_y = box_origin or (transform.plot_x + 12, transform.plot_y + 12)
    elements.append(
        _multiline_box(
            box_x,
            box_y,
            [
                "Validated risk moment",
                f"d_min = {metrics.min_distance_m:.2f} m",
                f"Delta t = {metrics.arrival_delta_s:.2f} s",
                f"TTC* = {metrics.display_ttc_s:.2f} s",
                "collision = false",
            ],
            width=720,
            border=COLORS["danger"],
            font_size=43,
        )
    )
    elements.append(
        _text(
            transform.plot_x + transform.plot_width - 12,
            transform.plot_y + transform.plot_height - 12,
            f"t = {closest_t:.2f} s",
            size=38,
            color=COLORS["muted"],
            weight="700",
            anchor="end",
        )
    )
    return "".join(elements)


def build_horizontal_panel_svg(scene: PublicationScene, panel_id: str) -> str:
    slot = HORIZONTAL_PANEL_SLOTS[panel_id]
    transform = horizontal_panel_transform(scene, panel_id)
    x, y, width, _ = slot
    geometry = horizontal_layout_geometry(panel_id)
    map_elements = [build_v3_road_surface_svg(scene, transform, stroke_scale=1.75)]
    annotation_elements: list[str] = []
    if panel_id == "a":
        map_elements.extend(
            [
                _horizontal_initial_actors(
                    scene,
                    transform,
                    labels={"ego", "npc_attack", "npc_bg_1"},
                ),
                _horizontal_route_markers(scene, transform),
            ]
        )
        annotation_elements.append(
            _multiline_box(
                x + 24,
                geometry["annotation_top"] + 10,
                ["Prompt", "Four-way intersection", "left-turn near-miss"],
                width=555,
                border="#7B8794",
                font_size=41,
            )
        )
    elif panel_id == "b":
        map_elements.extend(
            [
                _anchor(scene, transform),
                _horizontal_initial_actors(scene, transform, labels=set()),
            ]
        )
        annotation_elements.append(
            _horizontal_graph_inset(
                transform,
                origin=(x + (width - 760) / 2.0, geometry["annotation_top"]),
            )
        )
    elif panel_id == "c":
        anchor_x, anchor_y = transform(scene.xy_path.interaction_point)
        map_elements.extend(
            [
                _spatial_paths_v3(scene, transform, stroke_scale=1.55),
                _anchor(scene, transform),
                _horizontal_initial_actors(scene, transform, labels=set()),
                _label(anchor_x, anchor_y, "anchor", color=COLORS["interaction"], size=40, dx=42, dy=76),
            ]
        )
        annotation_elements.append(
            _horizontal_primitive_labels(
                scene,
                transform,
                box_origin=(x + 24, geometry["annotation_top"] + 10),
            )
        )
    elif panel_id == "d":
        map_elements.extend(
            [
                _spatial_paths_v3(scene, transform, muted=True, stroke_scale=1.45),
                _anchor(scene, transform),
            ]
        )
        annotation_elements.append(
            _horizontal_timed_risk(
                scene,
                transform,
                box_origin=(x + 24, geometry["annotation_top"] + 5),
            )
        )
    elements = [
        _text(x + 18, y + 76, f"({panel_id}) {PANEL_TITLES_V2[panel_id]}", size=78, weight="700"),
        (
            f'<rect data-layer="annotation-band" x="{x + 12:.2f}" '
            f'y="{geometry["annotation_top"]:.2f}" width="{width - 24:.2f}" '
            f'height="{geometry["annotation_bottom"] - geometry["annotation_top"]:.2f}" '
            'rx="14" fill="#FAFBFC"/>'
        ),
        '<g data-layer="map-content">' + "".join(map_elements) + "</g>",
        '<g data-layer="annotation-content">' + "".join(annotation_elements) + "</g>",
    ]
    return f'<g data-panel="{panel_id}">' + "".join(elements) + "</g>"


def build_horizontal_svg(scene: PublicationScene) -> str:
    width, height = HORIZONTAL_CANVAS_SIZE
    return "\n".join(
        [
            f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
            _defs(),
            f'<rect width="{width}" height="{height}" fill="white"/>',
            *[build_horizontal_panel_svg(scene, panel_id) for panel_id in "abcd"],
            "</svg>",
        ]
    )


def _build_svg(scene: PublicationScene) -> str:
    width, height = CANVAS_SIZE
    return "\n".join(
        [
            f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
            _defs(),
            f'<rect width="{width}" height="{height}" fill="white"/>',
            *[_panel(scene, panel_id) for panel_id in "abcd"],
            "</svg>",
        ]
    )


def _edge_executable() -> Path:
    candidates = [
        Path(r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe"),
        Path(r"C:\Program Files\Microsoft\Edge\Application\msedge.exe"),
    ]
    for candidate in candidates:
        if candidate.exists():
            return candidate
    raise RuntimeError("Microsoft Edge is required to rasterize the native SVG and export PDF.")


def _wait_for_file(path: Path, timeout_s: float = 20.0) -> None:
    deadline = time.monotonic() + timeout_s
    last_size = -1
    stable_checks = 0
    while time.monotonic() < deadline:
        if path.exists() and path.stat().st_size > 0:
            size = path.stat().st_size
            stable_checks = stable_checks + 1 if size == last_size else 0
            if stable_checks >= 2:
                return
            last_size = size
        time.sleep(0.2)
    raise RuntimeError(f"Timed out waiting for renderer output: {path}")


def _run_edge(args: list[str], expected: Path) -> None:
    if expected.exists():
        expected.unlink()
    subprocess.run(args, check=False, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    _wait_for_file(expected)


def _render_svg_outputs(
    svg_path: Path,
    png_path: Path,
    pdf_path: Path,
    *,
    canvas_size: tuple[int, int] = CANVAS_SIZE,
) -> None:
    edge = _edge_executable()
    output_dir = svg_path.parent
    uri = svg_path.resolve().as_uri()
    png_profile = output_dir / ".edge_profile_png"
    pdf_profile = output_dir / ".edge_profile_pdf"
    _run_edge(
        [
            str(edge),
            "--headless=new",
            "--disable-gpu",
            "--hide-scrollbars",
            "--force-device-scale-factor=1",
            f"--window-size={canvas_size[0]},{canvas_size[1]}",
            f"--screenshot={png_path.resolve()}",
            f"--user-data-dir={png_profile.resolve()}",
            uri,
        ],
        png_path,
    )
    html_path = output_dir / ".showcase_print.html"
    svg_markup = svg_path.read_text(encoding="utf-8")
    page_width_in = canvas_size[0] / 300.0
    page_height_in = canvas_size[1] / 300.0
    html_path.write_text(
        "<!doctype html><html><head><style>"
        f"@page{{size:{page_width_in:.4f}in {page_height_in:.4f}in;margin:0}}"
        f"html,body{{margin:0;width:{page_width_in:.4f}in;height:{page_height_in:.4f}in;overflow:hidden}}"
        f"svg{{display:block;width:{page_width_in:.4f}in;height:{page_height_in:.4f}in}}"
        "</style></head><body>" + svg_markup + "</body></html>",
        encoding="utf-8",
    )
    _run_edge(
        [
            str(edge),
            "--headless=new",
            "--disable-gpu",
            "--no-pdf-header-footer",
            f"--print-to-pdf={pdf_path.resolve()}",
            f"--user-data-dir={pdf_profile.resolve()}",
            html_path.resolve().as_uri(),
        ],
        pdf_path,
    )
    with Image.open(png_path) as image:
        if image.size != canvas_size:
            image = image.resize(canvas_size, Image.Resampling.LANCZOS)
        image.save(png_path, dpi=(300, 300), optimize=True)
    for temporary in (html_path, png_profile, pdf_profile):
        if temporary.is_dir():
            shutil.rmtree(temporary, ignore_errors=True)
        elif temporary.exists():
            temporary.unlink()


def _write_panel_pngs(combined_png: Path, output_dir: Path) -> dict[str, str]:
    results = {}
    with Image.open(combined_png) as image:
        for panel_id, (x, y, width, height) in PANEL_SLOTS.items():
            panel = image.crop((x, y, x + width, y + height))
            path = output_dir / f"showcase_panel_{panel_id}.png"
            panel.save(path, dpi=(300, 300), optimize=True)
            results[panel_id] = str(path)
    return results


def _write_caption(scene: PublicationScene, output_dir: Path) -> Path:
    metrics = scene.manifest.selected_metrics
    caption = f"""**中文图注。** RoadSceneAgent在同一冻结四岔路口近失场景上的逐层生成结果。(a) 自然语言约束被映射到道路结构、合法入口/出口和车辆角色；(b) ActorRolePlan与InteractionGraph确定左转主车和直行风险车之间的危险关系，背景车辆仅作为非核心节点；(c) 核心SceneFragment编排`turn_left`与`fast_approach`等运动原语生成空间路径；(d) 交互感知时序校准后，在高亮风险时刻达到最小中心距离{metrics.min_distance_m:.2f} m、到达时间差{metrics.arrival_delta_s:.2f} s及TTC*={metrics.display_ttc_s:.2f} s，且未触发当前项目的碰撞判据。TTC*表示高亮风险时刻基于相对运动投影计算的展示TTC。本图为从固定候选集中按合法性、风险和可读性约束筛选的定性案例，四个子图共享完全相同的地图、初始状态、路径和时序。

**English caption.** Progressive generation of the same frozen near-miss scenario at a four-way intersection. (a) The language constraint is grounded to the road structure, legal entries/exits, and actor roles. (b) ActorRolePlan and InteractionGraph identify the dangerous relation between the left-turning ego vehicle and the straight-moving risk actor; background vehicles remain non-core nodes. (c) The core SceneFragment composes motion primitives, including `turn_left` and `fast_approach`, into spatial paths. (d) After interaction-aware timing calibration, the highlighted risk moment reaches a minimum center distance of {metrics.min_distance_m:.2f} m, an arrival-time difference of {metrics.arrival_delta_s:.2f} s, and TTC*={metrics.display_ttc_s:.2f} s without triggering the current project collision criterion. TTC* denotes the displayed relative-motion-projection TTC at the highlighted risk moment. All four panels share exactly the same map, initial states, spatial paths, and timing.
"""
    path = output_dir / "showcase_caption_zh_en.md"
    path.write_text(caption, encoding="utf-8")
    return path


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def render_publication_figure(
    manifest_path: str | Path, output_dir: str | Path
) -> dict[str, Any]:
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    scene = load_publication_scene(manifest_path)
    svg_path = output_dir / "showcase_figure.svg"
    png_path = output_dir / "showcase_figure_300dpi.png"
    pdf_path = output_dir / "showcase_figure.pdf"
    svg_path.write_text(_build_svg(scene), encoding="utf-8")
    _render_svg_outputs(svg_path, png_path, pdf_path)
    panel_paths = _write_panel_pngs(png_path, output_dir)
    caption_path = _write_caption(scene, output_dir)
    manifest_copy = output_dir / "master_scenario_manifest.json"
    shutil.copy2(scene.manifest_path, manifest_copy)

    with Image.open(png_path) as image:
        dimensions = list(image.size)
        dpi = [round(value, 2) for value in image.info.get("dpi", (0.0, 0.0))]
    output_paths = [svg_path, png_path, pdf_path, caption_path, *map(Path, panel_paths.values())]
    verification = {
        "source_manifest": str(scene.manifest_path),
        "source_map_id": scene.manifest.source_map_id,
        "source_candidate_id": scene.manifest.selected_candidate_id,
        "source_hashes": scene.manifest.shared_hashes,
        "hash_mismatches": scene.hash_mismatches,
        "panel_titles": PANEL_TITLES_V2,
        "shared_camera_bounds": list(scene.manifest.camera_bounds),
        "displayed_metrics": {
            "minimum_center_distance_m": scene.manifest.selected_metrics.min_distance_m,
            "arrival_delta_s": scene.manifest.selected_metrics.arrival_delta_s,
            "risk_moment_ttc_s": scene.manifest.selected_metrics.display_ttc_s,
            "collision": scene.manifest.selected_metrics.collision,
        },
        "pet_displayed": False,
        "word_files_modified": False,
        "svg_contains_raster_image": "<image" in svg_path.read_text(encoding="utf-8"),
        "png_dimensions": dimensions,
        "png_dpi": dpi,
        "output_hashes": {path.name: _sha256(path) for path in output_paths},
    }
    verification_path = output_dir / "figure_verification.json"
    verification_path.write_text(json.dumps(verification, ensure_ascii=False, indent=2), encoding="utf-8")
    return {
        "png": str(png_path),
        "svg": str(svg_path),
        "pdf": str(pdf_path),
        "panels": panel_paths,
        "caption": str(caption_path),
        "verification": str(verification_path),
    }


def _write_v3_caption(scene: PublicationScene, output_dir: Path) -> Path:
    metrics = scene.manifest.selected_metrics
    clearance = v3_pose_clearance(scene)
    caption = f"""**中文图注。** RoadSceneAgent在同一冻结四岔路口近失场景上的逐层生成结果。V3使用统一道路表面与SUMO路口几何呈现完整可通行的BEV地图。(a) 自然语言约束被映射到道路结构、合法入口/出口和车辆角色；(b) ActorRolePlan与InteractionGraph确定左转主车和直行风险车之间的危险关系，背景车辆由独立安全片段构成；(c) 核心SceneFragment编排`turn_left`与`fast_approach`等运动原语生成空间路径；(d) 恢复rollout式历史姿态，并在高亮风险时刻显示最近距离连线。该时刻对应最小中心距离{metrics.min_distance_m:.2f} m、到达时间差{metrics.arrival_delta_s:.2f} s和TTC*={metrics.display_ttc_s:.2f} s，且未触发当前项目的碰撞判据。图中的车辆矩形为保持中心位置与航向不变的符号化姿态，其显示间隙为{clearance:.2f} m。四个子图共享完全相同的地图、初始状态、路径和时序。

**English caption.** Progressive generation of the same frozen near-miss scenario at a four-way intersection. V3 uses the unified road surface and SUMO junction geometry to present a connected, traversable BEV map. (a) The language constraint is grounded to legal map entries/exits and actor roles. (b) ActorRolePlan and InteractionGraph identify the dangerous relation between the left-turning ego vehicle and the straight-moving risk actor, while background traffic is composed from independent safe fragments. (c) The core SceneFragment composes motion primitives such as `turn_left` and `fast_approach` into spatial paths. (d) Rollout-style historical poses and the closest-distance connector highlight the temporally calibrated risk moment. The frozen scene reaches a minimum center distance of {metrics.min_distance_m:.2f} m, an arrival-time difference of {metrics.arrival_delta_s:.2f} s, and TTC*={metrics.display_ttc_s:.2f} s without triggering the current project collision criterion. Vehicle rectangles are symbolic pose glyphs that preserve actor centers and headings and maintain a displayed clearance of {clearance:.2f} m. All panels share the same map, initial states, spatial paths, and timing.
"""
    path = output_dir / "showcase_caption_zh_en.md"
    path.write_text(caption, encoding="utf-8")
    return path


def render_publication_figure_v3(
    manifest_path: str | Path, output_dir: str | Path
) -> dict[str, Any]:
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    scene = load_publication_scene(manifest_path)
    svg_path = output_dir / "showcase_figure.svg"
    png_path = output_dir / "showcase_figure_300dpi.png"
    pdf_path = output_dir / "showcase_figure.pdf"
    svg_path.write_text(build_v3_svg(scene), encoding="utf-8")
    _render_svg_outputs(svg_path, png_path, pdf_path)
    panel_paths = _write_panel_pngs(png_path, output_dir)
    caption_path = _write_v3_caption(scene, output_dir)
    manifest_copy = output_dir / "master_scenario_manifest.json"
    shutil.copy2(scene.manifest_path, manifest_copy)

    ego_polygon, risk_polygon = v3_pose_polygons(scene)
    clearance = float(ego_polygon.distance(risk_polygon))
    with Image.open(png_path) as image:
        dimensions = list(image.size)
        dpi = [round(value, 2) for value in image.info.get("dpi", (0.0, 0.0))]
    output_paths = [svg_path, png_path, pdf_path, caption_path, *map(Path, panel_paths.values())]
    verification = {
        "version": "v3_hybrid_bev",
        "source_manifest": str(scene.manifest_path),
        "source_map_id": scene.manifest.source_map_id,
        "source_candidate_id": scene.manifest.selected_candidate_id,
        "source_hashes": scene.manifest.shared_hashes,
        "hash_mismatches": scene.hash_mismatches,
        "panel_titles": PANEL_TITLES_V2,
        "shared_camera_bounds": list(scene.manifest.camera_bounds),
        "connected_road_surface": True,
        "conflict_region_circle_displayed": False,
        "background_caption": "background: independent safe fragments",
        "display_pose_scale": V3_RISK_POSE_SCALE,
        "display_pose_intersects": bool(ego_polygon.intersects(risk_polygon)),
        "display_pose_clearance_m": round(clearance, 6),
        "displayed_metrics": {
            "minimum_center_distance_m": scene.manifest.selected_metrics.min_distance_m,
            "arrival_delta_s": scene.manifest.selected_metrics.arrival_delta_s,
            "risk_moment_ttc_s": scene.manifest.selected_metrics.display_ttc_s,
            "collision": scene.manifest.selected_metrics.collision,
        },
        "pet_displayed": False,
        "word_files_modified": False,
        "svg_contains_raster_image": "<image" in svg_path.read_text(encoding="utf-8"),
        "png_dimensions": dimensions,
        "png_dpi": dpi,
        "output_hashes": {path.name: _sha256(path) for path in output_paths},
    }
    verification_path = output_dir / "figure_verification.json"
    verification_path.write_text(json.dumps(verification, ensure_ascii=False, indent=2), encoding="utf-8")
    return {
        "png": str(png_path),
        "svg": str(svg_path),
        "pdf": str(pdf_path),
        "panels": panel_paths,
        "caption": str(caption_path),
        "verification": str(verification_path),
    }


def render_publication_figure_horizontal(
    manifest_path: str | Path, output_dir: str | Path
) -> dict[str, Any]:
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    scene = load_publication_scene(manifest_path)
    svg_path = output_dir / "showcase_figure_horizontal.svg"
    png_path = output_dir / "showcase_figure_horizontal_300dpi.png"
    pdf_path = output_dir / "showcase_figure_horizontal.pdf"
    preview_path = output_dir / "showcase_figure_horizontal_preview.png"
    svg_markup = build_horizontal_svg(scene)
    svg_path.write_text(svg_markup, encoding="utf-8")
    _render_svg_outputs(
        svg_path,
        png_path,
        pdf_path,
        canvas_size=HORIZONTAL_CANVAS_SIZE,
    )
    with Image.open(png_path) as image:
        preview = image.resize((1800, 450), Image.Resampling.LANCZOS)
        preview.save(preview_path, dpi=(300, 300), optimize=True)
        dimensions = list(image.size)
        dpi = [round(value, 2) for value in image.info.get("dpi", (0.0, 0.0))]
    manifest_copy = output_dir / "master_scenario_manifest.json"
    shutil.copy2(scene.manifest_path, manifest_copy)
    ego_polygon, risk_polygon = v3_pose_polygons(scene)
    verification = {
        "version": "horizontal_1x4",
        "source_manifest": str(scene.manifest_path),
        "source_map_id": scene.manifest.source_map_id,
        "source_candidate_id": scene.manifest.selected_candidate_id,
        "source_hashes": scene.manifest.shared_hashes,
        "hash_mismatches": scene.hash_mismatches,
        "layout": "1x4",
        "panel_titles": PANEL_TITLES_V2,
        "shared_camera_bounds": list(scene.manifest.camera_bounds),
        "conflict_region_circle_displayed": False,
        "display_pose_intersects": bool(ego_polygon.intersects(risk_polygon)),
        "display_pose_clearance_m": round(float(ego_polygon.distance(risk_polygon)), 6),
        "displayed_metrics": {
            "minimum_center_distance_m": scene.manifest.selected_metrics.min_distance_m,
            "arrival_delta_s": scene.manifest.selected_metrics.arrival_delta_s,
            "risk_moment_ttc_s": scene.manifest.selected_metrics.display_ttc_s,
            "collision": scene.manifest.selected_metrics.collision,
        },
        "svg_contains_raster_image": "<image" in svg_markup,
        "png_dimensions": dimensions,
        "png_dpi": dpi,
        "word_files_modified": False,
    }
    verification_path = output_dir / "figure_verification.json"
    verification_path.write_text(
        json.dumps(verification, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return {
        "png": str(png_path),
        "preview": str(preview_path),
        "svg": str(svg_path),
        "pdf": str(pdf_path),
        "verification": str(verification_path),
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Render the frozen V2 paper showcase figure.")
    parser.add_argument(
        "--manifest",
        default="outputs/paper_showcase/four_way_near_miss/master_scenario_manifest.json",
    )
    parser.add_argument(
        "--output-dir", default="outputs/paper_showcase/four_way_near_miss_v2"
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    artifacts = render_publication_figure(args.manifest, args.output_dir)
    print(json.dumps({"status": "ok", **artifacts}, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
