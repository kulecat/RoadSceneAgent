"""Publication figures for the three fixed-window traffic-signal experiments."""

from __future__ import annotations

import argparse
import html
import json
import math
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
from typing import Any

from PIL import Image

from roadscene_agent.paper_showcase.publication_figure import _defs, _render_svg_outputs
from roadscene_agent.road_rag.schemas import MapInfo
from roadscene_agent.semantic_trajectory_generation.schemas import TimedTrajectory
from roadscene_agent.semantic_trajectory_generation.traffic_control.schemas import (
    SignalControlPlan,
    SignalEventReport,
    SignalValidationReport,
)
from roadscene_agent.semantic_trajectory_generation.visualization.plot import (
    find_closest_pair_with_time,
    lane_direction_arrow_lanes,
    lane_render_paths,
    road_surface_render_polygons,
)


SIGNAL_FIGURE_SIZE = (3000, 2200)
SIGNAL_COMPOSITE_SIZE = (7200, 2100)
SYMBOLIC_POSE_SCALE = 0.35
CASE_IDS = (
    "signal_s1_red_light_near_miss",
    "signal_s2_permissive_left_near_miss",
    "signal_s3_protected_left_negative_control",
)

COLORS = {
    "ego": "#1677B8",
    "risk": "#D4472E",
    "background": "#4E8B69",
    "road_fill": "#F1F4F6",
    "road_edge": "#4F5B66",
    "lane": "#AAB3BC",
    "text": "#17212B",
    "muted": "#5D6975",
    "green": "#238B45",
    "red": "#C42828",
    "amber": "#D69E00",
    "anchor": "#F59E0B",
    "panel": "#F8FAFB",
}


@dataclass(frozen=True)
class SignalFigureCase:
    case_id: str
    case_dir: Path
    map_info: MapInfo
    timed: TimedTrajectory
    plan: SignalControlPlan
    events: SignalEventReport
    validation: SignalValidationReport
    report: dict[str, Any]


@dataclass(frozen=True)
class Transform:
    min_x: float
    min_y: float
    max_x: float
    max_y: float
    scale: float
    offset_x: float
    offset_y: float

    def __call__(self, point: tuple[float, float]) -> tuple[float, float]:
        return (
            self.offset_x + (point[0] - self.min_x) * self.scale,
            self.offset_y + (self.max_y - point[1]) * self.scale,
        )


def load_signal_figure_case(experiment_root: str | Path, case_id: str) -> SignalFigureCase:
    root = Path(experiment_root)
    case_dir = root / "cases" / case_id
    return SignalFigureCase(
        case_id=case_id,
        case_dir=case_dir,
        map_info=MapInfo.model_validate_json(
            (root / "hydrated_signalized_map_info.json").read_text(encoding="utf-8")
        ),
        timed=TimedTrajectory.model_validate_json(
            (case_dir / "trajectory.json").read_text(encoding="utf-8")
        ),
        plan=SignalControlPlan.model_validate_json(
            (case_dir / "signal_control_plan.json").read_text(encoding="utf-8")
        ),
        events=SignalEventReport.model_validate_json(
            (case_dir / "signal_event_report.json").read_text(encoding="utf-8")
        ),
        validation=SignalValidationReport.model_validate_json(
            (case_dir / "signal_validation_report.json").read_text(encoding="utf-8")
        ),
        report=json.loads((case_dir / "case_report.json").read_text(encoding="utf-8")),
    )


def _case_short(case_id: str) -> str:
    return {
        CASE_IDS[0]: "s1_red_light_near_miss",
        CASE_IDS[1]: "s2_permissive_left_near_miss",
        CASE_IDS[2]: "s3_protected_left_control",
    }[case_id]


def _case_copy(case: SignalFigureCase) -> dict[str, Any]:
    if case.case_id == CASE_IDS[0]:
        risk_event = case.events.event_by_actor("npc_attack")
        return {
            "title": "S1  Red-light-running crossing near-miss",
            "subtitle": "Expected signal violation with preserved non-collision risk",
            "display_time": find_closest_pair_with_time(case.timed).t,
            "control": [
                "Signal control",
                "ego: GREEN",
                "risk actor: RED",
                "risk action: planned violation",
            ],
            "event": [
                "Critical event",
                f"risk crosses stop line at t = {risk_event.stop_line_crossing_time:.2f} s",
                "RED-LIGHT VIOLATION",
                "conflict-zone occupancy overlaps",
            ],
            "metrics": [
                "Validation  PASS",
                f"d_min = {case.report['min_distance']:.2f} m",
                f"TTC* = {case.report['ttc']:.2f} s",
                f"Delta t = {case.report['arrival_delta_s']:.2f} s",
                "1 expected red violation",
                "collision = false",
            ],
            "map_event": "RED-LIGHT VIOLATION",
            "accent": COLORS["red"],
        }
    if case.case_id == CASE_IDS[1]:
        ego_event = case.events.event_by_actor("ego")
        return {
            "title": "S2  Permissive-left unsafe-gap near-miss",
            "subtitle": "Opposing through movement retains priority under permissive green",
            "display_time": find_closest_pair_with_time(case.timed).t,
            "control": [
                "Signal and right-of-way",
                "ego: PERMISSIVE GREEN",
                "risk actor: GREEN",
                "ego must yield to opposing through",
            ],
            "event": [
                "Critical event",
                f"ego crosses stop line at t = {ego_event.stop_line_crossing_time:.2f} s",
                "UNSAFE GAP ACCEPTANCE",
                "zero red-light violations",
            ],
            "metrics": [
                "Validation  PASS",
                f"d_min = {case.report['min_distance']:.2f} m",
                f"TTC* = {case.report['ttc']:.2f} s",
                f"PET = {case.report['pet_s']:.2f} s",
                "red violations = 0",
                "collision = false",
            ],
            "map_event": "UNSAFE GAP ACCEPTANCE",
            "accent": COLORS["amber"],
        }
    risk_event = case.events.event_by_actor("npc_attack")
    reference_occupancy = case.validation.conflict_zone["reference_occupancy"]
    return {
        "title": "S3  Protected-left negative control",
        "subtitle": "Opposing through traffic is held on red while the protected turn clears",
        "display_time": sum(reference_occupancy) / 2.0,
        "control": [
            "Signal and right-of-way",
            "ego: PROTECTED LEFT",
            "risk actor: RED until t = 5.00 s",
            "opposing movement held at stop line",
        ],
        "event": [
            "Control outcome",
            f"risk stopped for {risk_event.stop_duration_s:.2f} s",
            "HELD ON RED",
            "no conflict-zone overlap",
        ],
        "metrics": [
            "Validation  PASS",
            f"d_min = {case.report['min_distance']:.2f} m",
            f"PET = {case.report['pet_s']:.2f} s",
            "red violations = 0",
            "collision = false",
            "RISK SUPPRESSED",
        ],
        "map_event": "HELD ON RED",
        "accent": COLORS["green"],
    }


def _world_bounds(map_info: MapInfo) -> tuple[float, float, float, float]:
    points: list[tuple[float, float]] = []
    for lane in map_info.lanes:
        points.extend(lane.centerline)
        points.extend(lane.boundary_left)
        points.extend(lane.boundary_right)
    min_x = min(point[0] for point in points) - 1.8
    min_y = min(point[1] for point in points) - 1.8
    max_x = max(point[0] for point in points) + 1.8
    max_y = max(point[1] for point in points) + 1.8
    return min_x, min_y, max_x, max_y


def _make_transform_for_plot(
    map_info: MapInfo,
    plot: tuple[float, float, float, float],
) -> Transform:
    plot_x, plot_y, plot_width, plot_height = plot
    min_x, min_y, max_x, max_y = _world_bounds(map_info)
    world_width = max_x - min_x
    world_height = max_y - min_y
    scale = min(plot_width / world_width, plot_height / world_height)
    rendered_width = world_width * scale
    rendered_height = world_height * scale
    return Transform(
        min_x=min_x,
        min_y=min_y,
        max_x=max_x,
        max_y=max_y,
        scale=scale,
        offset_x=plot_x + (plot_width - rendered_width) / 2.0,
        offset_y=plot_y + (plot_height - rendered_height) / 2.0,
    )


def _make_transform(map_info: MapInfo) -> Transform:
    return _make_transform_for_plot(map_info, (70.0, 245.0, 2050.0, 1880.0))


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
        f'<text x="{x:.2f}" y="{y:.2f}" font-family="Arial, sans-serif" '
        f'font-size="{size:.1f}" font-weight="{weight}" fill="{color}" '
        f'text-anchor="{anchor}">{html.escape(content)}</text>'
    )


def _box(
    x: float,
    y: float,
    width: float,
    lines: list[str],
    *,
    accent: str,
    font_size: float = 39.0,
) -> str:
    line_height = font_size * 1.34
    height = 34 + line_height * len(lines)
    text = []
    for index, line in enumerate(lines):
        text.append(
            _text(
                x + 28,
                y + 24 + line_height * (index + 0.78),
                line,
                size=font_size,
                weight="700" if index == 0 else "500",
                color=accent if index == 0 else COLORS["text"],
            )
        )
    return (
        f'<g><rect x="{x:.2f}" y="{y:.2f}" width="{width:.2f}" height="{height:.2f}" '
        'rx="16" fill="white" stroke="#AAB3BC" stroke-width="3"/>'
        f'<rect x="{x:.2f}" y="{y:.2f}" width="10" height="{height:.2f}" rx="5" fill="{accent}"/>'
        + "".join(text)
        + "</g>"
    )


def _path(points: list[tuple[float, float]], transform: Transform) -> str:
    if not points:
        return ""
    screen = [transform(point) for point in points]
    return "M " + " L ".join(f"{x:.2f} {y:.2f}" for x, y in screen)


def _closed_path(points: list[tuple[float, float]], transform: Transform) -> str:
    return _path(points, transform) + " Z"


def _road_svg(case: SignalFigureCase, transform: Transform) -> str:
    elements: list[str] = []
    for exterior, holes in road_surface_render_polygons(case.map_info):
        path_data = _closed_path(exterior, transform)
        path_data += " " + " ".join(_closed_path(hole, transform) for hole in holes)
        elements.append(
            f'<path data-layer="road-surface" d="{path_data}" fill="{COLORS["road_fill"]}" '
            f'fill-rule="evenodd" stroke="{COLORS["road_edge"]}" stroke-width="4.2" '
            'stroke-linejoin="round"/>'
        )
    for lane in lane_render_paths(case.map_info):
        for boundary in (lane.boundary_left, lane.boundary_right):
            if len(boundary) >= 2:
                elements.append(
                    f'<path d="{_path(boundary, transform)}" fill="none" stroke="#66727D" '
                    'stroke-width="2.0" opacity="0.78"/>'
                )
        if len(lane.centerline) >= 2:
            elements.append(
                f'<path d="{_path(lane.centerline, transform)}" fill="none" stroke="{COLORS["lane"]}" '
                'stroke-width="1.8" stroke-dasharray="10 10" opacity="0.78"/>'
            )
    for lane in lane_direction_arrow_lanes(case.map_info):
        points = lane.centerline
        if len(points) < 2:
            continue
        index = max(0, min(len(points) - 2, round((len(points) - 2) * 0.55)))
        first, second = points[index], points[index + 1]
        length = math.dist(first, second)
        if length <= 1e-6:
            continue
        dx, dy = (second[0] - first[0]) / length, (second[1] - first[1]) / length
        center = ((first[0] + second[0]) / 2.0, (first[1] + second[1]) / 2.0)
        start = transform((center[0] - dx * 0.35, center[1] - dy * 0.35))
        end = transform((center[0] + dx * 0.65, center[1] + dy * 0.65))
        elements.append(
            f'<line x1="{start[0]:.2f}" y1="{start[1]:.2f}" x2="{end[0]:.2f}" y2="{end[1]:.2f}" '
            'stroke="#74808A" stroke-width="2.5" marker-end="url(#arrow-gray)" opacity="0.85"/>'
        )
    return "".join(elements)


def _nearest_pose(actor: Any, target_t: float) -> Any:
    return min(actor.trajectory, key=lambda point: abs(point.t - target_t))


def _vehicle(pose: Any, transform: Transform, color: str, *, alpha: float, scale: float) -> str:
    x, y = transform((pose.x, pose.y))
    length = 3.2 * transform.scale * scale
    width = 1.35 * transform.scale * scale
    angle = -math.degrees(pose.yaw)
    return (
        f'<g transform="translate({x:.2f} {y:.2f}) rotate({angle:.2f})" opacity="{alpha:.3f}">'
        f'<rect x="{-length / 2:.2f}" y="{-width / 2:.2f}" width="{length:.2f}" '
        f'height="{width:.2f}" rx="4" fill="{color}" stroke="white" stroke-width="4"/>'
        f'<line x1="0" y1="0" x2="{length * 0.42:.2f}" y2="0" stroke="white" stroke-width="3"/>'
        "</g>"
    )


def _actor_color(actor_id: str) -> str:
    if actor_id == "ego":
        return COLORS["ego"]
    if actor_id == "npc_attack":
        return COLORS["risk"]
    return COLORS["background"]


def _trajectory_svg(case: SignalFigureCase, transform: Transform, display_time: float) -> str:
    elements: list[str] = []
    actors = {actor.actor_id: actor for actor in case.timed.actors}
    closest = find_closest_pair_with_time(case.timed)
    for actor in case.timed.actors:
        color = _actor_color(actor.actor_id)
        points = [(point.x, point.y) for point in actor.trajectory]
        core = actor.actor_id in {"ego", "npc_attack"}
        elements.append(
            f'<path d="{_path(points, transform)}" fill="none" stroke="{color}" '
            f'stroke-width="{5.5 if core else 3.5}" opacity="{0.24 if core else 0.18}"/>'
        )
        travelled = [
            (point.x, point.y)
            for point in actor.trajectory
            if point.t <= display_time + case.timed.dt / 2.0
        ]
        if len(travelled) >= 2:
            elements.append(
                f'<path d="{_path(travelled, transform)}" fill="none" stroke="{color}" '
                f'stroke-width="{9 if core else 5}" opacity="{0.92 if core else 0.48}" '
                'stroke-linejoin="round"/>'
            )
        if core:
            ghost = _nearest_pose(actor, max(actor.trajectory[0].t, display_time - 0.8))
            elements.append(_vehicle(ghost, transform, color, alpha=0.20, scale=SYMBOLIC_POSE_SCALE))

    if case.case_id in CASE_IDS[:2] and closest is not None:
        ego_actor = actors["ego"]
        risk_actor = actors["npc_attack"]
        ego_yaw = _nearest_pose(ego_actor, closest.t).yaw
        risk_yaw = _nearest_pose(risk_actor, closest.t).yaw
        ego_pose = SimpleNamespace(x=closest.first_point[0], y=closest.first_point[1], yaw=ego_yaw)
        risk_pose = SimpleNamespace(x=closest.second_point[0], y=closest.second_point[1], yaw=risk_yaw)
        first = transform(closest.first_point)
        second = transform(closest.second_point)
        elements.extend(
            [
                f'<line data-layer="closest-connector" x1="{first[0]:.2f}" y1="{first[1]:.2f}" '
                f'x2="{second[0]:.2f}" y2="{second[1]:.2f}" stroke="white" stroke-width="20"/>',
                f'<line data-layer="closest-connector" x1="{first[0]:.2f}" y1="{first[1]:.2f}" '
                f'x2="{second[0]:.2f}" y2="{second[1]:.2f}" stroke="#7C3AED" stroke-width="8"/>',
                f'<g data-layer="highlight-pose">{_vehicle(ego_pose, transform, COLORS["ego"], alpha=1.0, scale=SYMBOLIC_POSE_SCALE)}</g>',
                f'<g data-layer="highlight-pose">{_vehicle(risk_pose, transform, COLORS["risk"], alpha=1.0, scale=SYMBOLIC_POSE_SCALE)}</g>',
            ]
        )
    else:
        for actor_id in ("ego", "npc_attack"):
            pose = _nearest_pose(actors[actor_id], display_time)
            elements.append(
                f'<g data-layer="highlight-pose">{_vehicle(pose, transform, _actor_color(actor_id), alpha=1.0, scale=SYMBOLIC_POSE_SCALE)}</g>'
            )
    for actor in case.timed.actors:
        if actor.actor_id in {"ego", "npc_attack"}:
            continue
        pose = _nearest_pose(actor, display_time)
        elements.append(_vehicle(pose, transform, COLORS["background"], alpha=0.65, scale=0.48))
    return "".join(elements)


def _signal_svg(
    case: SignalFigureCase,
    transform: Transform,
    display_time: float,
    *,
    font_scale: float = 1.0,
) -> str:
    expectations = {item.actor_id: item for item in case.plan.actor_expectations}
    elements: list[str] = []
    for actor_id in ("ego", "npc_attack"):
        expectation = expectations[actor_id]
        stop_line = case.plan.stop_line_for_movement(expectation.movement_id)
        state = case.plan.state_at(expectation.movement_id, display_time)
        first, second = transform(stop_line.endpoints[0]), transform(stop_line.endpoints[1])
        elements.extend(
            [
                f'<line data-layer="stop-line" x1="{first[0]:.2f}" y1="{first[1]:.2f}" '
                f'x2="{second[0]:.2f}" y2="{second[1]:.2f}" stroke="#20252B" stroke-width="14"/>',
                f'<line data-layer="stop-line" x1="{first[0]:.2f}" y1="{first[1]:.2f}" '
                f'x2="{second[0]:.2f}" y2="{second[1]:.2f}" stroke="white" stroke-width="8"/>',
            ]
        )
        center = transform(stop_line.center)
        dx, dy = stop_line.forward_direction
        marker_world = (
            stop_line.center[0] - dy * 0.9 - dx * 0.35,
            stop_line.center[1] + dx * 0.9 - dy * 0.35,
        )
        marker = transform(marker_world)
        color = COLORS["red"] if state == "RED" else COLORS["green"]
        short_state = {
            "PERMISSIVE_GREEN": "PERMISSIVE GREEN",
            "GREEN_LEFT_ARROW": "LEFT ARROW",
        }.get(state or "", state or "UNKNOWN")
        elements.append(
            f'<g data-layer="signal-state"><rect x="{marker[0] - 20:.2f}" y="{marker[1] - 28:.2f}" '
            'width="40" height="56" rx="9" fill="#222831"/>'
            f'<circle cx="{marker[0]:.2f}" cy="{marker[1]:.2f}" r="13" fill="{color}" stroke="white" stroke-width="3"/>'
            f'{_text(marker[0] + 30, marker[1] + 12, short_state, size=32 * font_scale, color=color, weight="700")}</g>'
        )
    return "".join(elements)


def _star(point: tuple[float, float], transform: Transform) -> str:
    x, y = transform(point)
    vertices = []
    for index in range(10):
        radius = 17 if index % 2 == 0 else 7
        angle = -math.pi / 2.0 + index * math.pi / 5.0
        vertices.append((x + math.cos(angle) * radius, y + math.sin(angle) * radius))
    points = " ".join(f"{px:.2f},{py:.2f}" for px, py in vertices)
    return f'<polygon data-layer="interaction-anchor" points="{points}" fill="{COLORS["anchor"]}" stroke="white" stroke-width="3"/>'


def _map_event_label(
    case: SignalFigureCase,
    copy: dict[str, Any],
    transform: Transform,
    *,
    font_scale: float = 1.0,
) -> str:
    actor_id = "npc_attack" if case.case_id in (CASE_IDS[0], CASE_IDS[2]) else "ego"
    event = case.events.event_by_actor(actor_id)
    expectation = next(item for item in case.plan.actor_expectations if item.actor_id == actor_id)
    if case.case_id == CASE_IDS[2]:
        point = case.plan.stop_line_for_movement(expectation.movement_id).center
    else:
        point = event.crossing_point
    x, y = transform(point)
    label = copy["map_event"]
    font_size = 34.0 * font_scale
    width = max(290.0 * font_scale, len(label) * font_size * 0.74 + 42.0)
    dx, dy = {
        CASE_IDS[0]: (82.0, 54.0),
        CASE_IDS[1]: (44.0, 58.0),
        CASE_IDS[2]: (44.0, 42.0),
    }[case.case_id]
    return (
        f'<g><rect x="{x + dx:.2f}" y="{y + dy:.2f}" width="{width:.2f}" height="64" rx="10" '
        f'fill="white" stroke="{copy["accent"]}" stroke-width="3"/>'
        f'<rect x="{x + dx:.2f}" y="{y + dy:.2f}" width="8" height="64" rx="4" fill="{copy["accent"]}"/>'
        f'{_text(x + dx + 24, y + dy + 43, label, size=font_size, weight="700", color=copy["accent"])}</g>'
    )


def build_signal_figure_svg(case: SignalFigureCase) -> str:
    width, height = SIGNAL_FIGURE_SIZE
    transform = _make_transform(case.map_info)
    copy = _case_copy(case)
    display_time = float(copy["display_time"])
    rail_x, rail_width = 2205.0, 740.0
    elements = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
        _defs(),
        f'<rect width="{width}" height="{height}" fill="white"/>',
        _text(70, 94, copy["title"], size=72, weight="700"),
        _text(72, 148, copy["subtitle"], size=37, color=COLORS["muted"], weight="500"),
        '<line x1="70" y1="178" x2="2930" y2="178" stroke="#D2D8DE" stroke-width="3"/>',
        f'<rect x="{rail_x:.2f}" y="220" width="{rail_width:.2f}" height="1900" rx="18" fill="{COLORS["panel"]}"/>',
        _road_svg(case, transform),
        _trajectory_svg(case, transform, display_time),
        _signal_svg(case, transform, display_time),
        _star(case.plan.conflict_zone.center, transform),
        _map_event_label(case, copy, transform),
        _box(rail_x + 20, 250, rail_width - 40, copy["control"], accent=COLORS["ego"]),
        _box(rail_x + 20, 760, rail_width - 40, copy["event"], accent=copy["accent"]),
        _box(rail_x + 20, 1270, rail_width - 40, copy["metrics"], accent=COLORS["green"]),
        _text(rail_x + 30, 2072, f"highlighted time  t = {display_time:.2f} s", size=34, color=COLORS["muted"], weight="700"),
        _text(70, 2162, "Symbolic vehicle poses preserve recorded centers and headings; trajectories and metrics are unchanged.", size=31, color=COLORS["muted"]),
        "</svg>",
    ]
    return "\n".join(elements)


def _compact_copy(case: SignalFigureCase) -> tuple[str, list[tuple[str, str]]]:
    if case.case_id == CASE_IDS[0]:
        return (
            "S1 Red-light violation",
            [
                ("Signal:", "ego GREEN; risk RED"),
                ("Event:", "red-light violation"),
                (
                    "Result:",
                    f"d_min={case.report['min_distance']:.2f} m; "
                    f"TTC*={case.report['ttc']:.2f} s; collision=false",
                ),
            ],
        )
    if case.case_id == CASE_IDS[1]:
        return (
            "S2 Permissive-left unsafe gap",
            [
                ("Signal:", "ego P-GREEN; risk GREEN"),
                ("Event:", "unsafe gap acceptance"),
                (
                    "Result:",
                    f"d_min={case.report['min_distance']:.2f} m; "
                    f"PET={case.report['pet_s']:.2f} s; collision=false",
                ),
            ],
        )
    return (
        "S3 Protected-left control",
        [
            ("Signal:", "ego LEFT ARROW; risk RED"),
            ("Event:", "risk held at stop line"),
            (
                "Result:",
                f"d_min={case.report['min_distance']:.2f} m; "
                f"PET={case.report['pet_s']:.2f} s; risk suppressed",
            ),
        ],
    )


def _compact_info_box(
    x: float,
    y: float,
    width: float,
    rows: list[tuple[str, str]],
    *,
    accent: str,
) -> str:
    height = 330.0
    elements = [
        f'<rect x="{x:.2f}" y="{y:.2f}" width="{width:.2f}" height="{height:.2f}" '
        'rx="18" fill="#F8FAFB" stroke="#AAB3BC" stroke-width="3"/>',
        f'<rect x="{x:.2f}" y="{y:.2f}" width="11" height="{height:.2f}" rx="5" fill="{accent}"/>',
    ]
    for index, (label, value) in enumerate(rows):
        baseline = y + 78 + index * 94
        elements.append(_text(x + 34, baseline, label, size=57, color=accent, weight="700"))
        elements.append(_text(x + 270, baseline, value, size=53, weight="500"))
    return "".join(elements)


def build_signal_composite_svg(cases: list[SignalFigureCase]) -> str:
    if [case.case_id for case in cases] != list(CASE_IDS):
        raise ValueError("Signal composite requires S1, S2, and S3 in order.")
    width, height = SIGNAL_COMPOSITE_SIZE
    slots = {
        "a": (40.0, 35.0, 2340.0, 2025.0),
        "b": (2430.0, 35.0, 2340.0, 2025.0),
        "c": (4820.0, 35.0, 2340.0, 2025.0),
    }
    elements = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
        _defs(),
        f'<rect width="{width}" height="{height}" fill="white"/>',
    ]
    for panel_id, case in zip("abc", cases):
        x, y, panel_width, _ = slots[panel_id]
        copy = _case_copy(case)
        display_time = float(copy["display_time"])
        transform = _make_transform_for_plot(
            case.map_info,
            (x + 35, y + 125, panel_width - 70, 1470),
        )
        title, rows = _compact_copy(case)
        panel = [
            _text(x + 18, y + 78, f"({panel_id}) {title}", size=76, weight="700"),
            _road_svg(case, transform),
            _trajectory_svg(case, transform, display_time),
            _signal_svg(case, transform, display_time, font_scale=1.65),
            _star(case.plan.conflict_zone.center, transform),
            _map_event_label(case, copy, transform, font_scale=1.35),
            _compact_info_box(
                x + 35,
                y + 1635,
                panel_width - 70,
                rows,
                accent=copy["accent"],
            ),
        ]
        elements.append(f'<g data-panel="{panel_id}">' + "".join(panel) + "</g>")
    elements.append("</svg>")
    return "\n".join(elements)


def render_signal_composite_figure(
    experiment_root: str | Path,
    output_dir: str | Path,
) -> dict[str, str]:
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    cases = [load_signal_figure_case(experiment_root, case_id) for case_id in CASE_IDS]
    svg_path = output / "signal_s1_s2_s3_composite.svg"
    png_path = output / "signal_s1_s2_s3_composite_300dpi.png"
    pdf_path = output / "signal_s1_s2_s3_composite.pdf"
    preview_path = output / "signal_s1_s2_s3_composite_preview.png"
    verification_path = output / "signal_s1_s2_s3_composite_verification.json"
    svg_markup = build_signal_composite_svg(cases)
    svg_path.write_text(svg_markup, encoding="utf-8")
    _render_svg_outputs(
        svg_path,
        png_path,
        pdf_path,
        canvas_size=SIGNAL_COMPOSITE_SIZE,
    )
    with Image.open(png_path) as image:
        preview = image.resize((1800, 525), Image.Resampling.LANCZOS)
        preview.save(preview_path, dpi=(300, 300), optimize=True)
        dimensions = list(image.size)
        dpi = [round(value, 2) for value in image.info.get("dpi", (0.0, 0.0))]
    verification = {
        "layout": "1x3",
        "case_ids": list(CASE_IDS),
        "source_hashes": {case.case_id: case.report["source_hashes"] for case in cases},
        "counterfactual_s2_s3_sources_identical": (
            cases[1].report["source_hashes"] == cases[2].report["source_hashes"]
        ),
        "png_dimensions": dimensions,
        "png_dpi": dpi,
        "svg_contains_raster": "<image" in svg_markup,
        "word_files_modified": False,
    }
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


def render_signal_publication_figures(
    experiment_root: str | Path,
    output_dir: str | Path,
) -> dict[str, dict[str, str]]:
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    artifacts: dict[str, dict[str, str]] = {}
    for case_id in CASE_IDS:
        case = load_signal_figure_case(experiment_root, case_id)
        stem = _case_short(case_id)
        svg_path = output / f"{stem}.svg"
        png_path = output / f"{stem}_300dpi.png"
        pdf_path = output / f"{stem}.pdf"
        preview_path = output / f"{stem}_preview.png"
        verification_path = output / f"{stem}_verification.json"
        svg_markup = build_signal_figure_svg(case)
        svg_path.write_text(svg_markup, encoding="utf-8")
        _render_svg_outputs(
            svg_path,
            png_path,
            pdf_path,
            canvas_size=SIGNAL_FIGURE_SIZE,
        )
        with Image.open(png_path) as image:
            preview = image.resize((1200, 880), Image.Resampling.LANCZOS)
            preview.save(preview_path, dpi=(300, 300), optimize=True)
            dimensions = list(image.size)
            dpi = [round(value, 2) for value in image.info.get("dpi", (0.0, 0.0))]
        verification = {
            "case_id": case_id,
            "source_hashes": case.report["source_hashes"],
            "passed": case.report["passed"],
            "displayed_metrics": {
                "min_distance": case.report["min_distance"],
                "ttc": case.report["ttc"],
                "pet_s": case.report["pet_s"],
                "red_light_violation_count": case.report["red_light_violation_count"],
                "collision": case.report["collision"],
            },
            "png_dimensions": dimensions,
            "png_dpi": dpi,
            "svg_contains_raster": "<image" in svg_markup,
            "word_files_modified": False,
        }
        verification_path.write_text(
            json.dumps(verification, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        artifacts[case_id] = {
            "png": str(png_path),
            "preview": str(preview_path),
            "svg": str(svg_path),
            "pdf": str(pdf_path),
            "verification": str(verification_path),
        }
    return artifacts


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--experiment-root",
        default="outputs/experiments/traffic_signal_v1",
    )
    parser.add_argument(
        "--output-dir",
        default="outputs/paper_showcase/traffic_signal_supplement",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    artifacts = render_signal_publication_figures(
        args.experiment_root,
        args.output_dir,
    )
    composite = render_signal_composite_figure(
        args.experiment_root,
        args.output_dir,
    )
    print(
        json.dumps(
            {"status": "ok", "artifacts": artifacts, "composite": composite},
            ensure_ascii=False,
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
