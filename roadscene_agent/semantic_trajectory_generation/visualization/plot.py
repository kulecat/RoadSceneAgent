"""Pillow visualization for semantic trajectory generation."""

from __future__ import annotations

import math
import re
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

from roadscene_agent.map_builder.bev_renderer import road_surface_geometry
from roadscene_agent.road_rag.schemas import MapInfo
from roadscene_agent.semantic_trajectory_generation.geometry.frenet import frenet_to_cartesian
from roadscene_agent.semantic_trajectory_generation.schemas import AnchorPlan, TimedTrajectory, XYPath
from roadscene_agent.semantic_trajectory_generation.traffic_control.schemas import (
    SignalControlPlan,
    SignalEventReport,
    SignalValidationReport,
)
from roadscene_agent.semantic_trajectory_generation.traffic_control.visualization import draw_signal_overlay

BACKGROUND = (248, 249, 250)
ROAD_SURFACE = (255, 255, 255)
ROAD_OUTLINE = (44, 52, 60)
LANE_BOUNDARY = (145, 151, 157)
LANE_CENTERLINE = (200, 204, 208)
LANE_ARROW = (35, 43, 50)
LANE_ARROW_OUTLINE = (255, 255, 255)
TIME_MARKER_FILL = (255, 255, 255)
RISK_LINE = (117, 49, 150)
COLLISION_LINE = (190, 35, 45)
TEXT_PRIMARY = (24, 30, 36)
TEXT_SECONDARY = (82, 91, 100)
PANEL_BORDER = (214, 219, 224)

ACTOR_COLORS = {
    "ego": (0, 114, 178),
    "npc_front": (95, 99, 104),
    "npc_attack": (213, 94, 0),
    "npc_bg_1": (0, 158, 115),
    "npc_bg_2": (204, 121, 167),
    "npc_bg_3": (230, 159, 0),
    "npc_bg_4": (86, 180, 233),
}
FALLBACK_PALETTE = [
    (0, 114, 178),
    (213, 94, 0),
    (0, 158, 115),
    (204, 121, 167),
    (230, 159, 0),
]


@dataclass(frozen=True)
class TimeMarker:
    actor_id: str
    t: float
    x: float
    y: float
    yaw: float


@dataclass(frozen=True)
class ClosestPairWithTime:
    first_actor_id: str
    second_actor_id: str
    first_point: tuple[float, float]
    second_point: tuple[float, float]
    t: float
    distance: float


@dataclass(frozen=True)
class LaneRenderPath:
    lane_id: str
    centerline: list[tuple[float, float]]
    boundary_left: list[tuple[float, float]]
    boundary_right: list[tuple[float, float]]


@dataclass(frozen=True)
class PlotLayout:
    canvas_size: tuple[int, int]
    title_rect: tuple[int, int, int, int]
    plot_rect: tuple[int, int, int, int]
    footer_rect: tuple[int, int, int, int]


@dataclass(frozen=True)
class PlotFonts:
    title: ImageFont.ImageFont
    subtitle: ImageFont.ImageFont
    body: ImageFont.ImageFont
    small: ImageFont.ImageFont
    metric: ImageFont.ImageFont


def publication_layout(aspect_ratio: float | None = None) -> PlotLayout:
    if aspect_ratio is not None and aspect_ratio >= 3.5:
        return PlotLayout(
            canvas_size=(1800, 780),
            title_rect=(58, 22, 1742, 76),
            plot_rect=(68, 96, 1732, 570),
            footer_rect=(48, 610, 1752, 750),
        )
    return PlotLayout(
        canvas_size=(1800, 1100),
        title_rect=(58, 24, 1742, 88),
        plot_rect=(68, 112, 1732, 884),
        footer_rect=(48, 930, 1752, 1068),
    )


@lru_cache(maxsize=1)
def publication_fonts() -> PlotFonts:
    return PlotFonts(
        title=_load_font(28, bold=True),
        subtitle=_load_font(18),
        body=_load_font(19),
        small=_load_font(16),
        metric=_load_font(18, bold=True),
    )


def _load_font(size: int, bold: bool = False) -> ImageFont.ImageFont:
    names = [
        "DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf",
        "C:/Windows/Fonts/arialbd.ttf" if bold else "C:/Windows/Fonts/arial.ttf",
    ]
    for name in names:
        try:
            return ImageFont.truetype(name, size=size)
        except OSError:
            continue
    return ImageFont.load_default()


def plot_semantic_scenario(
    map_info: MapInfo,
    xy_path: XYPath,
    timed: TimedTrajectory,
    anchor_plan: AnchorPlan,
    output_path: str | Path,
    *,
    signal_control_plan: SignalControlPlan | None = None,
    signal_event_report: SignalEventReport | None = None,
    signal_validation_report: SignalValidationReport | None = None,
) -> Path:
    points = publication_view_points(map_info, xy_path, anchor_plan)
    layout = publication_layout(aspect_ratio=point_cloud_aspect_ratio(points))
    fonts = publication_fonts()
    transform, size = build_transform(points, plot_rect=layout.plot_rect, canvas_size=layout.canvas_size)
    image = Image.new("RGB", size, BACKGROUND)
    draw = ImageDraw.Draw(image)

    draw_lane_layer(draw, transform, map_info, centerline_width=2, boundary_width=2, arrow_length=24)

    for index, actor in enumerate(xy_path.actors):
        color = actor_color(actor.actor_id, index)
        path = [(point.x, point.y) for point in actor.points]
        screen_path = [transform(point) for point in path]
        draw.line(screen_path, fill=(255, 255, 255), width=11, joint="curve")
        draw.line(screen_path, fill=color, width=7, joint="curve")
        draw_actor_path_arrows(draw, transform, path, color)
        start = transform(path[0])
        draw.ellipse((start[0] - 7, start[1] - 7, start[0] + 7, start[1] + 7), fill=color, outline=(255, 255, 255), width=2)

    for index, actor in enumerate(timed.actors):
        draw_actor_time_markers(
            draw,
            transform,
            actor,
            actor_color(actor.actor_id, index),
            dt_marker=1.0,
            show_labels=actor.actor_id in {"ego", "npc_attack"},
            font=fonts.small,
        )

    lanes = map_info.lane_by_id()
    for anchors in anchor_plan.anchors.values():
        for anchor in anchors:
            point, _yaw = frenet_to_cartesian(lanes[anchor.lane_id].centerline, anchor.s, anchor.l)
            x, y = transform(point)
            draw.ellipse((x - 4, y - 4, x + 4, y + 4), fill=(230, 159, 0), outline=(255, 255, 255), width=1)

    ix, iy = transform(xy_path.interaction_point)
    draw.ellipse((ix - 14, iy - 14, ix + 14, iy + 14), fill=(255, 255, 255), outline=(230, 159, 0), width=4)
    draw.ellipse((ix - 6, iy - 6, ix + 6, iy + 6), fill=(230, 159, 0), outline=ROAD_OUTLINE, width=1)
    draw_text_callout(
        draw,
        (ix + 18, iy - 34),
        "Interaction anchor",
        font=fonts.small,
        text_color=TEXT_PRIMARY,
        accent=(230, 159, 0),
        bounds=layout.plot_rect,
    )

    closest = find_closest_pair_with_time(timed)
    if closest is not None:
        risk_color = COLLISION_LINE if bool(timed.risk_metrics.get("collision", False)) else RISK_LINE
        first = transform(closest.first_point)
        second = transform(closest.second_point)
        draw.line([first, second], fill=(255, 255, 255), width=9)
        draw.line([first, second], fill=risk_color, width=5)
        for point in (first, second):
            draw.ellipse((point[0] - 7, point[1] - 7, point[0] + 7, point[1] + 7), fill=(255, 255, 255), outline=risk_color, width=3)
        label_x, label_y = risk_callout_position(
            first,
            second,
            layout,
            signal_aware=signal_control_plan is not None,
        )
        draw_text_callout(
            draw,
            (label_x, label_y),
            risk_callout_text(closest, timed),
            font=fonts.metric,
            text_color=risk_color,
            accent=risk_color,
            bounds=layout.plot_rect,
        )

    if signal_control_plan is not None:
        draw_signal_overlay(
            draw,
            transform,
            signal_control_plan,
            signal_event_report,
            signal_validation_report,
            fonts,
            layout.plot_rect,
        )

    clear_outside_plot_region(draw, layout)
    draw_title_band(draw, layout, fonts, timed, map_info, view_name="Spatial trajectory overview")
    draw_footer_legend(draw, layout, fonts, xy_path, timed, marker_dt=1.0)
    target = Path(output_path)
    return save_publication_image(image, target)


def plot_temporal_scenario(
    map_info: MapInfo,
    xy_path: XYPath,
    timed: TimedTrajectory,
    anchor_plan: AnchorPlan,
    output_path: str | Path,
    dt_marker: float = 1.0,
    *,
    signal_control_plan: SignalControlPlan | None = None,
    signal_event_report: SignalEventReport | None = None,
    signal_validation_report: SignalValidationReport | None = None,
) -> Path:
    points = publication_view_points(map_info, xy_path, anchor_plan)
    layout = publication_layout(aspect_ratio=point_cloud_aspect_ratio(points))
    fonts = publication_fonts()
    transform, size = build_transform(points, plot_rect=layout.plot_rect, canvas_size=layout.canvas_size)
    image = Image.new("RGB", size, BACKGROUND)
    draw = ImageDraw.Draw(image)
    draw_lane_layer(draw, transform, map_info, centerline_width=2, boundary_width=2, arrow_length=24)

    for index, actor in enumerate(timed.actors):
        color = actor_color(actor.actor_id, index)
        path = timed_actor_path(actor)
        if len(path) >= 2:
            screen_path = [transform(point) for point in path]
            draw.line(screen_path, fill=(255, 255, 255), width=9, joint="curve")
            draw.line(screen_path, fill=color, width=5, joint="curve")
            draw_actor_path_arrows(draw, transform, path, color)
        markers = sample_actor_time_markers(actor, dt_marker=dt_marker)
        label_positions: list[tuple[int, int]] = []
        for marker_index, marker in enumerate(markers):
            screen = transform((marker.x, marker.y))
            radius = 6 if actor.actor_id == "ego" else 5
            draw.ellipse((screen[0] - radius, screen[1] - radius, screen[0] + radius, screen[1] + radius), fill=color, outline=(0, 0, 0), width=1)
            label = temporal_marker_label(actor.actor_id, marker_index, len(markers), marker.t) if actor.actor_id in {"ego", "npc_attack"} else ""
            if label and _far_from_labels(screen, label_positions, min_distance=34):
                draw_text_callout(
                    draw,
                    (screen[0] + 9, screen[1] - 12),
                    label,
                    font=fonts.small,
                    text_color=color,
                    accent=color,
                    bounds=layout.plot_rect,
                    compact=True,
                )
                label_positions.append(screen)

    ix, iy = transform(xy_path.interaction_point)
    draw.ellipse((ix - 14, iy - 14, ix + 14, iy + 14), fill=(255, 255, 255), outline=(230, 159, 0), width=4)
    draw.ellipse((ix - 6, iy - 6, ix + 6, iy + 6), fill=(230, 159, 0), outline=ROAD_OUTLINE, width=1)
    draw_text_callout(
        draw,
        (ix + 18, iy - 34),
        "Interaction anchor",
        font=fonts.small,
        text_color=TEXT_PRIMARY,
        accent=(230, 159, 0),
        bounds=layout.plot_rect,
    )
    closest = find_closest_pair_with_time(timed)
    if closest is not None:
        risk_color = COLLISION_LINE if bool(timed.risk_metrics.get("collision", False)) else RISK_LINE
        first = transform(closest.first_point)
        second = transform(closest.second_point)
        draw.line([first, second], fill=(255, 255, 255), width=9)
        draw.line([first, second], fill=risk_color, width=5)
        label_x, label_y = risk_callout_position(
            first,
            second,
            layout,
            signal_aware=signal_control_plan is not None,
        )
        draw_text_callout(
            draw,
            (label_x, label_y),
            risk_callout_text(closest, timed),
            font=fonts.metric,
            text_color=risk_color,
            accent=risk_color,
            bounds=layout.plot_rect,
        )
    if signal_control_plan is not None:
        draw_signal_overlay(
            draw,
            transform,
            signal_control_plan,
            signal_event_report,
            signal_validation_report,
            fonts,
            layout.plot_rect,
        )
    clear_outside_plot_region(draw, layout)
    draw_title_band(draw, layout, fonts, timed, map_info, view_name=f"Temporal view | markers every {dt_marker:g} s")
    draw_footer_legend(draw, layout, fonts, xy_path, timed, marker_dt=dt_marker)

    target = Path(output_path)
    return save_publication_image(image, target)


def save_publication_image(image: Image.Image, output_path: str | Path) -> Path:
    target = Path(output_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    image.save(target, dpi=(300, 300), optimize=True)
    return target


def risk_callout_position(
    first: tuple[int, int],
    second: tuple[int, int],
    layout: PlotLayout,
    signal_aware: bool = False,
) -> tuple[int, int]:
    if signal_aware:
        return (layout.plot_rect[2] - 440, layout.plot_rect[3] - 96)
    return (
        int(round((first[0] + second[0]) / 2.0 + 8)),
        int(round((first[1] + second[1]) / 2.0 - 46)),
    )


def draw_lane_layer(
    draw: ImageDraw.ImageDraw,
    transform,
    map_info: MapInfo,
    centerline_width: int = 1,
    boundary_width: int = 2,
    arrow_length: int = 16,
    show_centerlines: bool = True,
) -> None:
    render_paths = lane_render_paths(map_info)
    surface_polygons = road_surface_render_polygons(map_info)
    if surface_polygons:
        for exterior, holes in surface_polygons:
            draw.polygon(
                [transform(point) for point in exterior],
                fill=ROAD_SURFACE,
                outline=ROAD_OUTLINE,
                width=max(boundary_width + 1, 3),
            )
            for hole in holes:
                draw.polygon([transform(point) for point in hole], fill=BACKGROUND)
                draw.line([transform(point) for point in hole], fill=ROAD_OUTLINE, width=max(boundary_width + 1, 3))
    else:
        for path in render_paths:
            if len(path.centerline) >= 2:
                draw.line(
                    [transform(point) for point in path.centerline],
                    fill=ROAD_SURFACE,
                    width=max(boundary_width * 5, 8),
                )

    for path in render_paths:
        if path.boundary_left:
            draw.line([transform(point) for point in path.boundary_left], fill=LANE_BOUNDARY, width=boundary_width)
        if path.boundary_right:
            draw.line([transform(point) for point in path.boundary_right], fill=LANE_BOUNDARY, width=boundary_width)
        if show_centerlines:
            draw.line([transform(point) for point in path.centerline], fill=LANE_CENTERLINE, width=centerline_width)

    for lane in lane_direction_arrow_lanes(map_info):
        lane_length = polyline_length(lane.centerline)
        if lane_length < 1.0:
            continue
        fractions = [0.5] if lane_length < 75.0 else [0.32, 0.68]
        if lane_length >= 145.0:
            fractions = [0.25, 0.5, 0.75]
        for fraction in fractions:
            sample = sample_polyline_with_direction(lane.centerline, fraction)
            if sample is None:
                continue
            position, direction = sample
            draw_direction_arrow(draw, transform, position, direction, arrow_length, LANE_ARROW, LANE_ARROW_OUTLINE)


def road_surface_render_polygons(
    map_info: MapInfo,
) -> list[tuple[list[tuple[float, float]], list[list[tuple[float, float]]]]]:
    """Return unified road exteriors and holes, including SUMO junction shapes."""

    geometry = road_surface_geometry(map_info)
    if geometry.is_empty:
        return []
    if geometry.geom_type == "Polygon":
        geometries = [geometry]
    elif geometry.geom_type == "MultiPolygon":
        geometries = list(geometry.geoms)
    else:
        geometries = [item for item in getattr(geometry, "geoms", []) if item.geom_type == "Polygon"]
    return [
        (
            [(float(x), float(y)) for x, y in polygon.exterior.coords],
            [[(float(x), float(y)) for x, y in interior.coords] for interior in polygon.interiors],
        )
        for polygon in geometries
    ]


def lane_direction_arrow_lanes(map_info: MapInfo) -> list:
    """Return representative lanes so dense maps do not become an arrow field."""
    if map_info.road_type != "roundabout":
        return list(map_info.lanes)

    ring_representatives: dict[int, object] = {}
    corridor_representatives: dict[str, object] = {}
    for lane in map_info.lanes:
        ring_match = re.match(r"^ring_(\d+)_\d+$", lane.lane_id)
        if ring_match:
            ring_representatives.setdefault(int(ring_match.group(1)), lane)
            continue
        corridor = re.sub(r"_\d+$", "", lane.lane_id)
        corridor_representatives.setdefault(corridor, lane)

    selected_ring: list = []
    segment_ids = sorted(ring_representatives)
    if segment_ids:
        stride = max(1, math.ceil(len(segment_ids) / 6))
        selected_ring = [ring_representatives[segment_id] for segment_id in segment_ids[::stride]][:6]

    approach_lanes = list(corridor_representatives.values())
    if len(approach_lanes) > 6:
        stride = max(1, math.ceil(len(approach_lanes) / 6))
        approach_lanes = approach_lanes[::stride][:6]
    return [*selected_ring, *approach_lanes]


def lane_render_paths(map_info: MapInfo) -> list[LaneRenderPath]:
    if map_info.road_type != "roundabout":
        return [_lane_to_render_path(lane) for lane in map_info.lanes]

    ring_groups: dict[int, list[tuple[int, object]]] = {}
    other_paths: list[LaneRenderPath] = []
    for lane in map_info.lanes:
        match = re.match(r"^ring_(\d+)_(\d+)$", lane.lane_id)
        if match:
            ring_groups.setdefault(int(match.group(2)), []).append((int(match.group(1)), lane))
        else:
            other_paths.append(_lane_to_render_path(lane))

    ring_paths: list[LaneRenderPath] = []
    for lane_index, segments in sorted(ring_groups.items()):
        ordered = [lane for _segment, lane in sorted(segments, key=lambda item: item[0])]
        boundaries = [lane_render_boundaries(lane) for lane in ordered]
        ring_paths.append(
            LaneRenderPath(
                lane_id=f"ring_lane_{lane_index}",
                centerline=_join_polylines([list(lane.centerline) for lane in ordered]),
                boundary_left=_join_polylines([left for left, _right, _fallback in boundaries]),
                boundary_right=_join_polylines([right for _left, right, _fallback in boundaries]),
            )
        )
    return [*ring_paths, *other_paths]


def _lane_to_render_path(lane) -> LaneRenderPath:
    left, right, _used_fallback = lane_render_boundaries(lane)
    return LaneRenderPath(
        lane_id=lane.lane_id,
        centerline=list(lane.centerline),
        boundary_left=left,
        boundary_right=right,
    )


def _join_polylines(polylines: list[list[tuple[float, float]]]) -> list[tuple[float, float]]:
    joined: list[tuple[float, float]] = []
    for polyline in polylines:
        for point in polyline:
            if not joined or point_distance(joined[-1], point) > 1e-6:
                joined.append(point)
    return joined


def lane_render_boundaries(
    lane,
    fallback_lane_width: float = 3.5,
) -> tuple[list[tuple[float, float]], list[tuple[float, float]], bool]:
    if len(lane.boundary_left) >= 2 and len(lane.boundary_right) >= 2:
        return list(lane.boundary_left), list(lane.boundary_right), False
    if len(lane.centerline) < 2:
        return list(lane.boundary_left), list(lane.boundary_right), False
    left, right = offset_centerline_boundaries(lane.centerline, fallback_lane_width / 2.0)
    return left, right, True


def offset_centerline_boundaries(
    centerline: list[tuple[float, float]],
    offset: float,
) -> tuple[list[tuple[float, float]], list[tuple[float, float]]]:
    left: list[tuple[float, float]] = []
    right: list[tuple[float, float]] = []
    for index, point in enumerate(centerline):
        if index == 0:
            other = centerline[1]
            tangent = (other[0] - point[0], other[1] - point[1])
        elif index == len(centerline) - 1:
            other = centerline[index - 1]
            tangent = (point[0] - other[0], point[1] - other[1])
        else:
            previous = centerline[index - 1]
            next_point = centerline[index + 1]
            tangent = (next_point[0] - previous[0], next_point[1] - previous[1])
        length = math.hypot(tangent[0], tangent[1])
        if length == 0:
            normal = (0.0, 0.0)
        else:
            normal = (-tangent[1] / length, tangent[0] / length)
        left.append((point[0] + normal[0] * offset, point[1] + normal[1] * offset))
        right.append((point[0] - normal[0] * offset, point[1] - normal[1] * offset))
    return left, right


def sample_polyline_with_direction(
    points: list[tuple[float, float]],
    fraction: float,
) -> tuple[tuple[float, float], tuple[float, float]] | None:
    if len(points) < 2:
        return None
    segment_lengths = [point_distance(first, second) for first, second in zip(points, points[1:])]
    total_length = sum(segment_lengths)
    if total_length == 0:
        return None
    target = total_length * max(0.0, min(1.0, fraction))
    travelled = 0.0
    for index, segment_length in enumerate(segment_lengths):
        if travelled + segment_length < target and index < len(segment_lengths) - 1:
            travelled += segment_length
            continue
        first = points[index]
        second = points[index + 1]
        ratio = 0.0 if segment_length == 0 else (target - travelled) / segment_length
        position = (first[0] + (second[0] - first[0]) * ratio, first[1] + (second[1] - first[1]) * ratio)
        direction = (second[0] - first[0], second[1] - first[1])
        direction_length = math.hypot(direction[0], direction[1])
        if direction_length == 0:
            return None
        return position, (direction[0] / direction_length, direction[1] / direction_length)
    return None


def draw_direction_arrow(
    draw: ImageDraw.ImageDraw,
    transform,
    position: tuple[float, float],
    direction: tuple[float, float],
    length_px: int,
    color: tuple[int, int, int],
    outline: tuple[int, int, int] | None = None,
) -> None:
    if outline is not None:
        _draw_arrow_stroke(draw, transform, position, direction, length_px, outline, width=3)
    _draw_arrow_stroke(draw, transform, position, direction, length_px, color, width=1)


def _draw_arrow_stroke(
    draw: ImageDraw.ImageDraw,
    transform,
    position: tuple[float, float],
    direction: tuple[float, float],
    length_px: int,
    color: tuple[int, int, int],
    width: int,
) -> None:
    center_x, center_y = transform(position)
    dx, dy = direction
    screen_direction = (dx, -dy)
    norm = math.hypot(screen_direction[0], screen_direction[1])
    if norm == 0:
        return
    ux = screen_direction[0] / norm
    uy = screen_direction[1] / norm
    half_length = length_px / 2.0
    tip = (center_x + ux * half_length, center_y + uy * half_length)
    tail = (center_x - ux * half_length, center_y - uy * half_length)
    head_length = max(4.0, length_px * 0.32)
    head_width = head_length * 0.7
    head_base = (tip[0] - ux * head_length, tip[1] - uy * head_length)
    px, py = -uy, ux
    left = (head_base[0] + px * head_width, head_base[1] + py * head_width)
    right = (head_base[0] - px * head_width, head_base[1] - py * head_width)
    draw.line([tail, tip], fill=color, width=width)
    draw.line([left, tip, right], fill=color, width=width)


def draw_actor_path_arrows(
    draw: ImageDraw.ImageDraw,
    transform,
    path: list[tuple[float, float]],
    color: tuple[int, int, int],
) -> None:
    if len(path) < 2:
        return
    fractions = [0.55] if polyline_length(path) < 80.0 else [0.4, 0.72]
    for fraction in fractions:
        sample = sample_polyline_with_direction(path, fraction)
        if sample is None:
            continue
        position, direction = sample
        draw_direction_arrow(draw, transform, position, direction, 16, color, (255, 255, 255))


def sample_actor_time_markers(actor, dt_marker: float = 1.0) -> list[TimeMarker]:
    if not actor.trajectory:
        return []
    dt_marker = max(dt_marker, 1e-6)
    start_t = actor.trajectory[0].t
    end_t = actor.trajectory[-1].t
    first_marker = math.ceil((start_t - 1e-6) / dt_marker) * dt_marker
    targets: list[float] = []
    target = first_marker
    while target <= end_t + 1e-6:
        targets.append(round(target, 6))
        target += dt_marker
    if not targets or abs(targets[0] - start_t) > dt_marker / 2.0:
        targets.insert(0, start_t)
    if abs(targets[-1] - end_t) > dt_marker / 2.0:
        targets.append(end_t)

    markers: list[TimeMarker] = []
    used_indices: set[int] = set()
    for target_t in targets:
        index, point = min(
            enumerate(actor.trajectory),
            key=lambda item: abs(item[1].t - target_t),
        )
        if index in used_indices:
            continue
        used_indices.add(index)
        markers.append(TimeMarker(actor.actor_id, round(point.t, 3), point.x, point.y, point.yaw))
    return markers


def timed_actor_path(actor) -> list[tuple[float, float]]:
    """Return the dense timed path used as the temporal plot's trajectory line."""
    return [(point.x, point.y) for point in actor.trajectory]


def temporal_marker_label(
    actor_id: str,
    marker_index: int,
    marker_count: int,
    t: float,
    label_every_s: float = 2.0,
    include_intermediate: bool = True,
) -> str:
    if marker_count <= 0:
        return ""
    if marker_index == 0:
        return f"{actor_id} start"
    if marker_index == marker_count - 1:
        return "end"
    if not include_intermediate:
        return ""
    label_every_s = max(label_every_s, 1e-6)
    nearest = round(t / label_every_s) * label_every_s
    if abs(t - nearest) <= 1e-3:
        return f"t={t:g}s"
    return ""


def draw_actor_time_markers(
    draw: ImageDraw.ImageDraw,
    transform,
    actor,
    color: tuple[int, int, int],
    dt_marker: float = 1.0,
    show_labels: bool = True,
    font: ImageFont.ImageFont | None = None,
) -> None:
    if not actor.trajectory:
        return
    markers = sample_actor_time_markers(actor, dt_marker)
    label_positions: list[tuple[int, int]] = []
    for index, marker in enumerate(markers):
        x, y = transform((marker.x, marker.y))
        radius = 5
        label = temporal_marker_label(
            actor.actor_id,
            index,
            len(markers),
            marker.t,
            label_every_s=2.0,
            include_intermediate=False,
        ) if show_labels else ""
        label_y = y + 7 if actor.actor_id == "ego" else y - 18
        draw.ellipse((x - radius, y - radius, x + radius, y + radius), fill=TIME_MARKER_FILL, outline=color, width=2)
        if index == 0:
            draw.ellipse((x - 7, y - 7, x + 7, y + 7), fill=color, outline=(0, 0, 0), width=1)
            if label:
                draw.text((x + 7, label_y), label, fill=color, font=font)
        elif index == len(markers) - 1:
            draw.rectangle((x - 6, y - 6, x + 6, y + 6), fill=TIME_MARKER_FILL, outline=color, width=2)
            if label:
                draw.text((x + 7, label_y), label, fill=color, font=font)
        elif label and _far_from_labels((x, y), label_positions, min_distance=42):
            draw.text((x + 7, label_y), label, fill=color, font=font)
            label_positions.append((x, y))


def _far_from_labels(point: tuple[int, int], labels: list[tuple[int, int]], min_distance: float) -> bool:
    return all(math.hypot(point[0] - label[0], point[1] - label[1]) >= min_distance for label in labels)


def find_closest_pair_with_time(timed: TimedTrajectory) -> ClosestPairWithTime | None:
    preferred = _preferred_risk_pair(timed)
    if preferred is None:
        if len(timed.actors) < 2:
            return None
        first_actor, second_actor = timed.actors[0], timed.actors[1]
    else:
        first_actor, second_actor = preferred
    best: ClosestPairWithTime | None = None
    best_distance = float("inf")
    for first in first_actor.trajectory:
        for second in second_actor.trajectory:
            if abs(first.t - second.t) > timed.dt / 2.0:
                continue
            distance = point_distance((first.x, first.y), (second.x, second.y))
            if distance < best_distance:
                best_distance = distance
                best = ClosestPairWithTime(
                    first_actor_id=first_actor.actor_id,
                    second_actor_id=second_actor.actor_id,
                    first_point=(first.x, first.y),
                    second_point=(second.x, second.y),
                    t=round((first.t + second.t) / 2.0, 3),
                    distance=round(distance, 3),
                )
    return best


def _preferred_risk_pair(timed: TimedTrajectory):
    ego = next((actor for actor in timed.actors if actor.actor_id == "ego"), None)
    attack = next((actor for actor in timed.actors if actor.actor_id == "npc_attack"), None)
    if ego is not None and attack is not None:
        return ego, attack
    return None


def risk_callout_text(closest: ClosestPairWithTime, timed: TimedTrajectory) -> str:
    distance = timed.risk_metrics.get("min_distance")
    try:
        distance_value = float(distance)
    except (TypeError, ValueError):
        distance_value = closest.distance
    if not math.isfinite(distance_value) or distance_value >= 900:
        distance_value = closest.distance
    ttc = timed.risk_metrics.get("actual_min_ttc")
    ttc_text = "N/A" if ttc is None else f"{float(ttc):.2f} s"
    return f"d_min = {distance_value:.2f} m  |  t = {closest.t:.1f} s  |  TTC = {ttc_text}"


def draw_text_callout(
    draw: ImageDraw.ImageDraw,
    position: tuple[int, int],
    text: str,
    *,
    font: ImageFont.ImageFont,
    text_color: tuple[int, int, int],
    accent: tuple[int, int, int],
    bounds: tuple[int, int, int, int],
    compact: bool = False,
) -> tuple[int, int, int, int]:
    padding_x = 7 if compact else 12
    padding_y = 4 if compact else 8
    text_box = draw.textbbox((0, 0), text, font=font)
    width = text_box[2] - text_box[0] + padding_x * 2 + 5
    height = text_box[3] - text_box[1] + padding_y * 2
    x = max(bounds[0] + 4, min(int(position[0]), bounds[2] - width - 4))
    y = max(bounds[1] + 4, min(int(position[1]), bounds[3] - height - 4))
    box = (x, y, x + width, y + height)
    shadow = (box[0] + 3, box[1] + 3, box[2] + 3, box[3] + 3)
    draw.rounded_rectangle(shadow, radius=7, fill=(224, 227, 230))
    draw.rounded_rectangle(box, radius=7, fill=(255, 255, 255), outline=PANEL_BORDER, width=1)
    draw.rounded_rectangle((x, y, x + 5, y + height), radius=3, fill=accent)
    draw.text((x + padding_x + 5, y + padding_y - text_box[1]), text, fill=text_color, font=font)
    return box


def draw_title_band(
    draw: ImageDraw.ImageDraw,
    layout: PlotLayout,
    fonts: PlotFonts,
    timed: TimedTrajectory,
    map_info: MapInfo,
    *,
    view_name: str,
) -> None:
    left, top, right, bottom = layout.title_rect
    title = timed.scenario_type.replace("_", " ").title()
    draw.text((left, top), title, fill=TEXT_PRIMARY, font=fonts.title)
    subtitle = f"{view_name}   |   map: {map_info.map_id}"
    subtitle_box = draw.textbbox((0, 0), subtitle, font=fonts.subtitle)
    draw.text((right - (subtitle_box[2] - subtitle_box[0]), top + 7), subtitle, fill=TEXT_SECONDARY, font=fonts.subtitle)
    draw.line([(left, bottom), (right, bottom)], fill=PANEL_BORDER, width=2)


def draw_footer_legend(
    draw: ImageDraw.ImageDraw,
    layout: PlotLayout,
    fonts: PlotFonts,
    xy_path: XYPath,
    timed: TimedTrajectory,
    marker_dt: float,
) -> None:
    left, top, right, bottom = layout.footer_rect
    draw.rounded_rectangle((left, top, right, bottom), radius=12, fill=(255, 255, 255), outline=PANEL_BORDER, width=2)
    draw.text((left + 20, top + 14), "Actors", fill=TEXT_PRIMARY, font=fonts.metric)
    actor_area_right = right - 540
    x = left + 110
    y = top + 14
    line_height = 36
    for index, actor in enumerate(xy_path.actors):
        label = actor.actor_id
        text_box = draw.textbbox((0, 0), label, font=fonts.body)
        item_width = 42 + (text_box[2] - text_box[0]) + 24
        if x + item_width > actor_area_right:
            x = left + 110
            y += line_height
        color = actor_color(actor.actor_id, index)
        draw.line([(x, y + 12), (x + 28, y + 12)], fill=(255, 255, 255), width=9)
        draw.line([(x, y + 12), (x + 28, y + 12)], fill=color, width=6)
        draw.text((x + 36, y), label, fill=TEXT_PRIMARY, font=fonts.body)
        x += item_width

    separator_x = right - 510
    draw.line([(separator_x, top + 16), (separator_x, bottom - 16)], fill=PANEL_BORDER, width=2)
    risk = timed.risk_metrics
    min_distance = _format_metric(risk.get("min_distance"), "m")
    ttc = _format_metric(risk.get("actual_min_ttc"), "s")
    collision = "yes" if bool(risk.get("collision", False)) else "no"
    draw.text((separator_x + 24, top + 14), "Interaction metrics", fill=TEXT_PRIMARY, font=fonts.metric)
    draw.text(
        (separator_x + 24, top + 54),
        f"d_min  {min_distance}     TTC  {ttc}     collision  {collision}",
        fill=TEXT_SECONDARY,
        font=fonts.body,
    )
    draw.text(
        (separator_x + 24, top + 90),
        f"time markers every {marker_dt:g} s",
        fill=TEXT_SECONDARY,
        font=fonts.small,
    )


def _format_metric(value, unit: str) -> str:
    if value is None:
        return "N/A"
    try:
        number = float(value)
    except (TypeError, ValueError):
        return "N/A"
    if not math.isfinite(number) or number >= 900:
        return "N/A"
    return f"{number:.2f} {unit}"


def draw_legend(draw: ImageDraw.ImageDraw, xy_path: XYPath, timed: TimedTrajectory, marker_dt: float) -> None:
    x0, y0 = 18, 42
    line_height = 18
    actor_count = min(len(xy_path.actors), 7)
    box_height = 38 + actor_count * line_height
    draw.rectangle((x0 - 8, y0 - 8, 310, y0 + box_height), fill=(255, 255, 255), outline=(210, 210, 210))
    draw.text((x0, y0), f"time marker: {marker_dt:g}s", fill=(0, 0, 0))
    y = y0 + line_height
    for index, actor in enumerate(xy_path.actors[:7]):
        color = actor_color(actor.actor_id, index)
        draw.line([(x0, y + 7), (x0 + 18, y + 7)], fill=color, width=4)
        draw.text((x0 + 24, y), actor.actor_id, fill=(0, 0, 0))
        y += line_height
    risk = timed.risk_metrics
    if risk:
        summary = f"min={risk.get('min_distance', '?')}m ttc={risk.get('actual_min_ttc', '?')}"
        draw.text((x0, y), summary, fill=(0, 0, 0))


def actor_color(actor_id: str, index: int = 0) -> tuple[int, int, int]:
    return ACTOR_COLORS.get(actor_id, FALLBACK_PALETTE[index % len(FALLBACK_PALETTE)])


def collect_plot_points(map_info: MapInfo, xy_path: XYPath, anchor_plan: AnchorPlan) -> list[tuple[float, float]]:
    points: list[tuple[float, float]] = []
    for lane in map_info.lanes:
        points.extend(lane.centerline)
        boundary_left, boundary_right, _used_fallback = lane_render_boundaries(lane)
        points.extend(boundary_left)
        points.extend(boundary_right)
    for actor in xy_path.actors:
        points.extend((point.x, point.y) for point in actor.points)
    points.append(xy_path.interaction_point)
    lanes = map_info.lane_by_id()
    for anchors in anchor_plan.anchors.values():
        for anchor in anchors:
            point, _yaw = frenet_to_cartesian(lanes[anchor.lane_id].centerline, anchor.s, anchor.l)
            points.append(point)
    return points


def publication_view_points(
    map_info: MapInfo,
    xy_path: XYPath,
    anchor_plan: AnchorPlan,
) -> list[tuple[float, float]]:
    full_points = collect_plot_points(map_info, xy_path, anchor_plan)
    linear_road_types = {"multi_lane_straight", "freeway_mainline", "freeway_ramp", "curve_road"}
    actor_points = [(point.x, point.y) for actor in xy_path.actors for point in actor.points]
    if map_info.road_type not in linear_road_types or not actor_points:
        return full_points

    focus_points = [*actor_points, xy_path.interaction_point]
    xs = [point[0] for point in focus_points]
    ys = [point[1] for point in focus_points]
    span_x = max(max(xs) - min(xs), 1.0)
    span_y = max(max(ys) - min(ys), 1.0)
    margin = max(10.0, 0.08 * max(span_x, span_y))
    focus_points.extend(
        [
            (min(xs) - margin, min(ys) - margin),
            (max(xs) + margin, max(ys) + margin),
        ]
    )
    return focus_points


def point_cloud_aspect_ratio(points: list[tuple[float, float]]) -> float:
    if not points:
        return 1.0
    xs = [point[0] for point in points]
    ys = [point[1] for point in points]
    return (max(xs) - min(xs)) / max(max(ys) - min(ys), 1.0)


def clear_outside_plot_region(draw: ImageDraw.ImageDraw, layout: PlotLayout) -> None:
    width, height = layout.canvas_size
    left, top, right, bottom = layout.plot_rect
    draw.rectangle((0, 0, width, top - 1), fill=BACKGROUND)
    draw.rectangle((0, bottom + 1, width, height), fill=BACKGROUND)
    draw.rectangle((0, top, left - 1, bottom), fill=BACKGROUND)
    draw.rectangle((right + 1, top, width, bottom), fill=BACKGROUND)


def build_transform(
    points: list[tuple[float, float]],
    width: int = 1400,
    height: int = 760,
    padding: int = 50,
    *,
    plot_rect: tuple[int, int, int, int] | None = None,
    canvas_size: tuple[int, int] | None = None,
):
    if canvas_size is not None:
        width, height = canvas_size
    if plot_rect is None:
        plot_left, plot_top, plot_right, plot_bottom = padding, padding, width - padding, height - padding
    else:
        plot_left, plot_top, plot_right, plot_bottom = plot_rect
    min_x = min(point[0] for point in points)
    max_x = max(point[0] for point in points)
    min_y = min(point[1] for point in points)
    max_y = max(point[1] for point in points)
    span_x = max(max_x - min_x, 1.0)
    span_y = max(max_y - min_y, 1.0)
    plot_width = max(plot_right - plot_left, 1)
    plot_height = max(plot_bottom - plot_top, 1)
    scale = min(plot_width / span_x, plot_height / span_y)
    used_width = span_x * scale
    used_height = span_y * scale
    offset_x = plot_left + (plot_width - used_width) / 2.0
    offset_y = plot_top + (plot_height - used_height) / 2.0

    def transform(point: tuple[float, float]) -> tuple[int, int]:
        x = int(round((point[0] - min_x) * scale + offset_x))
        y = int(round((max_y - point[1]) * scale + offset_y))
        return x, y

    return transform, (width, height)


def closest_pair(timed: TimedTrajectory):
    closest = find_closest_pair_with_time(timed)
    if closest is None:
        return None
    return closest.first_point, closest.second_point


def polyline_length(points: list[tuple[float, float]]) -> float:
    return sum(point_distance(first, second) for first, second in zip(points, points[1:]))


def point_distance(first: tuple[float, float], second: tuple[float, float]) -> float:
    return math.hypot(second[0] - first[0], second[1] - first[1])
