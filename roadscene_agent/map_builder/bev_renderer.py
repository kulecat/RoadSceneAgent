"""Render a high-resolution BEV preview from MapInfo geometry."""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path

from PIL import Image, ImageDraw
from shapely.geometry import GeometryCollection, MultiPolygon, Polygon
from shapely.ops import unary_union

from roadscene_agent.map_builder.sumo_net_parser import parse_sumo_net
from roadscene_agent.road_rag.schemas import MapInfo

PROJECT_ROOT = Path(__file__).resolve().parents[2]

LANE_COLORS = {
    "left_turn": (245, 168, 70),
    "right_turn": (210, 140, 80),
    "straight": (80, 150, 245),
    "cut_in": (235, 90, 90),
    "merge": (115, 190, 105),
    "crosswalk": (245, 245, 245),
    "unknown": (180, 180, 180),
}

BACKGROUND_COLOR = (232, 232, 232)
ROAD_FILL_COLOR = (255, 255, 255)
ROAD_BOUNDARY_COLOR = (0, 0, 0)
LANE_DIVIDER_COLOR = (155, 155, 155)
OPPOSING_DIVIDER_OUTLINE_COLOR = (30, 30, 30)
OPPOSING_DIVIDER_COLOR = (230, 185, 35)
MEDIAN_COLOR = (218, 218, 218)
ARROW_COLOR = (35, 35, 35)
CENTER_POINT_COLOR = (35, 35, 35)
ROAD_SURFACE_GAP_CLOSE_M = 0.35
LANE_DIVIDER_MATCH_THRESHOLD_M = 1.2
MEDIAN_BOUNDARY_MATCH_THRESHOLD_M = 12.0
MEDIAN_MIN_GAP_M = 2.0


@dataclass(frozen=True)
class BoundaryCandidate:
    lane_id: str
    centerline: list[tuple[float, float]]
    points: list[tuple[float, float]]
    side: str


@dataclass(frozen=True)
class ClassifiedDivider:
    points: list[tuple[float, float]]
    relation: str


def collect_points(map_info: MapInfo) -> list[tuple[float, float]]:
    points: list[tuple[float, float]] = []
    for lane in map_info.lanes:
        points.extend(lane.centerline)
        points.extend(lane.boundary_left)
        points.extend(lane.boundary_right)
    for polygon in junction_polygon_points(map_info):
        points.extend(polygon)
    return points


def compute_canvas(
    points: list[tuple[float, float]],
    long_side: int,
    min_side: int,
    padding: int,
) -> tuple[int, int, float, tuple[float, float, float, float]]:
    min_x = min(point[0] for point in points)
    max_x = max(point[0] for point in points)
    min_y = min(point[1] for point in points)
    max_y = max(point[1] for point in points)

    span_x = max(max_x - min_x, 1.0)
    span_y = max(max_y - min_y, 1.0)
    aspect = span_x / span_y

    if aspect >= 1.0:
        width = long_side
        height = max(min_side, int(round(long_side / aspect)))
    else:
        height = long_side
        width = max(min_side, int(round(long_side * aspect)))

    width = max(width, padding * 2 + 1)
    height = max(height, padding * 2 + 1)
    scale = min((width - 2 * padding) / span_x, (height - 2 * padding) / span_y)
    return width, height, scale, (min_x, min_y, max_x, max_y)


def focused_render_points(map_info: MapInfo, points: list[tuple[float, float]]) -> list[tuple[float, float]]:
    if map_info.road_type not in {"four_way_intersection", "t_intersection"} or not points:
        return points

    min_x = min(point[0] for point in points)
    max_x = max(point[0] for point in points)
    min_y = min(point[1] for point in points)
    max_y = max(point[1] for point in points)
    center = intersection_focus_center(map_info, points)
    full_span = max(max_x - min_x, max_y - min_y, 1.0)
    radius = max(26.0, full_span * 0.34)

    focused = [
        point
        for point in points
        if abs(point[0] - center[0]) <= radius and abs(point[1] - center[1]) <= radius
    ]
    if len(focused) < 8:
        return points
    return focused


def intersection_focus_center(
    map_info: MapInfo,
    fallback_points: list[tuple[float, float]],
) -> tuple[float, float]:
    polygons = junction_polygon_points(map_info)
    polygon_points = [point for polygon in polygons for point in polygon]
    if polygon_points:
        xs = [point[0] for point in polygon_points]
        ys = [point[1] for point in polygon_points]
        return (sum(xs) / len(xs), sum(ys) / len(ys))

    min_x = min(point[0] for point in fallback_points)
    max_x = max(point[0] for point in fallback_points)
    min_y = min(point[1] for point in fallback_points)
    max_y = max(point[1] for point in fallback_points)
    return ((min_x + max_x) / 2.0, (min_y + max_y) / 2.0)


def lane_polygon_points(map_info: MapInfo) -> list[list[tuple[float, float]]]:
    polygons: list[list[tuple[float, float]]] = []
    for lane in map_info.lanes:
        if not lane.boundary_left or not lane.boundary_right:
            continue
        points = list(lane.boundary_left) + list(reversed(lane.boundary_right))
        if len(points) >= 3:
            polygons.append(points)
    return polygons


def junction_polygon_points(map_info: MapInfo) -> list[list[tuple[float, float]]]:
    net_path = resolve_asset_path(map_info.files.sumo_net)
    if net_path is None or not net_path.exists():
        return []

    network = parse_sumo_net(net_path)
    kept_lane_ids = {lane.lane_id for lane in map_info.lanes}
    kept_edge_ids = {
        network.lanes[lane_id].edge_id
        for lane_id in kept_lane_ids
        if lane_id in network.lanes
    }
    kept_junction_ids = set()
    for edge_id in kept_edge_ids:
        edge = network.public_edges.get(edge_id)
        if edge is None:
            continue
        if edge.from_node:
            kept_junction_ids.add(edge.from_node)
        if edge.to_node:
            kept_junction_ids.add(edge.to_node)

    polygons: list[list[tuple[float, float]]] = []
    for junction in network.junctions.values():
        if len(junction.shape) < 3:
            continue
        uses_kept_lane = bool(set(junction.incoming_lanes) & kept_lane_ids)
        uses_kept_junction = junction.junction_id in kept_junction_ids
        if uses_kept_lane or uses_kept_junction:
            polygons.append(junction.shape)
    return polygons


def resolve_asset_path(value: str | None) -> Path | None:
    if not value:
        return None

    path = Path(value)
    if path.is_absolute():
        return path

    project_path = PROJECT_ROOT / path
    if project_path.exists():
        return project_path

    cwd_path = Path.cwd() / path
    if cwd_path.exists():
        return cwd_path

    return project_path


def road_surface_geometry(map_info: MapInfo):
    polygons = []
    for points in lane_polygon_points(map_info) + junction_polygon_points(map_info):
        polygon = Polygon(points)
        if not polygon.is_valid:
            polygon = polygon.buffer(0)
        if not polygon.is_empty and polygon.area > 0:
            polygons.append(polygon)

    if not polygons:
        return GeometryCollection()

    surface = unary_union(polygons)
    if ROAD_SURFACE_GAP_CLOSE_M > 0 and not surface.is_empty:
        closed_surface = surface.buffer(ROAD_SURFACE_GAP_CLOSE_M).buffer(-ROAD_SURFACE_GAP_CLOSE_M)
        if not closed_surface.is_empty:
            return closed_surface
    return surface


def lane_divider_polylines(map_info: MapInfo, threshold_m: float = LANE_DIVIDER_MATCH_THRESHOLD_M):
    return [divider.points for divider in classified_lane_divider_polylines(map_info, threshold_m)]


def classified_lane_divider_polylines(
    map_info: MapInfo,
    threshold_m: float = LANE_DIVIDER_MATCH_THRESHOLD_M,
) -> list[ClassifiedDivider]:
    candidates = boundary_candidates(map_info)

    dividers: list[ClassifiedDivider] = []
    seen: set[tuple[tuple[float, float], ...]] = set()
    for index, first in enumerate(candidates):
        for second in candidates[index + 1 :]:
            if first.lane_id == second.lane_id:
                continue
            if not boundaries_overlap(first.points, second.points, threshold_m):
                continue
            divider = average_polylines(first.points, second.points)
            key = canonical_polyline_key(divider)
            if key in seen:
                continue
            seen.add(key)
            relation = "opposing" if centerlines_are_opposing(first.centerline, second.centerline) else "same_direction"
            dividers.append(ClassifiedDivider(points=divider, relation=relation))
    return dividers


def boundary_candidates(map_info: MapInfo) -> list[BoundaryCandidate]:
    candidates: list[BoundaryCandidate] = []
    for lane in map_info.lanes:
        if len(lane.boundary_left) >= 2:
            candidates.append(BoundaryCandidate(lane.lane_id, lane.centerline, lane.boundary_left, "left"))
        if len(lane.boundary_right) >= 2:
            candidates.append(BoundaryCandidate(lane.lane_id, lane.centerline, lane.boundary_right, "right"))
    return candidates


def median_polygons(
    map_info: MapInfo,
    threshold_m: float = MEDIAN_BOUNDARY_MATCH_THRESHOLD_M,
    min_gap_m: float = MEDIAN_MIN_GAP_M,
) -> list[list[tuple[float, float]]]:
    tags = set(map_info.tags)
    if "median" not in tags and "divided" not in tags:
        return []

    candidates = boundary_candidates(map_info)
    best_pair: tuple[BoundaryCandidate, BoundaryCandidate, float] | None = None
    for index, first in enumerate(candidates):
        for second in candidates[index + 1 :]:
            if first.lane_id == second.lane_id:
                continue
            if not centerlines_are_opposing(first.centerline, second.centerline):
                continue
            if not boundaries_face_each_other(first, second):
                continue
            gap = mean_boundary_gap(first.points, second.points)
            if gap < min_gap_m or gap > threshold_m:
                continue
            if best_pair is None or gap < best_pair[2]:
                best_pair = (first, second, gap)

    if best_pair is None:
        return []

    first_samples, second_samples = aligned_polyline_samples(best_pair[0].points, best_pair[1].points, count=32)
    polygon = first_samples + list(reversed(second_samples))
    return [polygon] if len(polygon) >= 3 else []


def boundaries_overlap(
    first: list[tuple[float, float]],
    second: list[tuple[float, float]],
    threshold_m: float,
) -> bool:
    first_length = polyline_length(first)
    second_length = polyline_length(second)
    if min(first_length, second_length) < 3.0:
        return False

    samples = resample_polyline(first, count=7)
    direct_distances = [point_to_polyline_distance(point, second) for point in samples]
    reversed_distances = [point_to_polyline_distance(point, list(reversed(second))) for point in samples]
    mean_distance = min(sum(direct_distances), sum(reversed_distances)) / len(samples)
    return mean_distance <= threshold_m


def mean_boundary_gap(
    first: list[tuple[float, float]],
    second: list[tuple[float, float]],
    count: int = 9,
) -> float:
    first_samples, second_samples = aligned_polyline_samples(first, second, count)
    return sum(point_distance(a, b) for a, b in zip(first_samples, second_samples)) / len(first_samples)


def aligned_polyline_samples(
    first: list[tuple[float, float]],
    second: list[tuple[float, float]],
    count: int,
) -> tuple[list[tuple[float, float]], list[tuple[float, float]]]:
    first_samples = resample_polyline(first, count)
    second_direct = resample_polyline(second, count)
    second_reversed = resample_polyline(list(reversed(second)), count)
    direct_distance = sum(point_distance(a, b) for a, b in zip(first_samples, second_direct))
    reversed_distance = sum(point_distance(a, b) for a, b in zip(first_samples, second_reversed))
    return first_samples, second_reversed if reversed_distance < direct_distance else second_direct


def boundaries_face_each_other(first: BoundaryCandidate, second: BoundaryCandidate, count: int = 7) -> bool:
    first_boundary = resample_polyline(first.points, count)
    first_center = resample_polyline(first.centerline, count)
    second_boundary_direct = resample_polyline(second.points, count)
    second_boundary_reversed = resample_polyline(list(reversed(second.points)), count)
    second_center_direct = resample_polyline(second.centerline, count)
    second_center_reversed = resample_polyline(list(reversed(second.centerline)), count)
    direct_distance = sum(point_distance(a, b) for a, b in zip(first_boundary, second_boundary_direct))
    reversed_distance = sum(point_distance(a, b) for a, b in zip(first_boundary, second_boundary_reversed))

    if reversed_distance < direct_distance:
        second_boundary = second_boundary_reversed
        second_center = second_center_reversed
    else:
        second_boundary = second_boundary_direct
        second_center = second_center_direct

    facing_samples = 0
    valid_samples = 0
    for first_boundary_point, first_center_point, second_boundary_point, second_center_point in zip(
        first_boundary,
        first_center,
        second_boundary,
        second_center,
    ):
        first_side_vector = (
            first_boundary_point[0] - first_center_point[0],
            first_boundary_point[1] - first_center_point[1],
        )
        second_side_vector = (
            second_boundary_point[0] - second_center_point[0],
            second_boundary_point[1] - second_center_point[1],
        )
        between_vector = (
            second_boundary_point[0] - first_boundary_point[0],
            second_boundary_point[1] - first_boundary_point[1],
        )
        if vector_length(first_side_vector) == 0 or vector_length(second_side_vector) == 0 or vector_length(between_vector) == 0:
            continue
        valid_samples += 1
        first_faces_second = dot_normalized(first_side_vector, between_vector) > 0.35
        second_faces_first = dot_normalized(second_side_vector, (-between_vector[0], -between_vector[1])) > 0.35
        if first_faces_second and second_faces_first:
            facing_samples += 1

    return valid_samples > 0 and facing_samples / valid_samples >= 0.65


def average_polylines(
    first: list[tuple[float, float]],
    second: list[tuple[float, float]],
    count: int = 16,
) -> list[tuple[float, float]]:
    first_samples, second_samples = aligned_polyline_samples(first, second, count)
    return [
        (round((a[0] + b[0]) / 2.0, 3), round((a[1] + b[1]) / 2.0, 3))
        for a, b in zip(first_samples, second_samples)
    ]


def canonical_polyline_key(points: list[tuple[float, float]]) -> tuple[tuple[float, float], ...]:
    rounded = tuple((round(point[0], 1), round(point[1], 1)) for point in points)
    reversed_rounded = tuple(reversed(rounded))
    return min(rounded, reversed_rounded)


def resample_polyline(points: list[tuple[float, float]], count: int) -> list[tuple[float, float]]:
    if count <= 1 or len(points) == 1:
        return [points[0]]

    distances = [0.0]
    for first, second in zip(points, points[1:]):
        distances.append(distances[-1] + point_distance(first, second))

    total = distances[-1]
    if total == 0:
        return [points[0] for _ in range(count)]

    samples: list[tuple[float, float]] = []
    segment_index = 0
    for sample_index in range(count):
        target = total * sample_index / (count - 1)
        while segment_index < len(distances) - 2 and distances[segment_index + 1] < target:
            segment_index += 1
        start_distance = distances[segment_index]
        end_distance = distances[segment_index + 1]
        start = points[segment_index]
        end = points[segment_index + 1]
        ratio = 0.0 if end_distance == start_distance else (target - start_distance) / (end_distance - start_distance)
        samples.append((start[0] + (end[0] - start[0]) * ratio, start[1] + (end[1] - start[1]) * ratio))
    return samples


def point_to_polyline_distance(point: tuple[float, float], polyline: list[tuple[float, float]]) -> float:
    return min(point_to_segment_distance(point, first, second) for first, second in zip(polyline, polyline[1:]))


def point_to_segment_distance(
    point: tuple[float, float],
    start: tuple[float, float],
    end: tuple[float, float],
) -> float:
    dx = end[0] - start[0]
    dy = end[1] - start[1]
    if dx == 0 and dy == 0:
        return point_distance(point, start)
    ratio = ((point[0] - start[0]) * dx + (point[1] - start[1]) * dy) / (dx * dx + dy * dy)
    ratio = max(0.0, min(1.0, ratio))
    projected = (start[0] + ratio * dx, start[1] + ratio * dy)
    return point_distance(point, projected)


def polyline_length(points: list[tuple[float, float]]) -> float:
    return sum(point_distance(first, second) for first, second in zip(points, points[1:]))


def point_distance(first: tuple[float, float], second: tuple[float, float]) -> float:
    return math.hypot(second[0] - first[0], second[1] - first[1])


def vector_length(vector: tuple[float, float]) -> float:
    return math.hypot(vector[0], vector[1])


def dot_normalized(first: tuple[float, float], second: tuple[float, float]) -> float:
    first_length = vector_length(first)
    second_length = vector_length(second)
    if first_length == 0 or second_length == 0:
        return 0.0
    return (first[0] * second[0] + first[1] * second[1]) / (first_length * second_length)


def centerlines_are_opposing(
    first: list[tuple[float, float]],
    second: list[tuple[float, float]],
    threshold: float = -0.25,
) -> bool:
    first_vector = centerline_direction(first)
    second_vector = centerline_direction(second)
    if first_vector is None or second_vector is None:
        return False
    return first_vector[0] * second_vector[0] + first_vector[1] * second_vector[1] < threshold


def centerline_direction(points: list[tuple[float, float]]) -> tuple[float, float] | None:
    if len(points) < 2:
        return None
    start = points[0]
    end = points[-1]
    dx = end[0] - start[0]
    dy = end[1] - start[1]
    length = math.hypot(dx, dy)
    if length == 0:
        return None
    return (dx / length, dy / length)


def sample_point_and_direction(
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
) -> None:
    center_x, center_y = transform(position)
    dx, dy = direction
    screen_direction = (dx, -dy)
    norm = math.hypot(screen_direction[0], screen_direction[1])
    if norm == 0:
        return
    ux = screen_direction[0] / norm
    uy = screen_direction[1] / norm
    px = -uy
    py = ux
    half_length = length_px / 2.0
    half_width = length_px * 0.26
    tip = (center_x + ux * half_length, center_y + uy * half_length)
    tail = (center_x - ux * half_length, center_y - uy * half_length)
    left = (tail[0] + px * half_width, tail[1] + py * half_width)
    right = (tail[0] - px * half_width, tail[1] - py * half_width)
    draw.polygon([tip, left, right], fill=color)


def iter_polygons(geometry):
    if geometry.is_empty:
        return
    if isinstance(geometry, Polygon):
        yield geometry
        return
    if isinstance(geometry, MultiPolygon):
        yield from geometry.geoms
        return
    if hasattr(geometry, "geoms"):
        for item in geometry.geoms:
            yield from iter_polygons(item)


def render_bev(
    map_info: MapInfo,
    output_path: str | Path,
    padding: int = 128,
    long_side: int = 3000,
    min_side: int = 1400,
    draw_centerlines: bool = False,
    draw_lane_dividers: bool = True,
    draw_direction_arrows: bool = True,
    draw_medians: bool = True,
    draw_vertices: bool = False,
    draw_holes: bool | None = None,
    focus_mode: str = "auto",
) -> Path:
    points = collect_points(map_info)
    if not points:
        raise ValueError("Cannot render BEV for a map with no lane centerline points.")
    if draw_holes is None:
        draw_holes = map_info.road_type == "roundabout"

    canvas_points = focused_render_points(map_info, points) if focus_mode == "auto" else points
    width, height, scale, bounds = compute_canvas(canvas_points, long_side, min_side, padding)
    min_x, min_y, _max_x, max_y = bounds
    boundary_width = max(3, int(round(scale * 0.22)))
    divider_width = max(2, int(round(scale * 0.09)))
    opposing_divider_width = max(divider_width + 2, int(round(scale * 0.18)))
    centerline_width = max(2, int(round(scale * 0.14)))
    vertex_radius = max(2, int(round(scale * 0.18)))
    arrow_length = max(18, min(44, int(round(scale * 2.1))))

    def transform(point: tuple[float, float]) -> tuple[int, int]:
        x = int(round((point[0] - min_x) * scale + padding))
        y = int(round((max_y - point[1]) * scale + padding))
        return x, y

    image = Image.new("RGB", (width, height), BACKGROUND_COLOR)
    draw = ImageDraw.Draw(image)

    road_surface = road_surface_geometry(map_info)
    surface_drawn = False
    for polygon in iter_polygons(road_surface):
        exterior = [transform(point) for point in polygon.exterior.coords]
        if len(exterior) >= 3:
            draw.polygon(exterior, fill=ROAD_FILL_COLOR)
            surface_drawn = True
        if draw_holes:
            for interior in polygon.interiors:
                hole = [transform(point) for point in interior.coords]
                if len(hole) >= 3:
                    draw.polygon(hole, fill=BACKGROUND_COLOR)

    if not surface_drawn:
        for points in lane_polygon_points(map_info):
            draw.polygon([transform(point) for point in points], fill=ROAD_FILL_COLOR)

    for polygon in iter_polygons(road_surface):
        exterior = [transform(point) for point in polygon.exterior.coords]
        if len(exterior) >= 2:
            draw.line(exterior, fill=ROAD_BOUNDARY_COLOR, width=boundary_width, joint="curve")
        if draw_holes:
            for interior in polygon.interiors:
                hole = [transform(point) for point in interior.coords]
                if len(hole) >= 2:
                    draw.line(hole, fill=ROAD_BOUNDARY_COLOR, width=boundary_width, joint="curve")

    if draw_medians:
        for polygon in median_polygons(map_info):
            points = [transform(point) for point in polygon]
            if len(points) >= 3:
                draw.polygon(points, fill=MEDIAN_COLOR)
                draw.line(points + [points[0]], fill=ROAD_BOUNDARY_COLOR, width=max(1, divider_width), joint="curve")

    if draw_lane_dividers:
        for divider in classified_lane_divider_polylines(map_info):
            points = [transform(point) for point in divider.points]
            if len(points) >= 2:
                if divider.relation == "opposing":
                    draw.line(points, fill=OPPOSING_DIVIDER_OUTLINE_COLOR, width=opposing_divider_width, joint="curve")
                    draw.line(points, fill=OPPOSING_DIVIDER_COLOR, width=max(2, divider_width), joint="curve")
                else:
                    draw.line(points, fill=LANE_DIVIDER_COLOR, width=divider_width, joint="curve")

    if draw_centerlines:
        for lane in map_info.lanes:
            color = LANE_COLORS.get(lane.lane_type, LANE_COLORS["unknown"])
            centerline = [transform(point) for point in lane.centerline]
            if len(centerline) >= 2:
                draw.line(centerline, fill=color, width=centerline_width, joint="curve")

    if draw_direction_arrows:
        for lane in map_info.lanes:
            lane_length = polyline_length(lane.centerline)
            if lane_length < 12.0:
                continue
            fractions = [0.5] if lane_length < 75.0 else [0.32, 0.68]
            if lane_length >= 145.0:
                fractions = [0.25, 0.5, 0.75]
            for fraction in fractions:
                sample = sample_point_and_direction(lane.centerline, fraction)
                if sample is None:
                    continue
                position, direction = sample
                draw_direction_arrow(draw, transform, position, direction, arrow_length, ARROW_COLOR)

    if draw_vertices:
        for lane in map_info.lanes:
            color = LANE_COLORS.get(lane.lane_type, LANE_COLORS["unknown"])
            for x, y in [transform(point) for point in lane.centerline]:
                radius = vertex_radius
                draw.ellipse(
                    (x - radius, y - radius, x + radius, y + radius),
                    fill=color,
                    outline=CENTER_POINT_COLOR,
                    width=max(1, math.ceil(boundary_width / 3)),
                )

    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    image.save(output)
    return output
