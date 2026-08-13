"""Lightweight Pillow visualization for generated scenario trajectories."""

from __future__ import annotations

from pathlib import Path
from typing import Iterable

from PIL import Image, ImageDraw

from roadscene_agent.road_rag.schemas import MapInfo
from roadscene_agent.scenario_generation.schemas import ExecutableScenario, ScenarioSketch

Point = tuple[float, float]


def plot_scenario(
    map_info: MapInfo,
    sketch: ScenarioSketch,
    executable: ExecutableScenario,
    output_path: str | Path,
) -> Path:
    target = Path(output_path)
    target.parent.mkdir(parents=True, exist_ok=True)

    width, height = 1600, 1000
    image = Image.new("RGB", (width, height), "white")
    draw = ImageDraw.Draw(image)
    all_points = _collect_points(map_info, sketch, executable)
    focus_bounds = _scenario_focus_bounds(map_info, sketch, all_points)
    transform = _build_transform(all_points, width, height, focus_bounds)

    for lane in map_info.lanes:
        _draw_polyline(draw, lane.boundary_left, transform, fill=(20, 20, 20), width=2)
        _draw_polyline(draw, lane.boundary_right, transform, fill=(20, 20, 20), width=2)
        _draw_dashed_polyline(draw, lane.centerline, transform, fill=(180, 180, 180), width=1)

    for index, actor in enumerate(executable.actors):
        color = _actor_color(actor.id, index)
        width_px = 5 if actor.id in {"ego", "npc_1", "npc_rear"} else 3
        trajectory_points = [(point.x, point.y) for point in actor.trajectory]
        _draw_polyline(draw, trajectory_points, transform, fill=color, width=width_px)

        sketch_actor = next(item for item in sketch.actors if item.id == actor.id)
        for point in sketch_actor.control_points:
            _draw_circle(draw, transform(point), radius=6, fill=color, outline=(255, 255, 255))

        label_position = transform(trajectory_points[0])
        if actor.id in {"ego", "npc_1", "npc_rear"}:
            draw.text((label_position[0] + 8, label_position[1] - 12), actor.id, fill=color)

    for interaction in sketch.interaction_points:
        x, y = transform(interaction.location)
        draw.line([(x - 10, y), (x + 10, y)], fill=(230, 170, 0), width=4)
        draw.line([(x, y - 10), (x, y + 10)], fill=(230, 170, 0), width=4)
        _draw_circle(draw, (x, y), radius=8, fill=None, outline=(20, 20, 20))
        draw.text((x + 10, y + 8), interaction.id, fill=(20, 20, 20))

    title = f"{executable.scenario_type} | {map_info.map_id}"
    draw.rectangle([(0, 0), (width, 34)], fill=(245, 245, 245))
    draw.text((16, 10), title, fill=(20, 20, 20))
    image.save(target)
    return target


def _collect_points(map_info: MapInfo, sketch: ScenarioSketch, executable: ExecutableScenario) -> list[Point]:
    points: list[Point] = []
    for lane in map_info.lanes:
        points.extend(lane.centerline)
        points.extend(lane.boundary_left)
        points.extend(lane.boundary_right)
    for actor in sketch.actors:
        points.extend(actor.control_points)
    for actor in executable.actors:
        points.extend((point.x, point.y) for point in actor.trajectory)
    points.extend(interaction.location for interaction in sketch.interaction_points)
    return [(float(x), float(y)) for x, y in points]


def _scenario_focus_bounds(map_info: MapInfo, sketch: ScenarioSketch, points: list[Point]) -> tuple[float, float, float, float] | None:
    if map_info.road_type not in {"four_way_intersection", "t_intersection"}:
        return None
    if not points:
        return None

    min_x, min_y, max_x, max_y = _bounds_from_points(points)
    center = ((min_x + max_x) / 2.0, (min_y + max_y) / 2.0)
    full_span = max(max_x - min_x, max_y - min_y, 1.0)
    interaction_points = [interaction.location for interaction in sketch.interaction_points]
    farthest_interaction = max(
        (max(abs(point[0] - center[0]), abs(point[1] - center[1])) for point in interaction_points),
        default=0.0,
    )
    half_width = max(32.0, min(full_span * 0.46, farthest_interaction + 24.0))
    half_height = max(24.0, half_width / 1.6)
    return (
        center[0] - half_width,
        center[1] - half_height,
        center[0] + half_width,
        center[1] + half_height,
    )


def _bounds_from_points(points: list[Point]) -> tuple[float, float, float, float]:
    xs = [point[0] for point in points]
    ys = [point[1] for point in points]
    return min(xs), min(ys), max(xs), max(ys)


def _build_transform(
    points: list[Point],
    width: int,
    height: int,
    bounds: tuple[float, float, float, float] | None = None,
):
    if not points:
        return lambda point: (width // 2, height // 2)

    if bounds is None:
        min_x, min_y, max_x, max_y = _bounds_from_points(points)
    else:
        min_x, min_y, max_x, max_y = bounds
    span_x = max(max_x - min_x, 1.0)
    span_y = max(max_y - min_y, 1.0)
    margin = 70
    scale = min((width - 2 * margin) / span_x, (height - 2 * margin - 34) / span_y)

    def transform(point: Point) -> tuple[int, int]:
        x = margin + (float(point[0]) - min_x) * scale
        y = height - margin - (float(point[1]) - min_y) * scale
        return (int(round(x)), int(round(y)))

    return transform


def _draw_polyline(
    draw: ImageDraw.ImageDraw,
    points: Iterable[Point],
    transform,
    fill: tuple[int, int, int],
    width: int,
) -> None:
    transformed = [transform(point) for point in points]
    if len(transformed) >= 2:
        draw.line(transformed, fill=fill, width=width, joint="curve")


def _draw_dashed_polyline(
    draw: ImageDraw.ImageDraw,
    points: Iterable[Point],
    transform,
    fill: tuple[int, int, int],
    width: int,
) -> None:
    transformed = [transform(point) for point in points]
    for index, (start, end) in enumerate(zip(transformed, transformed[1:])):
        if index % 2 == 0:
            draw.line([start, end], fill=fill, width=width)


def _draw_circle(
    draw: ImageDraw.ImageDraw,
    center: tuple[int, int],
    radius: int,
    fill: tuple[int, int, int] | None,
    outline: tuple[int, int, int] | None,
) -> None:
    x, y = center
    draw.ellipse([(x - radius, y - radius), (x + radius, y + radius)], fill=fill, outline=outline, width=2)


def _actor_color(actor_id: str, index: int) -> tuple[int, int, int]:
    if actor_id == "ego":
        return (31, 119, 180)
    if actor_id in {"npc_1", "npc_rear"}:
        return (214, 39, 40)
    palette = [
        (130, 130, 130),
        (115, 115, 115),
        (145, 145, 145),
        (100, 100, 100),
        (160, 160, 160),
        (120, 120, 120),
        (150, 150, 150),
    ]
    return palette[index % len(palette)]
