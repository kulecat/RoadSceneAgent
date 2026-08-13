"""Frame renderer for publication-style dynamic scenario showcases."""

from __future__ import annotations

import bisect
import math
from dataclasses import dataclass

from PIL import Image, ImageDraw

from roadscene_agent.semantic_trajectory_generation.schemas import TrajectoryPoint
from roadscene_agent.semantic_trajectory_generation.visualization.plot import (
    BACKGROUND,
    build_transform,
    draw_lane_layer,
    find_closest_pair_with_time,
    publication_fonts,
    publication_view_points,
)

from .catalog import ShowcaseCaseBundle
from .models import OutcomeVariant, RenderVariant


EGO_COLOR = (0, 114, 178)
RISK_COLOR = (202, 57, 45)
BACKGROUND_COLOR = (83, 143, 109)
FRONT_COLOR = (104, 111, 118)
TEXT = (31, 37, 43)
SECONDARY = (88, 96, 104)
ORANGE = (230, 148, 32)


@dataclass(frozen=True)
class FrameLayout:
    canvas_size: tuple[int, int]
    title_rect: tuple[int, int, int, int]
    plot_rect: tuple[int, int, int, int]
    footer_rect: tuple[int, int, int, int]


def frame_layout(canvas_size: tuple[int, int] = (1920, 1080)) -> FrameLayout:
    width, height = canvas_size
    return FrameLayout(
        canvas_size=canvas_size,
        title_rect=(42, 18, width - 42, 82),
        plot_rect=(42, 104, width - 42, height - 146),
        footer_rect=(42, height - 122, width - 42, height - 24),
    )


def role_color(actor_id: str, role: str) -> tuple[int, int, int]:
    normalized = role.lower()
    if actor_id == "ego" or normalized == "ego":
        return EGO_COLOR
    if actor_id == "npc_attack" or "risk" in normalized or "conflict" in normalized or "intrusion" in normalized:
        return RISK_COLOR
    if actor_id == "npc_front" or "leading" in normalized:
        return FRONT_COLOR
    return BACKGROUND_COLOR


def interpolate_actor_pose(actor, t: float) -> TrajectoryPoint | None:
    points = actor.trajectory
    if not points:
        return None
    if t < points[0].t:
        return points[0]
    if t >= points[-1].t:
        return points[-1]
    times = [point.t for point in points]
    right_index = bisect.bisect_right(times, t)
    left = points[right_index - 1]
    right = points[right_index]
    span = max(right.t - left.t, 1e-9)
    ratio = (t - left.t) / span
    yaw_delta = math.atan2(math.sin(right.yaw - left.yaw), math.cos(right.yaw - left.yaw))
    return TrajectoryPoint(
        t=t,
        x=left.x + (right.x - left.x) * ratio,
        y=left.y + (right.y - left.y) * ratio,
        yaw=left.yaw + yaw_delta * ratio,
        v=left.v + (right.v - left.v) * ratio,
        curvature=left.curvature + (right.curvature - left.curvature) * ratio,
    )


def _zoomed_view_points(points: list[tuple[float, float]], zoom: float) -> list[tuple[float, float]]:
    xs = [point[0] for point in points]
    ys = [point[1] for point in points]
    center_x = (min(xs) + max(xs)) / 2.0
    center_y = (min(ys) + max(ys)) / 2.0
    factor = max(zoom, 0.1)
    return [(center_x + (x - center_x) / factor, center_y + (y - center_y) / factor) for x, y in points]


def _blend(color: tuple[int, int, int], alpha: float) -> tuple[int, int, int]:
    return tuple(int(round(BACKGROUND[index] + (value - BACKGROUND[index]) * alpha)) for index, value in enumerate(color))


def _vehicle_polygon(pose: TrajectoryPoint, length: float = 4.6, width: float = 2.0) -> list[tuple[float, float]]:
    half_l = length / 2.0
    half_w = width / 2.0
    cos_yaw = math.cos(pose.yaw)
    sin_yaw = math.sin(pose.yaw)
    polygon = []
    for local_x, local_y in ((half_l, half_w), (half_l, -half_w), (-half_l, -half_w), (-half_l, half_w)):
        polygon.append(
            (
                pose.x + local_x * cos_yaw - local_y * sin_yaw,
                pose.y + local_x * sin_yaw + local_y * cos_yaw,
            )
        )
    return polygon


def _draw_path(draw: ImageDraw.ImageDraw, transform, points, color, width: int) -> None:
    if len(points) >= 2:
        draw.line([transform(point) for point in points], fill=color, width=width, joint="curve")


def _draw_trail(draw: ImageDraw.ImageDraw, transform, actor, t: float, trail_s: float, color) -> None:
    points = [point for point in actor.trajectory if t - trail_s <= point.t <= t]
    if len(points) < 2:
        return
    for index in range(1, len(points)):
        alpha = 0.15 + 0.7 * index / max(len(points) - 1, 1)
        draw.line(
            [transform((points[index - 1].x, points[index - 1].y)), transform((points[index].x, points[index].y))],
            fill=_blend(color, alpha),
            width=6,
        )


def _draw_star(draw: ImageDraw.ImageDraw, center: tuple[int, int], radius: int = 8) -> None:
    cx, cy = center
    points = []
    for index in range(10):
        angle = -math.pi / 2.0 + index * math.pi / 5.0
        r = radius if index % 2 == 0 else radius * 0.42
        points.append((cx + math.cos(angle) * r, cy + math.sin(angle) * r))
    draw.polygon(points, fill=ORANGE, outline=(255, 255, 255))


def _metric_text(risk: dict[str, object]) -> str:
    items = []
    if risk.get("min_distance") is not None:
        items.append(f"d_min {float(risk['min_distance']):.2f} m")
    if risk.get("actual_min_ttc") is not None:
        items.append(f"TTC* {float(risk['actual_min_ttc']):.2f} s")
    if "collision" in risk:
        items.append(f"collision {str(bool(risk['collision'])).lower()}")
    return "   |   ".join(items)


def _risk_time(bundle: ShowcaseCaseBundle) -> float | None:
    closest = find_closest_pair_with_time(bundle.timed)
    return None if closest is None else closest.t


def render_frame(
    bundle: ShowcaseCaseBundle,
    t: float,
    variant: RenderVariant,
    outcome: OutcomeVariant | None = None,
) -> Image.Image:
    layout = frame_layout(bundle.spec.canvas_size)
    image = Image.new("RGB", layout.canvas_size, BACKGROUND)
    draw = ImageDraw.Draw(image)
    fonts = publication_fonts()

    view_points = publication_view_points(bundle.map_info, bundle.xy_path, bundle.anchor_plan)
    transform, _ = build_transform(
        _zoomed_view_points(view_points, variant.zoom),
        plot_rect=layout.plot_rect,
        canvas_size=layout.canvas_size,
    )
    draw_lane_layer(
        draw,
        transform,
        bundle.map_info,
        centerline_width=2,
        boundary_width=2,
        arrow_length=18,
        show_centerlines=False,
    )

    timed = outcome.timed if outcome is not None else bundle.timed
    for actor in timed.actors:
        color = role_color(actor.actor_id, actor.role)
        _draw_path(draw, transform, [(point.x, point.y) for point in actor.trajectory], _blend(color, 0.22), 3)
        _draw_trail(draw, transform, actor, t, variant.trail_s, color)

    risk_time = outcome.event_time if outcome is not None else _risk_time(bundle)
    if risk_time is not None and abs(t - risk_time) <= 0.45:
        by_id = {actor.actor_id: actor for actor in timed.actors}
        first_pose = interpolate_actor_pose(by_id["ego"], risk_time) if "ego" in by_id else None
        second_pose = interpolate_actor_pose(by_id["npc_attack"], risk_time) if "npc_attack" in by_id else None
        if first_pose is not None and second_pose is not None:
            draw.line(
                [transform((first_pose.x, first_pose.y)), transform((second_pose.x, second_pose.y))],
                fill=(112, 42, 124),
                width=4,
            )

    for actor in timed.actors:
        pose = interpolate_actor_pose(actor, t)
        if pose is None:
            continue
        color = role_color(actor.actor_id, actor.role)
        faded = t > actor.trajectory[-1].t + 1e-6
        fill = _blend(color, 0.45 if faded else 0.88)
        polygon = [transform(point) for point in _vehicle_polygon(pose)]
        draw.polygon(polygon, fill=fill, outline=color)
        if actor.actor_id in {"ego", "npc_attack"}:
            px, py = transform((pose.x, pose.y))
            label = "ego" if actor.actor_id == "ego" else "risk"
            draw.rounded_rectangle((px + 10, py - 26, px + 66, py - 4), radius=3, fill=(255, 255, 255), outline=color)
            draw.text((px + 16, py - 25), label, fill=TEXT, font=fonts.small)

    draw.rectangle(layout.title_rect, fill=(255, 255, 255), outline=(215, 220, 225), width=2)
    title = f"{bundle.spec.terrain.replace('_', ' ').title()}  |  {bundle.spec.interaction_label}"
    draw.text((layout.title_rect[0] + 18, layout.title_rect[1] + 12), title, fill=TEXT, font=fonts.title)

    draw.rectangle(layout.footer_rect, fill=(255, 255, 255), outline=(215, 220, 225), width=2)
    draw.text(
        (layout.footer_rect[0] + 18, layout.footer_rect[1] + 14),
        f"t = {t:.2f} s",
        fill=TEXT,
        font=fonts.metric,
    )
    policy = timed.risk_metrics.get("timing_policy", {})
    event = str(policy.get("interaction_type", timed.scenario_type)).replace("_", " ")
    draw.text((layout.footer_rect[0] + 170, layout.footer_rect[1] + 14), event, fill=SECONDARY, font=fonts.body)
    metrics = _metric_text(timed.risk_metrics)
    if metrics:
        draw.text((layout.footer_rect[0] + 720, layout.footer_rect[1] + 14), metrics, fill=TEXT, font=fonts.metric)
    draw.text(
        (layout.footer_rect[0] + 18, layout.footer_rect[1] + 54),
        "blue: ego    red: risk actor    green/gray: background",
        fill=SECONDARY,
        font=fonts.small,
    )
    return image


def default_render_variants() -> list[RenderVariant]:
    return [
        RenderVariant(variant_id="balanced", zoom=1.0, time_padding_s=0.6, trail_s=2.0),
        RenderVariant(variant_id="close", zoom=1.08, time_padding_s=0.4, trail_s=1.6),
        RenderVariant(variant_id="context", zoom=0.94, time_padding_s=0.8, trail_s=2.4),
    ]
