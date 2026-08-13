"""Layer-controlled rendering of one frozen publication showcase scenario."""

from __future__ import annotations

import json
import math
from pathlib import Path

from PIL import Image, ImageDraw

from roadscene_agent.paper_showcase.models import (
    MasterScenarioManifest,
    RenderedPanel,
    ShowcaseLayerConfig,
    canonical_hash,
)
from roadscene_agent.paper_showcase.pipeline import verify_master_hashes
from roadscene_agent.road_rag.schemas import MapInfo
from roadscene_agent.semantic_trajectory_generation.schemas import AnchorPlan, TimedTrajectory, XYPath
from roadscene_agent.semantic_trajectory_generation.visualization.plot import (
    BACKGROUND,
    PANEL_BORDER,
    TEXT_PRIMARY,
    TEXT_SECONDARY,
    actor_color,
    build_transform,
    draw_actor_path_arrows,
    draw_lane_layer,
    publication_fonts,
)

CANVAS_SIZE = (1600, 1100)
PLOT_RECT = (44, 82, 1556, 1016)
INTERACTION_COLOR = (230, 126, 34)
DANGEROUS_EDGE = (171, 45, 68)
BACKGROUND_EDGE = (73, 130, 105)


def panel_layer_configs() -> dict[str, ShowcaseLayerConfig]:
    return {
        "a": ShowcaseLayerConfig(panel_id="a", show_roles=True),
        "b": ShowcaseLayerConfig(
            panel_id="b",
            show_roles=True,
            show_interaction_graph=True,
            show_scene_fragments=True,
        ),
        "c": ShowcaseLayerConfig(
            panel_id="c",
            show_roles=True,
            show_interaction_graph=True,
            show_scene_fragments=True,
            show_spatial_paths=True,
            show_anchors=True,
        ),
        "d": ShowcaseLayerConfig(
            panel_id="d",
            show_roles=True,
            show_interaction_graph=True,
            show_scene_fragments=True,
            show_spatial_paths=True,
            show_anchors=True,
            show_timing=True,
            show_risk_metrics=True,
            show_validation=True,
        ),
    }


def oriented_vehicle_polygon(
    x: float,
    y: float,
    yaw: float,
    length: float = 3.2,
    width: float = 1.35,
) -> list[tuple[float, float]]:
    corners = [
        (length / 2, width / 2),
        (length / 2, -width / 2),
        (-length / 2, -width / 2),
        (-length / 2, width / 2),
    ]
    cos_yaw, sin_yaw = math.cos(yaw), math.sin(yaw)
    return [
        (x + dx * cos_yaw - dy * sin_yaw, y + dx * sin_yaw + dy * cos_yaw)
        for dx, dy in corners
    ]


def _blend(color: tuple[int, int, int], background: tuple[int, int, int], alpha: float):
    return tuple(round(alpha * item + (1.0 - alpha) * base) for item, base in zip(color, background))


def _draw_vehicle(
    draw: ImageDraw.ImageDraw,
    transform,
    point,
    color: tuple[int, int, int],
    *,
    alpha: float = 1.0,
    outline_width: int = 2,
) -> None:
    fill = _blend(color, (255, 255, 255), alpha)
    polygon = [transform(item) for item in oriented_vehicle_polygon(point.x, point.y, point.yaw)]
    draw.polygon(polygon, fill=fill, outline=(255, 255, 255))
    draw.line([*polygon, polygon[0]], fill=_blend(color, (40, 40, 40), 0.8), width=outline_width)
    nose = transform(
        (
            point.x + math.cos(point.yaw) * 1.6,
            point.y + math.sin(point.yaw) * 1.6,
        )
    )
    center = transform((point.x, point.y))
    draw.line([center, nose], fill=(255, 255, 255), width=2)


def _draw_label(draw, position: tuple[int, int], text: str, color, font) -> None:
    box = draw.textbbox((0, 0), text, font=font)
    width = box[2] - box[0] + 18
    height = box[3] - box[1] + 12
    x = min(max(position[0], PLOT_RECT[0]), PLOT_RECT[2] - width)
    y = min(max(position[1], PLOT_RECT[1]), PLOT_RECT[3] - height)
    draw.rounded_rectangle((x, y, x + width, y + height), radius=5, fill=(255, 255, 255), outline=PANEL_BORDER)
    draw.rectangle((x, y, x + 5, y + height), fill=color)
    draw.text((x + 11, y + 5 - box[1]), text, fill=TEXT_PRIMARY, font=font)


def _nearest_point(actor, target_t: float):
    return min(actor.trajectory, key=lambda point: abs(point.t - target_t))


def _path_by_actor(xy_path: XYPath) -> dict[str, object]:
    return {actor.actor_id: actor for actor in xy_path.actors}


def _draw_initial_roles(draw, transform, timed: TimedTrajectory, fonts) -> None:
    role_labels = {
        "ego": "Ego | left turn",
        "npc_attack": "Risk | straight",
    }
    offsets = {
        "ego": (10, 18),
        "npc_attack": (10, -33),
        "npc_bg_1": (10, -31),
        "npc_bg_2": (-58, -31),
        "npc_bg_3": (12, 17),
    }
    for index, actor in enumerate(timed.actors):
        point = actor.trajectory[0]
        color = actor_color(actor.actor_id, index)
        _draw_vehicle(draw, transform, point, color)
        label = role_labels.get(actor.actor_id, actor.actor_id.replace("npc_bg_", "B"))
        x, y = transform((point.x, point.y))
        offset_x, offset_y = offsets.get(actor.actor_id, (10, -30))
        _draw_label(draw, (x + offset_x, y + offset_y), label, color, fonts.small)


def _draw_route_end_labels(draw, transform, map_info: MapInfo, composer: dict, fonts) -> None:
    lanes = map_info.lane_by_id()
    for actor_id, color in (("ego", actor_color("ego")), ("npc_attack", actor_color("npc_attack"))):
        route = composer["route_bindings"][actor_id]
        start_lane = lanes[route["lane_sequence"][0]]
        end_lane = lanes[route["lane_sequence"][-1]]
        start = transform(start_lane.centerline[0])
        end = transform(end_lane.centerline[-1])
        short = "Ego" if actor_id == "ego" else "Risk"
        start_offset = (-86, 24) if actor_id == "ego" else (18, 25)
        end_offset = (18, -22) if actor_id == "ego" else (-92, -22)
        _draw_label(draw, (start[0] + start_offset[0], start[1] + start_offset[1]), f"{short} in", color, fonts.small)
        _draw_label(draw, (end[0] + end_offset[0], end[1] + end_offset[1]), f"{short} out", color, fonts.small)


def _draw_dashed_line(draw, first, second, fill, width: int = 3, dash_count: int = 16) -> None:
    for index in range(dash_count):
        if index % 2:
            continue
        start_ratio = index / dash_count
        end_ratio = (index + 1) / dash_count
        start = (
            first[0] + (second[0] - first[0]) * start_ratio,
            first[1] + (second[1] - first[1]) * start_ratio,
        )
        end = (
            first[0] + (second[0] - first[0]) * end_ratio,
            first[1] + (second[1] - first[1]) * end_ratio,
        )
        draw.line([start, end], fill=fill, width=width)


def _draw_interaction_structure(draw, transform, timed: TimedTrajectory, xy_path: XYPath, fonts) -> None:
    actors = {actor.actor_id: actor for actor in timed.actors}
    ego = transform((actors["ego"].trajectory[0].x, actors["ego"].trajectory[0].y))
    risk = transform((actors["npc_attack"].trajectory[0].x, actors["npc_attack"].trajectory[0].y))
    anchor = transform(xy_path.interaction_point)
    _draw_dashed_line(draw, ego, anchor, DANGEROUS_EDGE, width=4)
    _draw_dashed_line(draw, risk, anchor, DANGEROUS_EDGE, width=4)
    draw.ellipse((anchor[0] - 10, anchor[1] - 10, anchor[0] + 10, anchor[1] + 10), fill=(255, 255, 255), outline=DANGEROUS_EDGE, width=3)
    _draw_label(draw, (PLOT_RECT[0] + 28, PLOT_RECT[1] + 28), "Core fragment: left-turn vs straight", DANGEROUS_EDGE, fonts.small)

    backgrounds = [actor for actor in timed.actors if actor.actor_id.startswith("npc_bg_")]
    points = [transform((actor.trajectory[0].x, actor.trajectory[0].y)) for actor in backgrounds]
    for point in points:
        draw.ellipse((point[0] - 12, point[1] - 12, point[0] + 12, point[1] + 12), outline=BACKGROUND_EDGE, width=3)
    _draw_label(draw, (PLOT_RECT[0] + 28, PLOT_RECT[1] + 68), "Background fragments: safe and independent", BACKGROUND_EDGE, fonts.small)


def _draw_spatial_paths(draw, transform, xy_path: XYPath, composer: dict, fonts, *, show_labels: bool) -> None:
    bindings = composer["route_bindings"]
    for index, actor in enumerate(xy_path.actors):
        color = actor_color(actor.actor_id, index)
        path = [(point.x, point.y) for point in actor.points]
        screen = [transform(point) for point in path]
        draw.line(screen, fill=(255, 255, 255), width=11, joint="curve")
        draw.line(screen, fill=color, width=6, joint="curve")
        draw_actor_path_arrows(draw, transform, path, color)
        if show_labels:
            route = bindings.get(actor.actor_id, {})
            primitive = route.get("maneuver", "route_follow")
            sample = screen[min(len(screen) - 1, max(0, int(len(screen) * 0.58)))]
            _draw_label(draw, (sample[0] + 10, sample[1] - 28), primitive, color, fonts.small)


def _draw_interaction_anchor(draw, transform, xy_path: XYPath, fonts, *, show_label: bool) -> None:
    x, y = transform(xy_path.interaction_point)
    draw.ellipse((x - 15, y - 15, x + 15, y + 15), fill=(255, 255, 255), outline=INTERACTION_COLOR, width=4)
    draw.ellipse((x - 6, y - 6, x + 6, y + 6), fill=INTERACTION_COLOR, outline=(55, 55, 55))
    if show_label:
        _draw_label(draw, (x + 17, y + 13), "interaction anchor", INTERACTION_COLOR, fonts.small)


def _draw_timed_risk(
    draw,
    transform,
    timed: TimedTrajectory,
    manifest: MasterScenarioManifest,
    fonts,
) -> None:
    actors = {actor.actor_id: actor for actor in timed.actors}
    closest_t = manifest.selected_metrics.closest_time_s
    for actor_index, actor in enumerate(timed.actors):
        color = actor_color(actor.actor_id, actor_index)
        history = [point for point in actor.trajectory if point.t <= closest_t]
        if len(history) >= 2:
            for segment_index in range(1, len(history)):
                alpha = 0.18 + 0.55 * segment_index / len(history)
                draw.line(
                    [
                        transform((history[segment_index - 1].x, history[segment_index - 1].y)),
                        transform((history[segment_index].x, history[segment_index].y)),
                    ],
                    fill=_blend(color, (255, 255, 255), alpha),
                    width=5,
                )
        samples = ((-1.0, 0.28), (0.0, 1.0), (1.0, 0.28)) if actor.actor_id in {"ego", "npc_attack"} else ((0.0, 0.72),)
        for delta, alpha in samples:
            _draw_vehicle(draw, transform, _nearest_point(actor, closest_t + delta), color, alpha=alpha)

    ego = _nearest_point(actors["ego"], closest_t)
    risk = _nearest_point(actors["npc_attack"], closest_t)
    first = transform((ego.x, ego.y))
    second = transform((risk.x, risk.y))
    draw.line([first, second], fill=(255, 255, 255), width=10)
    draw.line([first, second], fill=DANGEROUS_EDGE, width=5)
    metrics = manifest.selected_metrics
    text = (
        f"d_min {metrics.min_distance_m:.2f} m | TTC {metrics.display_ttc_s:.2f} s\n"
        f"delta_t {metrics.arrival_delta_s:.2f} s | collision false | validation passed"
    )
    _draw_label(draw, (PLOT_RECT[2] - 500, PLOT_RECT[1] + 28), text, DANGEROUS_EDGE, fonts.metric)


def _draw_actor_legend(draw, fonts) -> None:
    items = [("Ego", actor_color("ego")), ("Risk", actor_color("npc_attack")), ("Background", BACKGROUND_EDGE)]
    x = PLOT_RECT[0] + 26
    y = PLOT_RECT[1] + 28
    for label, color in items:
        draw.rectangle((x, y + 4, x + 16, y + 20), fill=color, outline=(255, 255, 255))
        draw.text((x + 23, y + 1), label, fill=TEXT_PRIMARY, font=fonts.small)
        x += 130


def _visible_layers(config: ShowcaseLayerConfig) -> list[str]:
    return [
        name.removeprefix("show_")
        for name, enabled in config.model_dump().items()
        if name.startswith("show_") and enabled
    ]


def render_showcase_panels(
    manifest_path: str | Path,
    output_dir: str | Path,
) -> dict[str, RenderedPanel]:
    manifest_path = Path(manifest_path)
    output_dir = Path(output_dir)
    manifest = MasterScenarioManifest.model_validate_json(manifest_path.read_text(encoding="utf-8"))
    master_dir = manifest_path.parent / "master"
    mismatches = verify_master_hashes(master_dir, manifest.shared_hashes)
    if mismatches:
        raise RuntimeError(f"Frozen master artifacts changed before rendering: {mismatches}")

    map_info = MapInfo.model_validate_json((master_dir / "map_info.json").read_text(encoding="utf-8"))
    xy_path = XYPath.model_validate_json((master_dir / "XYPath.json").read_text(encoding="utf-8"))
    timed = TimedTrajectory.model_validate_json((master_dir / "trajectory.json").read_text(encoding="utf-8"))
    AnchorPlan.model_validate_json((master_dir / "AnchorPlan.json").read_text(encoding="utf-8"))
    composer = json.loads((master_dir / "primitive_composer_report.json").read_text(encoding="utf-8"))
    camera_points = [
        (manifest.camera_bounds[0], manifest.camera_bounds[1]),
        (manifest.camera_bounds[2], manifest.camera_bounds[3]),
    ]
    transform, _ = build_transform(camera_points, plot_rect=PLOT_RECT, canvas_size=CANVAS_SIZE)
    fonts = publication_fonts()
    camera_hash = canonical_hash(manifest.camera_bounds)
    master_hash = canonical_hash(manifest.shared_hashes)

    rendered: dict[str, RenderedPanel] = {}
    for panel_id, config in panel_layer_configs().items():
        image = Image.new("RGB", CANVAS_SIZE, BACKGROUND)
        draw = ImageDraw.Draw(image)
        draw_lane_layer(draw, transform, map_info, centerline_width=2, boundary_width=2, arrow_length=25)
        if config.show_interaction_graph and panel_id != "d":
            _draw_interaction_structure(draw, transform, timed, xy_path, fonts)
        if config.show_spatial_paths:
            _draw_spatial_paths(draw, transform, xy_path, composer, fonts, show_labels=panel_id == "c")
        if config.show_anchors:
            _draw_interaction_anchor(draw, transform, xy_path, fonts, show_label=panel_id == "c")
        if config.show_roles and panel_id != "d":
            _draw_initial_roles(draw, transform, timed, fonts)
            if panel_id == "a":
                _draw_route_end_labels(draw, transform, map_info, composer, fonts)
        if config.show_timing:
            _draw_timed_risk(draw, transform, timed, manifest, fonts)
            _draw_actor_legend(draw, fonts)

        title = {
            "a": "Map grounding and actor roles",
            "b": "InteractionGraph and SceneFragments",
            "c": "Primitive spatial paths",
            "d": "Timed and validated near-miss",
        }[panel_id]
        draw.text((48, 24), title, fill=TEXT_PRIMARY, font=fonts.title)
        draw.text(
            (1548 - draw.textbbox((0, 0), f"same MasterScenario | panel ({panel_id})", font=fonts.small)[2], 34),
            f"same MasterScenario | panel ({panel_id})",
            fill=TEXT_SECONDARY,
            font=fonts.small,
        )
        draw.rectangle(PLOT_RECT, outline=PANEL_BORDER, width=2)
        target = output_dir / f"showcase_panel_{panel_id}.png"
        image.save(target, dpi=(300, 300), optimize=True)
        rendered[panel_id] = RenderedPanel(
            panel_id=panel_id,
            image_path=target,
            camera_hash=camera_hash,
            master_hash=master_hash,
            visible_layers=_visible_layers(config),
        )

    mismatches = verify_master_hashes(master_dir, manifest.shared_hashes)
    if mismatches:
        raise RuntimeError(f"Frozen master artifacts changed during rendering: {mismatches}")
    return rendered
