from __future__ import annotations

import argparse
import json
import math
import random
import sys
import xml.etree.ElementTree as ET
from dataclasses import asdict, dataclass, field
from pathlib import Path

PROJECT_ROOT_FOR_IMPORTS = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT_FOR_IMPORTS) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT_FOR_IMPORTS))

from roadscene_agent.map_builder.bev_renderer import render_bev
from roadscene_agent.map_builder.map_info_builder import MapBuildMetadata, build_map_info, write_map_info
from roadscene_agent.map_builder.map_validator import validate_map_info
from roadscene_agent.map_builder.sumo_converter import convert_plain_to_sumo_net
from roadscene_agent.map_builder.sumo_net_parser import parse_sumo_net
from roadscene_agent.road_rag.map_database import MapDatabase, PROJECT_ROOT

Point = tuple[float, float]
LANE_WIDTH_M = 3.2
DEFAULT_MEDIAN_GAP_M = 4.5


@dataclass(frozen=True)
class SyntheticNode:
    node_id: str
    x: float
    y: float
    node_type: str = "priority"


@dataclass(frozen=True)
class SyntheticEdge:
    edge_id: str
    from_node: str
    to_node: str
    lanes: int = 1
    speed: float = 13.9
    priority: int = 1
    shape: list[Point] = field(default_factory=list)


@dataclass(frozen=True)
class SyntheticMapSpec:
    map_id: str
    road_type: str
    description: str
    tags: list[str]
    nodes: list[SyntheticNode]
    edges: list[SyntheticEdge]


@dataclass(frozen=True)
class GenerationOptions:
    roundabout_bearings_deg: list[float] | None
    roundabout_lanes: int
    roundabout_shape: str
    t_angles_deg: list[float] | None
    three_way_lanes: int
    four_way_bearings_deg: list[float] | None
    four_way_lanes: int
    intersection_arm_length: float
    t_arm_length: float
    straight_lanes: int | None
    bidirectional_lanes_each: int
    divided_lanes_each: int
    freeway_mainline_lanes: int
    curve_turn_angle_deg: float
    curve_lanes: int
    smooth: bool
    smooth_samples: int


def main() -> int:
    parser = argparse.ArgumentParser(description="Generate clean synthetic SUMO maps for RoadSceneAgent.")
    parser.add_argument("--maps-root", default="data/generated_maps")
    parser.add_argument("--sources-root", default="data/generated_map_sources/synthetic_clean")
    parser.add_argument("--only", action="append", default=None, help="Only build selected map id or road type.")
    parser.add_argument("--variant-count", type=int, default=1, help="Number of deterministic variants per road type.")
    parser.add_argument("--seed", type=int, default=7, help="Random seed used for natural road variations.")
    parser.add_argument("--naturalness", type=float, default=0.35, help="0 keeps templates rigid; larger values add gentle curvature.")
    parser.add_argument(
        "--roundabout-bearings",
        default=None,
        help="Comma-separated approach bearings in degrees, where 0=east and 90=north. Example: 15,105,210,300.",
    )
    parser.add_argument("--roundabout-lanes", type=int, default=2, help="Number of lanes on the generated roundabout ring.")
    parser.add_argument(
        "--roundabout-shape",
        default="circle",
        choices=[
            "circle",
            "ellipse",
            "oval",
            "peanut",
            "teardrop",
            "kidney",
            "rounded_triangle",
            "rounded_square",
            "offset_circle",
            "asymmetric_blob",
        ],
        help="Generated roundabout ring shape.",
    )
    parser.add_argument(
        "--t-angles",
        default=None,
        help="Comma-separated road bearings for T/three-way intersections. Example: 185,5,92.",
    )
    parser.add_argument("--three-way-lanes", type=int, default=3, help="Lanes per directed arm in generated three-way intersections.")
    parser.add_argument(
        "--four-way-bearings",
        default=None,
        help="Comma-separated arm bearings for four-way intersections. Example: 0,80,180,260.",
    )
    parser.add_argument("--four-way-lanes", type=int, default=3, help="Lanes per directed arm in generated four-way intersections.")
    parser.add_argument("--intersection-arm-length", type=float, default=22.0, help="Approximate arm length for focused four-way intersections.")
    parser.add_argument("--t-arm-length", type=float, default=24.0, help="Approximate arm length for focused T/three-way intersections.")
    parser.add_argument("--straight-lanes", type=int, default=None, help="Override lanes for generated one-way straight roads.")
    parser.add_argument("--bidirectional-lanes-each", type=int, default=2, help="Lanes per direction for undivided bidirectional roads.")
    parser.add_argument("--divided-lanes-each", type=int, default=2, help="Lanes per direction for divided bidirectional roads.")
    parser.add_argument("--freeway-mainline-lanes", type=int, default=3)
    parser.add_argument("--curve-turn-angle", type=float, default=40.0, help="Turn angle in degrees for generated left/right curve roads.")
    parser.add_argument("--curve-lanes", type=int, default=2, help="Lane count for generated curve-road edges.")
    parser.add_argument("--smooth-samples", type=int, default=48, help="Sample count used to smooth each generated edge shape.")
    parser.add_argument("--no-smooth", action="store_true", help="Keep raw control polylines without smoothing.")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    selected = set(args.only or [])
    options = GenerationOptions(
        roundabout_bearings_deg=parse_degrees(args.roundabout_bearings),
        roundabout_lanes=max(1, args.roundabout_lanes),
        roundabout_shape=args.roundabout_shape,
        t_angles_deg=parse_degrees(args.t_angles),
        three_way_lanes=max(1, args.three_way_lanes),
        four_way_bearings_deg=parse_degrees(args.four_way_bearings),
        four_way_lanes=max(1, args.four_way_lanes),
        intersection_arm_length=max(16.0, args.intersection_arm_length),
        t_arm_length=max(16.0, args.t_arm_length),
        straight_lanes=max(1, args.straight_lanes) if args.straight_lanes else None,
        bidirectional_lanes_each=max(1, args.bidirectional_lanes_each),
        divided_lanes_each=max(1, args.divided_lanes_each),
        freeway_mainline_lanes=max(1, args.freeway_mainline_lanes),
        curve_turn_angle_deg=max(15.0, min(150.0, args.curve_turn_angle)),
        curve_lanes=max(1, args.curve_lanes),
        smooth=not args.no_smooth,
        smooth_samples=max(8, args.smooth_samples),
    )
    specs = build_specs(variant_count=args.variant_count, seed=args.seed, naturalness=args.naturalness, options=options)
    if selected:
        specs = [spec for spec in specs if spec.map_id in selected or spec.road_type in selected]

    results = []
    for spec in specs:
        map_dir = Path(args.maps_root) / spec.road_type / spec.map_id
        source_dir = Path(args.sources_root) / spec.road_type / spec.map_id / "raw"
        if map_dir.exists() and not args.overwrite:
            results.append({"map_id": spec.map_id, "status": "skipped_existing", "map_dir": str(map_dir)})
            continue

        source_dir.mkdir(parents=True, exist_ok=True)
        nodes_path = write_nodes(source_dir / "nodes.nod.xml", spec.nodes)
        edges_path = write_edges(source_dir / "edges.edg.xml", spec.edges)
        write_generation_spec(source_dir / "generation_spec.json", spec)
        source_net_path = source_dir / "net.xml"
        convert_plain_to_sumo_net(
            nodes_path,
            edges_path,
            source_net_path,
            extra_args=[
                "--no-turnarounds",
                "--junctions.corner-detail",
                "12",
                "--no-warnings",
            ],
        )

        raw_dir = map_dir / "raw"
        raw_dir.mkdir(parents=True, exist_ok=True)
        map_nodes_path = raw_dir / "nodes.nod.xml"
        map_edges_path = raw_dir / "edges.edg.xml"
        map_generation_spec_path = raw_dir / "generation_spec.json"
        map_net_path = raw_dir / "net.xml"
        map_nodes_path.write_text(nodes_path.read_text(encoding="utf-8"), encoding="utf-8")
        map_edges_path.write_text(edges_path.read_text(encoding="utf-8"), encoding="utf-8")
        map_generation_spec_path.write_text((source_dir / "generation_spec.json").read_text(encoding="utf-8"), encoding="utf-8")
        map_net_path.write_text(source_net_path.read_text(encoding="utf-8"), encoding="utf-8")

        map_info_path = map_dir / "map_info.json"
        bev_path = map_dir / "bev.png"
        network = parse_sumo_net(map_net_path)
        metadata = MapBuildMetadata(
            map_id=spec.map_id,
            road_type=spec.road_type,
            description=spec.description,
            tags=spec.tags,
            source_type="synthetic_sumo",
            source_region=spec.map_id,
            sumo_net_path=project_relative(map_net_path),
            bev_image_path=project_relative(bev_path),
            map_info_path=project_relative(map_info_path),
        )
        map_info = build_map_info(network, metadata)
        map_info.files.sumo_node = project_relative(map_nodes_path)
        map_info.files.sumo_edge = project_relative(map_edges_path)
        map_info.quality["synthetic_clean"] = True
        map_info.quality["generated_map_root"] = str(Path(args.maps_root))

        render_bev(map_info, bev_path)
        write_map_info(map_info, map_info_path)
        report = validate_map_info(map_info, PROJECT_ROOT)
        report.write_json(map_dir / "quality_report.json")
        results.append(
            {
                "map_id": spec.map_id,
                "road_type": spec.road_type,
                "status": "ok" if report.passed else "validation_failed",
                "map_info": str(map_info_path),
                "issues": report.to_dict()["issues"],
            }
        )

    db = MapDatabase(Path(args.maps_root).resolve()).load()
    index_path = db.write_index()
    print(json.dumps({"results": results, "index": str(index_path), "map_count": len(db)}, ensure_ascii=False, indent=2))
    return 0 if all(item["status"] in {"ok", "skipped_existing"} for item in results) else 1


def build_specs(
    variant_count: int,
    seed: int,
    naturalness: float,
    options: GenerationOptions | None = None,
) -> list[SyntheticMapSpec]:
    opts = options or GenerationOptions(
        roundabout_bearings_deg=None,
        roundabout_lanes=2,
        roundabout_shape="circle",
        t_angles_deg=None,
        three_way_lanes=3,
        four_way_bearings_deg=None,
        four_way_lanes=3,
        intersection_arm_length=22.0,
        t_arm_length=24.0,
        straight_lanes=None,
        bidirectional_lanes_each=2,
        divided_lanes_each=2,
        freeway_mainline_lanes=3,
        curve_turn_angle_deg=40.0,
        curve_lanes=2,
        smooth=True,
        smooth_samples=48,
    )
    builders = [
        multi_lane_straight_spec,
        bidirectional_straight_spec,
        divided_bidirectional_straight_spec,
        freeway_mainline_spec,
        four_way_intersection_spec,
        t_intersection_spec,
        freeway_merge_spec,
        left_curve_road_spec,
        right_curve_road_spec,
        bidirectional_left_curve_road_spec,
        bidirectional_right_curve_road_spec,
        divided_left_curve_road_spec,
        divided_right_curve_road_spec,
        s_curve_road_spec,
        roundabout_spec,
    ]
    specs: list[SyntheticMapSpec] = []
    for variant_index in range(1, max(1, variant_count) + 1):
        for builder_index, builder in enumerate(builders):
            rng = random.Random(seed + variant_index * 1009 + builder_index * 97)
            spec = builder(variant_index, rng, naturalness, opts)
            if opts.smooth:
                spec = smooth_spec_edges(spec, opts.smooth_samples)
            specs.append(spec)
    return specs


def multi_lane_straight_spec(
    variant_index: int,
    rng: random.Random,
    naturalness: float,
    options: GenerationOptions,
) -> SyntheticMapSpec:
    shape = natural_shape((-85.0, 0.0), (85.0, 0.0), rng, max_offset=7.0 * naturalness, points=10)
    nodes = [
        SyntheticNode("start", *shape[0]),
        SyntheticNode("end", *shape[-1]),
    ]
    lanes = options.straight_lanes or (3 if variant_index % 2 == 1 else 4)
    edges = [SyntheticEdge("main", "start", "end", lanes=lanes, speed=22.2, priority=3, shape=shape)]
    return SyntheticMapSpec(
        map_id=f"generated_multi_lane_straight_{variant_index:03d}",
        road_type="multi_lane_straight",
        description=f"A clean generated {lanes}-lane road with a gentle natural alignment for lane change and cut-in scenarios.",
        tags=["synthetic", "clean", "multi_lane", "straight", "lane_change", "cut_in", "same_direction"],
        nodes=nodes,
        edges=edges,
    )


def bidirectional_straight_spec(
    variant_index: int,
    rng: random.Random,
    naturalness: float,
    options: GenerationOptions,
) -> SyntheticMapSpec:
    shape = natural_shape((-82.0, 0.0), (82.0, 0.0), rng, max_offset=4.5 * naturalness, points=9)
    nodes = [
        SyntheticNode("west", *shape[0]),
        SyntheticNode("east", *shape[-1]),
    ]
    edges = [
        SyntheticEdge("eastbound", "west", "east", lanes=options.bidirectional_lanes_each, speed=16.7, priority=3, shape=shape),
        SyntheticEdge("westbound", "east", "west", lanes=options.bidirectional_lanes_each, speed=16.7, priority=3, shape=list(reversed(shape))),
    ]
    return SyntheticMapSpec(
        map_id=f"generated_bidirectional_straight_{variant_index:03d}",
        road_type="multi_lane_straight",
        description=f"A clean generated bidirectional undivided road with {options.bidirectional_lanes_each} lane(s) in each direction and slight natural curvature.",
        tags=["synthetic", "clean", "bidirectional", "undivided", "straight", "opposite_direction"],
        nodes=nodes,
        edges=edges,
    )


def divided_bidirectional_straight_spec(
    variant_index: int,
    rng: random.Random,
    naturalness: float,
    options: GenerationOptions,
) -> SyntheticMapSpec:
    center_shape = natural_shape((-95.0, 0.0), (95.0, 0.0), rng, max_offset=6.5 * naturalness, points=10)
    nodes, edges = divided_bidirectional_lane_edges(
        center_shape=center_shape,
        lane_count_each=options.divided_lanes_each,
        speed=22.2,
        priority=4,
    )
    return SyntheticMapSpec(
        map_id=f"generated_divided_straight_{variant_index:03d}",
        road_type="multi_lane_straight",
        description=f"A clean generated divided bidirectional road with {options.divided_lanes_each} lane(s) in each direction and a central median.",
        tags=["synthetic", "clean", "bidirectional", "divided", "median", "multi_lane", "same_direction", "opposite_direction"],
        nodes=nodes,
        edges=edges,
    )


def freeway_mainline_spec(
    variant_index: int,
    rng: random.Random,
    naturalness: float,
    options: GenerationOptions,
) -> SyntheticMapSpec:
    length = rng.uniform(210.0, 280.0)
    shape = natural_shape(
        (-length / 2.0, rng.uniform(-4.0, 4.0)),
        (length / 2.0, rng.uniform(-4.0, 4.0)),
        rng,
        max_offset=18.0 * max(naturalness, 0.2),
        points=14,
    )
    nodes = [
        SyntheticNode("start", *shape[0]),
        SyntheticNode("end", *shape[-1]),
    ]
    edges = [
        SyntheticEdge(
            "mainline",
            "start",
            "end",
            lanes=options.freeway_mainline_lanes,
            speed=31.0,
            priority=5,
            shape=shape,
        )
    ]
    return SyntheticMapSpec(
        map_id=f"generated_freeway_mainline_{variant_index:03d}",
        road_type="freeway_mainline",
        description=f"A clean generated freeway mainline with {options.freeway_mainline_lanes} lanes and a mild natural curve.",
        tags=["synthetic", "clean", "freeway", "mainline", "multi_lane", "same_direction", "lane_change"],
        nodes=nodes,
        edges=edges,
    )


def four_way_intersection_spec(
    variant_index: int,
    rng: random.Random,
    naturalness: float,
    _options: GenerationOptions,
) -> SyntheticMapSpec:
    half_length = rng.uniform(_options.intersection_arm_length * 0.9, _options.intersection_arm_length * 1.1)
    bearings = _options.four_way_bearings_deg or [180.0, 0.0, 270.0, 90.0]
    nodes = [SyntheticNode("center", 0.0, 0.0, "traffic_light")]
    outer_ids: list[str] = []
    actual_bearings: list[float] = []
    for index, bearing in enumerate(bearings[:4]):
        node_id = f"arm_{index + 1}"
        actual_bearing = round((bearing + rng.uniform(-2.0, 2.0) * naturalness) % 360.0, 1)
        x, y = polar_point(half_length, actual_bearing)
        nodes.append(SyntheticNode(node_id, x, y))
        outer_ids.append(node_id)
        actual_bearings.append(actual_bearing)
    edges = bidirectional_radial_edges(
        outer_ids,
        nodes,
        lanes=_options.four_way_lanes,
        speed=13.9,
        rng=rng,
        naturalness=naturalness,
    )
    return SyntheticMapSpec(
        map_id=f"generated_four_way_intersection_{variant_index:03d}",
        road_type="four_way_intersection",
        description=(
            "A clean synthetic four-way signalized intersection with arm bearings "
            f"{','.join(f'{value:g}' for value in actual_bearings)} and "
            f"{_options.four_way_lanes} lane(s) per directed approach."
        ),
        tags=["synthetic", "clean", "intersection", "four_way", "left_turn", "right_turn", "opposite_straight"],
        nodes=nodes,
        edges=edges,
    )


def t_intersection_spec(
    variant_index: int,
    rng: random.Random,
    naturalness: float,
    options: GenerationOptions,
) -> SyntheticMapSpec:
    bearings = options.t_angles_deg or [
        180.0 + rng.uniform(-8.0, 8.0) * naturalness,
        rng.uniform(-8.0, 8.0) * naturalness,
        rng.choice([70.0, 90.0, 110.0]) + rng.uniform(-8.0, 8.0) * naturalness,
    ]
    nodes = [SyntheticNode("center", 0.0, 0.0, "priority")]
    outer_ids = []
    for index, bearing in enumerate(bearings[:3]):
        node_id = f"arm_{index + 1}"
        length = rng.uniform(options.t_arm_length * 0.9, options.t_arm_length * 1.1)
        x, y = polar_point(length, bearing)
        nodes.append(SyntheticNode(node_id, x, y))
        outer_ids.append(node_id)
    edges = bidirectional_radial_edges(
        outer_ids,
        nodes,
        lanes=options.three_way_lanes,
        speed=13.9,
        rng=rng,
        naturalness=naturalness,
    )
    return SyntheticMapSpec(
        map_id=f"generated_t_intersection_{variant_index:03d}",
        road_type="t_intersection",
        description=f"A clean generated three-way intersection with arm bearings {format_degrees(bearings[:3])} and {options.three_way_lanes} lane(s) per directed arm.",
        tags=["synthetic", "clean", "intersection", "t_intersection", "three_way", "left_turn", "right_turn", "opposite_straight"],
        nodes=nodes,
        edges=edges,
    )


def freeway_merge_spec(
    variant_index: int,
    rng: random.Random,
    naturalness: float,
    _options: GenerationOptions,
) -> SyntheticMapSpec:
    main_y = rng.uniform(-3.0, 3.0) * naturalness
    merge_x = rng.uniform(-10.0, 10.0)
    main_in_shape = natural_shape((-110.0, main_y), (merge_x, 0.0), rng, max_offset=4.0 * naturalness, points=7)
    main_out_shape = natural_shape((merge_x, 0.0), (115.0, rng.uniform(-3.0, 3.0) * naturalness), rng, max_offset=5.0 * naturalness, points=7)
    ramp_start = (-85.0, rng.uniform(-60.0, -45.0))
    ramp_shape = bezier_polyline(ramp_start, (-52.0, -34.0), (-18.0, -10.0), (merge_x, 0.0), points=10)
    nodes = [
        SyntheticNode("west", *main_in_shape[0]),
        SyntheticNode("merge", merge_x, 0.0, "priority"),
        SyntheticNode("east", *main_out_shape[-1]),
        SyntheticNode("ramp_start", *ramp_start),
    ]
    edges = [
        SyntheticEdge("main_in", "west", "merge", lanes=3, speed=30.0, priority=5, shape=main_in_shape),
        SyntheticEdge("main_out", "merge", "east", lanes=3, speed=30.0, priority=5, shape=main_out_shape),
        SyntheticEdge("ramp_in", "ramp_start", "merge", lanes=1, speed=18.0, priority=2, shape=ramp_shape),
    ]
    return SyntheticMapSpec(
        map_id=f"generated_freeway_merge_{variant_index:03d}",
        road_type="freeway_ramp",
        description="A clean synthetic freeway merge with a three-lane mainline and one-lane on-ramp.",
        tags=["synthetic", "clean", "freeway", "ramp", "merge", "same_direction", "cut_in"],
        nodes=nodes,
        edges=edges,
    )


def left_curve_road_spec(
    variant_index: int,
    rng: random.Random,
    _naturalness: float,
    options: GenerationOptions,
) -> SyntheticMapSpec:
    radius = rng.uniform(42.0, 58.0)
    shape = curve_with_tangents(
        direction="left",
        turn_angle_deg=options.curve_turn_angle_deg,
        radius=radius,
        tangent_length=rng.uniform(22.0, 35.0),
        points=22,
    )
    nodes = [
        SyntheticNode("start", *shape[0]),
        SyntheticNode("end", *shape[-1]),
    ]
    edges = [SyntheticEdge("curve", "start", "end", lanes=options.curve_lanes, speed=16.7, priority=3, shape=shape)]
    return SyntheticMapSpec(
        map_id=f"generated_left_curve_road_{variant_index:03d}",
        road_type="curve_road",
        description=f"A clean generated {options.curve_lanes}-lane road with a {options.curve_turn_angle_deg:.0f}-degree left curve.",
        tags=["synthetic", "clean", "curve", "left_curve", "same_direction", "lane_keep"],
        nodes=nodes,
        edges=edges,
    )


def right_curve_road_spec(
    variant_index: int,
    rng: random.Random,
    _naturalness: float,
    options: GenerationOptions,
) -> SyntheticMapSpec:
    radius = rng.uniform(42.0, 58.0)
    shape = curve_with_tangents(
        direction="right",
        turn_angle_deg=options.curve_turn_angle_deg,
        radius=radius,
        tangent_length=rng.uniform(22.0, 35.0),
        points=22,
    )
    nodes = [
        SyntheticNode("start", *shape[0]),
        SyntheticNode("end", *shape[-1]),
    ]
    edges = [SyntheticEdge("curve", "start", "end", lanes=options.curve_lanes, speed=16.7, priority=3, shape=shape)]
    return SyntheticMapSpec(
        map_id=f"generated_right_curve_road_{variant_index:03d}",
        road_type="curve_road",
        description=f"A clean generated {options.curve_lanes}-lane road with a {options.curve_turn_angle_deg:.0f}-degree right curve.",
        tags=["synthetic", "clean", "curve", "right_curve", "same_direction", "lane_keep"],
        nodes=nodes,
        edges=edges,
    )


def bidirectional_left_curve_road_spec(
    variant_index: int,
    rng: random.Random,
    _naturalness: float,
    options: GenerationOptions,
) -> SyntheticMapSpec:
    return bidirectional_curve_road_spec(
        variant_index=variant_index,
        rng=rng,
        options=options,
        direction="left",
        divided=False,
    )


def bidirectional_right_curve_road_spec(
    variant_index: int,
    rng: random.Random,
    _naturalness: float,
    options: GenerationOptions,
) -> SyntheticMapSpec:
    return bidirectional_curve_road_spec(
        variant_index=variant_index,
        rng=rng,
        options=options,
        direction="right",
        divided=False,
    )


def divided_left_curve_road_spec(
    variant_index: int,
    rng: random.Random,
    _naturalness: float,
    options: GenerationOptions,
) -> SyntheticMapSpec:
    return bidirectional_curve_road_spec(
        variant_index=variant_index,
        rng=rng,
        options=options,
        direction="left",
        divided=True,
    )


def divided_right_curve_road_spec(
    variant_index: int,
    rng: random.Random,
    _naturalness: float,
    options: GenerationOptions,
) -> SyntheticMapSpec:
    return bidirectional_curve_road_spec(
        variant_index=variant_index,
        rng=rng,
        options=options,
        direction="right",
        divided=True,
    )


def bidirectional_curve_road_spec(
    variant_index: int,
    rng: random.Random,
    options: GenerationOptions,
    direction: str,
    divided: bool,
) -> SyntheticMapSpec:
    radius = rng.uniform(44.0, 62.0)
    base_shape = curve_with_tangents(
        direction=direction,
        turn_angle_deg=options.curve_turn_angle_deg,
        radius=radius,
        tangent_length=rng.uniform(24.0, 38.0),
        points=22,
    )
    direction_tag = f"{direction}_curve"
    direction_label = "left" if direction == "left" else "right"
    nodes = [
        SyntheticNode("start", *base_shape[0]),
        SyntheticNode("end", *base_shape[-1]),
    ]

    if divided:
        nodes, edges = divided_bidirectional_lane_edges(
            center_shape=base_shape,
            lane_count_each=options.divided_lanes_each,
            speed=16.7,
            priority=3,
        )
        prefix = "divided"
        description = (
            f"A clean generated divided bidirectional {direction_label}-curve road with "
            f"{options.divided_lanes_each} lane(s) in each direction."
        )
        tags = [
            "synthetic",
            "clean",
            "curve",
            direction_tag,
            "bidirectional",
            "divided",
            "median",
            "opposite_direction",
            "same_direction",
            "lane_keep",
        ]
    else:
        edges = [
            SyntheticEdge(
                "forward",
                "start",
                "end",
                lanes=options.bidirectional_lanes_each,
                speed=15.0,
                priority=3,
                shape=base_shape,
            ),
            SyntheticEdge(
                "backward",
                "end",
                "start",
                lanes=options.bidirectional_lanes_each,
                speed=15.0,
                priority=3,
                shape=list(reversed(base_shape)),
            ),
        ]
        prefix = "bidirectional"
        description = (
            f"A clean generated undivided bidirectional {direction_label}-curve road with "
            f"{options.bidirectional_lanes_each} lane(s) in each direction."
        )
        tags = [
            "synthetic",
            "clean",
            "curve",
            direction_tag,
            "bidirectional",
            "undivided",
            "opposite_direction",
            "lane_keep",
        ]

    return SyntheticMapSpec(
        map_id=f"generated_{prefix}_{direction}_curve_road_{variant_index:03d}",
        road_type="curve_road",
        description=description,
        tags=tags,
        nodes=nodes,
        edges=edges,
    )


def s_curve_road_spec(
    variant_index: int,
    rng: random.Random,
    naturalness: float,
    options: GenerationOptions,
) -> SyntheticMapSpec:
    length = 170.0
    amplitude = rng.uniform(18.0, 32.0)
    shape = s_curve_polyline(length=length, amplitude=amplitude, points=22)
    nodes = [
        SyntheticNode("start", *shape[0]),
        SyntheticNode("end", *shape[-1]),
    ]
    edges = [SyntheticEdge("s_curve", "start", "end", lanes=options.curve_lanes, speed=15.0, priority=3, shape=shape)]
    return SyntheticMapSpec(
        map_id=f"generated_s_curve_road_{variant_index:03d}",
        road_type="curve_road",
        description=f"A clean generated {options.curve_lanes}-lane S-curve road with alternating left and right curvature.",
        tags=["synthetic", "clean", "curve", "s_curve", "same_direction", "lane_keep"],
        nodes=nodes,
        edges=edges,
    )


def roundabout_spec(
    variant_index: int,
    rng: random.Random,
    naturalness: float,
    options: GenerationOptions,
) -> SyntheticMapSpec:
    radius = rng.uniform(24.0, 32.0)
    ring_lanes = max(1, options.roundabout_lanes)
    bearings = options.roundabout_bearings_deg or default_roundabout_bearings(variant_index, rng, naturalness)
    ring_nodes = []
    ring_count = 24
    phase = rng.uniform(0.0, math.tau)
    for index in range(ring_count):
        angle = math.radians(index * 360 / ring_count)
        point = roundabout_ring_point(
            shape_name=options.roundabout_shape,
            angle=angle,
            base_radius=radius,
            naturalness=naturalness,
            phase=phase,
        )
        jitter = rng.uniform(-0.8, 0.8) * naturalness
        if jitter:
            point = radial_adjust(point, jitter)
        ring_nodes.append(SyntheticNode(f"r{index}", point[0], point[1], "priority"))
    approach_nodes = []
    approach_connections = []
    approach_length = rng.uniform(72.0, 92.0)
    for index, bearing in enumerate(bearings):
        node_id = f"approach_{index + 1}"
        x, y = polar_point(approach_length, bearing)
        approach_nodes.append(SyntheticNode(node_id, x, y))
        ring_index = nearest_ring_index(bearing, ring_count)
        approach_connections.append((node_id, f"r{ring_index}", bearing))
    edges = []
    for index in range(ring_count):
        mid_angle = math.radians((index + 0.5) * 360 / ring_count)
        end_angle = math.radians(((index + 1) % ring_count) * 360 / ring_count)
        ring_shape = [
            (ring_nodes[index].x, ring_nodes[index].y),
            roundabout_ring_point(options.roundabout_shape, mid_angle, radius, naturalness, phase),
            (ring_nodes[(index + 1) % ring_count].x, ring_nodes[(index + 1) % ring_count].y),
        ]
        edges.append(
            SyntheticEdge(
                f"ring_{index}",
                f"r{index}",
                f"r{(index + 1) % ring_count}",
                lanes=ring_lanes,
                speed=9.0,
                priority=4,
                shape=ring_shape,
            )
        )
    ring_node_by_id = {node.node_id: node for node in ring_nodes}
    for approach_id, ring_id, bearing in approach_connections:
        approach = next(node for node in approach_nodes if node.node_id == approach_id)
        ring = ring_node_by_id[ring_id]
        in_shape = natural_shape((approach.x, approach.y), (ring.x, ring.y), rng, max_offset=3.0 * naturalness, points=6)
        out_shape = list(reversed(in_shape))
        edges.append(SyntheticEdge(f"{approach_id}_to_{ring_id}", approach_id, ring_id, lanes=1, speed=9.0, priority=2, shape=in_shape))
        edges.append(SyntheticEdge(f"{ring_id}_to_{approach_id}", ring_id, approach_id, lanes=1, speed=9.0, priority=2, shape=out_shape))
    tags = [
        "synthetic",
        "clean",
        "roundabout",
        options.roundabout_shape,
        "intersection",
        "merge",
        "yield",
        "same_direction",
        "exit",
        f"{ring_lanes}_lane_roundabout",
    ]
    if ring_lanes >= 2:
        tags.extend(["multi_lane", "adjacent_lane", "lane_change", "cut_in"])
    return SyntheticMapSpec(
        map_id=f"generated_roundabout_{variant_index:03d}",
        road_type="roundabout",
        description=f"A clean generated {ring_lanes}-lane {options.roundabout_shape} roundabout with approach bearings {format_degrees(bearings)}.",
        tags=tags,
        nodes=[*ring_nodes, *approach_nodes],
        edges=edges,
    )


def bidirectional_radial_edges(
    outer_nodes: list[str],
    nodes: list[SyntheticNode],
    lanes: int,
    speed: float,
    rng: random.Random,
    naturalness: float,
) -> list[SyntheticEdge]:
    node_by_id = {node.node_id: node for node in nodes}
    center = node_by_id["center"]
    edges = []
    for node_id in outer_nodes:
        node = node_by_id[node_id]
        inbound_shape = natural_shape((node.x, node.y), (center.x, center.y), rng, max_offset=2.5 * naturalness, points=5)
        outbound_shape = list(reversed(inbound_shape))
        edges.append(SyntheticEdge(f"{node_id}_in", node_id, "center", lanes=lanes, speed=speed, priority=2, shape=inbound_shape))
        edges.append(SyntheticEdge(f"{node_id}_out", "center", node_id, lanes=lanes, speed=speed, priority=2, shape=outbound_shape))
    return edges


def divided_bidirectional_lane_edges(
    center_shape: list[Point],
    lane_count_each: int,
    speed: float,
    priority: int,
) -> tuple[list[SyntheticNode], list[SyntheticEdge]]:
    nodes: list[SyntheticNode] = []
    edges: list[SyntheticEdge] = []
    for lane_index, offset in enumerate(divided_lane_offsets(lane_count_each, side=1.0)):
        shape = offset_polyline(center_shape, offset)
        start_id = f"forward_{lane_index}_start"
        end_id = f"forward_{lane_index}_end"
        nodes.extend([SyntheticNode(start_id, *shape[0]), SyntheticNode(end_id, *shape[-1])])
        edges.append(
            SyntheticEdge(
                edge_id=f"forward_carriageway_{lane_index}",
                from_node=start_id,
                to_node=end_id,
                lanes=1,
                speed=speed,
                priority=priority,
                shape=shape,
            )
        )

    for lane_index, offset in enumerate(divided_lane_offsets(lane_count_each, side=-1.0)):
        shape = list(reversed(offset_polyline(center_shape, offset)))
        start_id = f"backward_{lane_index}_start"
        end_id = f"backward_{lane_index}_end"
        nodes.extend([SyntheticNode(start_id, *shape[0]), SyntheticNode(end_id, *shape[-1])])
        edges.append(
            SyntheticEdge(
                edge_id=f"backward_carriageway_{lane_index}",
                from_node=start_id,
                to_node=end_id,
                lanes=1,
                speed=speed,
                priority=priority,
                shape=shape,
            )
        )

    return nodes, edges


def divided_lane_offsets(
    lane_count_each: int,
    side: float,
    lane_width: float = LANE_WIDTH_M,
    median_gap: float = DEFAULT_MEDIAN_GAP_M,
) -> list[float]:
    # SUMO offsets one-lane edge geometry by roughly half a lane width. Add a full
    # lane width here so the rendered gap between the inner lane boundaries matches
    # the requested median gap.
    inner_lane_offset = median_gap / 2.0 + lane_width
    return [side * (inner_lane_offset + lane_index * lane_width) for lane_index in range(max(1, lane_count_each))]


def smooth_spec_edges(spec: SyntheticMapSpec, samples: int) -> SyntheticMapSpec:
    smoothed_edges = []
    for edge in spec.edges:
        if len(edge.shape) < 4:
            smoothed_edges.append(edge)
            continue
        if spec.road_type == "curve_road":
            smooth_shape = resample_polyline(edge.shape, samples)
        else:
            smooth_shape = smooth_polyline(edge.shape, samples)
        smoothed_edges.append(
            SyntheticEdge(
                edge_id=edge.edge_id,
                from_node=edge.from_node,
                to_node=edge.to_node,
                lanes=edge.lanes,
                speed=edge.speed,
                priority=edge.priority,
                shape=smooth_shape,
            )
        )
    return SyntheticMapSpec(
        map_id=spec.map_id,
        road_type=spec.road_type,
        description=spec.description,
        tags=spec.tags,
        nodes=spec.nodes,
        edges=smoothed_edges,
    )


def smooth_polyline(points: list[Point], samples: int) -> list[Point]:
    if len(points) < 4 or samples <= len(points):
        return points

    result: list[Point] = []
    segments = len(points) - 1
    for sample_index in range(samples):
        position = sample_index * segments / (samples - 1)
        index = min(int(math.floor(position)), segments - 1)
        t = position - index
        p0 = points[max(0, index - 1)]
        p1 = points[index]
        p2 = points[index + 1]
        p3 = points[min(len(points) - 1, index + 2)]
        result.append(catmull_rom_point(p0, p1, p2, p3, t))

    result[0] = points[0]
    result[-1] = points[-1]
    return dedupe_consecutive_points(result)


def resample_polyline(points: list[Point], samples: int) -> list[Point]:
    if len(points) < 2 or samples <= len(points):
        return points

    segment_lengths = [
        math.hypot(second[0] - first[0], second[1] - first[1])
        for first, second in zip(points, points[1:])
    ]
    total_length = sum(segment_lengths)
    if total_length == 0:
        return points

    result = [points[0]]
    segment_index = 0
    distance_before_segment = 0.0
    for sample_index in range(1, samples - 1):
        target_distance = total_length * sample_index / (samples - 1)
        while (
            segment_index < len(segment_lengths) - 1
            and distance_before_segment + segment_lengths[segment_index] < target_distance
        ):
            distance_before_segment += segment_lengths[segment_index]
            segment_index += 1

        segment_length = segment_lengths[segment_index]
        if segment_length == 0:
            result.append(points[segment_index])
            continue
        ratio = (target_distance - distance_before_segment) / segment_length
        start = points[segment_index]
        end = points[segment_index + 1]
        x = start[0] + (end[0] - start[0]) * ratio
        y = start[1] + (end[1] - start[1]) * ratio
        result.append((round(x, 3), round(y, 3)))
    result.append(points[-1])
    return dedupe_consecutive_points(result)


def catmull_rom_point(p0: Point, p1: Point, p2: Point, p3: Point, t: float) -> Point:
    t2 = t * t
    t3 = t2 * t
    x = 0.5 * (
        2 * p1[0]
        + (-p0[0] + p2[0]) * t
        + (2 * p0[0] - 5 * p1[0] + 4 * p2[0] - p3[0]) * t2
        + (-p0[0] + 3 * p1[0] - 3 * p2[0] + p3[0]) * t3
    )
    y = 0.5 * (
        2 * p1[1]
        + (-p0[1] + p2[1]) * t
        + (2 * p0[1] - 5 * p1[1] + 4 * p2[1] - p3[1]) * t2
        + (-p0[1] + 3 * p1[1] - 3 * p2[1] + p3[1]) * t3
    )
    return (round(x, 3), round(y, 3))


def dedupe_consecutive_points(points: list[Point], tolerance: float = 1e-6) -> list[Point]:
    result: list[Point] = []
    for point in points:
        if not result or math.hypot(point[0] - result[-1][0], point[1] - result[-1][1]) > tolerance:
            result.append(point)
    return result


def curve_with_tangents(
    direction: str,
    turn_angle_deg: float,
    radius: float,
    tangent_length: float,
    points: int,
) -> list[Point]:
    sign = 1.0 if direction == "left" else -1.0
    arc_points = max(8, points - 4)
    center = (0.0, sign * radius)
    start_angle = -sign * 90.0
    end_angle = start_angle + sign * turn_angle_deg
    approach = [(-tangent_length, 0.0), (0.0, 0.0)]
    arc = arc_polyline(center=center, radius=radius, start_deg=start_angle, end_deg=end_angle, points=arc_points)
    final_heading = math.radians(sign * turn_angle_deg)
    exit_end = (
        arc[-1][0] + tangent_length * math.cos(final_heading),
        arc[-1][1] + tangent_length * math.sin(final_heading),
    )
    return dedupe_consecutive_points([*approach, *arc[1:], (round(exit_end[0], 3), round(exit_end[1], 3))])


def roundabout_ring_point(
    shape_name: str,
    angle: float,
    base_radius: float,
    naturalness: float,
    phase: float,
) -> Point:
    c = math.cos(angle)
    s = math.sin(angle)
    name = shape_name.lower()
    if name == "ellipse":
        return (round(base_radius * 1.35 * c, 3), round(base_radius * 0.82 * s, 3))
    if name == "oval":
        return superellipse_point(base_radius * 1.45, base_radius * 0.75, angle, exponent=3.2)
    if name == "peanut":
        radius = base_radius * (1.0 + 0.24 * math.cos(2.0 * angle))
        return (round(radius * c, 3), round(radius * s, 3))
    if name == "teardrop":
        radius = base_radius * (1.0 + 0.28 * math.cos(angle))
        return (round(radius * c, 3), round(radius * s, 3))
    if name == "kidney":
        x = base_radius * (1.08 * c + 0.18 * math.sin(2.0 * angle))
        y = base_radius * (0.92 * s + 0.10 * math.sin(angle + 0.6))
        return (round(x, 3), round(y, 3))
    if name == "rounded_triangle":
        radius = base_radius * (1.0 + 0.18 * math.cos(3.0 * angle + phase))
        return (round(radius * c, 3), round(radius * s, 3))
    if name == "rounded_square":
        return superellipse_point(base_radius * 1.05, base_radius * 1.05, angle, exponent=4.0)
    if name == "offset_circle":
        return (round(base_radius * c + base_radius * 0.18, 3), round(base_radius * s - base_radius * 0.08, 3))
    if name == "asymmetric_blob":
        radius = base_radius * (
            1.0
            + (0.08 + 0.06 * naturalness) * math.sin(3.0 * angle + phase)
            + 0.06 * math.sin(5.0 * angle + phase / 2.0)
        )
        return (round(radius * c, 3), round(radius * s, 3))
    return (round(base_radius * c, 3), round(base_radius * s, 3))


def superellipse_point(rx: float, ry: float, angle: float, exponent: float) -> Point:
    c = math.cos(angle)
    s = math.sin(angle)
    x = rx * math.copysign(abs(c) ** (2.0 / exponent), c)
    y = ry * math.copysign(abs(s) ** (2.0 / exponent), s)
    return (round(x, 3), round(y, 3))


def radial_adjust(point: Point, offset: float) -> Point:
    length = math.hypot(point[0], point[1])
    if length == 0:
        return point
    return (round(point[0] + point[0] / length * offset, 3), round(point[1] + point[1] / length * offset, 3))


def offset_polyline(points: list[Point], offset: float) -> list[Point]:
    if len(points) < 2:
        return points
    result = []
    for index, point in enumerate(points):
        if index == 0:
            tangent = (points[1][0] - point[0], points[1][1] - point[1])
        elif index == len(points) - 1:
            tangent = (point[0] - points[index - 1][0], point[1] - points[index - 1][1])
        else:
            tangent = (points[index + 1][0] - points[index - 1][0], points[index + 1][1] - points[index - 1][1])
        length = math.hypot(tangent[0], tangent[1])
        if length == 0:
            result.append(point)
            continue
        normal = (-tangent[1] / length, tangent[0] / length)
        result.append((round(point[0] + normal[0] * offset, 3), round(point[1] + normal[1] * offset, 3)))
    return result


def natural_shape(
    start: Point,
    end: Point,
    rng: random.Random,
    max_offset: float,
    points: int,
) -> list[Point]:
    if points < 2:
        return [start, end]

    dx = end[0] - start[0]
    dy = end[1] - start[1]
    length = math.hypot(dx, dy)
    if length == 0:
        return [start for _ in range(points)]

    nx = -dy / length
    ny = dx / length
    primary = rng.uniform(-max_offset, max_offset)
    secondary = rng.uniform(-max_offset * 0.35, max_offset * 0.35)
    phase = rng.uniform(0.0, math.pi)
    shape = []
    for index in range(points):
        t = index / (points - 1)
        base_x = start[0] + dx * t
        base_y = start[1] + dy * t
        envelope = math.sin(math.pi * t)
        offset = envelope * (primary + secondary * math.sin(2 * math.pi * t + phase))
        shape.append((round(base_x + nx * offset, 3), round(base_y + ny * offset, 3)))
    return shape


def bezier_polyline(start: Point, control_a: Point, control_b: Point, end: Point, points: int) -> list[Point]:
    shape = []
    for index in range(points):
        t = index / (points - 1)
        x = (
            (1 - t) ** 3 * start[0]
            + 3 * (1 - t) ** 2 * t * control_a[0]
            + 3 * (1 - t) * t**2 * control_b[0]
            + t**3 * end[0]
        )
        y = (
            (1 - t) ** 3 * start[1]
            + 3 * (1 - t) ** 2 * t * control_a[1]
            + 3 * (1 - t) * t**2 * control_b[1]
            + t**3 * end[1]
        )
        shape.append((round(x, 3), round(y, 3)))
    return shape


def arc_polyline(center: Point, radius: float, start_deg: float, end_deg: float, points: int) -> list[Point]:
    shape = []
    for index in range(points):
        ratio = index / (points - 1)
        angle = math.radians(start_deg + (end_deg - start_deg) * ratio)
        x = center[0] + radius * math.cos(angle)
        y = center[1] + radius * math.sin(angle)
        shape.append((round(x, 3), round(y, 3)))
    return shape


def s_curve_polyline(length: float, amplitude: float, points: int) -> list[Point]:
    shape = []
    for index in range(points):
        t = index / (points - 1)
        x = -length / 2.0 + length * t
        y = amplitude * math.sin(2.0 * math.pi * (t - 0.25))
        shape.append((round(x, 3), round(y, 3)))
    return shape


def polar_point(distance: float, bearing_deg: float) -> Point:
    angle = math.radians(bearing_deg)
    return (round(distance * math.cos(angle), 3), round(distance * math.sin(angle), 3))


def nearest_ring_index(bearing_deg: float, ring_count: int) -> int:
    normalized = bearing_deg % 360.0
    return int(round(normalized / (360.0 / ring_count))) % ring_count


def default_roundabout_bearings(variant_index: int, rng: random.Random, naturalness: float) -> list[float]:
    if variant_index % 3 == 1:
        base = [18.0, 96.0, 204.0, 306.0]
    elif variant_index % 3 == 2:
        base = [350.0, 72.0, 154.0, 235.0, 302.0]
    else:
        base = [25.0, 135.0, 258.0]
    return [round((angle + rng.uniform(-8.0, 8.0) * naturalness) % 360.0, 1) for angle in base]


def parse_degrees(value: str | None) -> list[float] | None:
    if not value:
        return None
    degrees = [float(item.strip()) % 360.0 for item in value.split(",") if item.strip()]
    return degrees or None


def format_degrees(values: list[float]) -> str:
    return ",".join(f"{value:.1f}" for value in values)


def write_nodes(path: Path, nodes: list[SyntheticNode]) -> Path:
    root = ET.Element("nodes")
    for node in nodes:
        ET.SubElement(
            root,
            "node",
            {
                "id": node.node_id,
                "x": format_number(node.x),
                "y": format_number(node.y),
                "type": node.node_type,
            },
        )
    write_xml(path, root)
    return path


def write_edges(path: Path, edges: list[SyntheticEdge]) -> Path:
    root = ET.Element("edges")
    for edge in edges:
        attrs = {
            "id": edge.edge_id,
            "from": edge.from_node,
            "to": edge.to_node,
            "numLanes": str(edge.lanes),
            "speed": format_number(edge.speed),
            "priority": str(edge.priority),
        }
        if edge.shape:
            attrs["shape"] = " ".join(f"{format_number(x)},{format_number(y)}" for x, y in edge.shape)
        ET.SubElement(root, "edge", attrs)
    write_xml(path, root)
    return path


def write_generation_spec(path: Path, spec: SyntheticMapSpec) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = asdict(spec)
    for edge in payload["edges"]:
        edge["estimated_length_m"] = round(polyline_length(edge["shape"]), 3) if edge["shape"] else None
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    return path


def polyline_length(points: list[Point]) -> float:
    return sum(math.hypot(second[0] - first[0], second[1] - first[1]) for first, second in zip(points, points[1:]))


def write_xml(path: Path, root: ET.Element) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tree = ET.ElementTree(root)
    ET.indent(tree, space="  ")
    tree.write(path, encoding="utf-8", xml_declaration=True)


def format_number(value: float) -> str:
    return f"{value:.3f}".rstrip("0").rstrip(".")


def project_relative(path: Path | None) -> str | None:
    if path is None:
        return None
    try:
        return str(path.resolve().relative_to(PROJECT_ROOT))
    except ValueError:
        return str(path)


if __name__ == "__main__":
    raise SystemExit(main())
