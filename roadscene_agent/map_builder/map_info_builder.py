"""Build RoadSceneAgent MapInfo objects from parsed SUMO networks."""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from pathlib import Path

from roadscene_agent.map_builder.sumo_net_parser import Point, SumoLane, SumoNetwork
from roadscene_agent.road_rag.schemas import (
    FilesInfo,
    Lane,
    LaneGraph,
    MapInfo,
    RetrievalFeatures,
    RouteTemplate,
    SourceInfo,
)


@dataclass
class MapBuildMetadata:
    map_id: str
    road_type: str | None = None
    description: str = ""
    tags: list[str] = field(default_factory=list)
    source_type: str = "osm"
    source_region: str | None = None
    osm_bbox: list[float] | None = None
    osm_path: str | None = None
    sumo_net_path: str | None = None
    bev_image_path: str | None = None
    map_info_path: str | None = None


def build_map_info(network: SumoNetwork, metadata: MapBuildMetadata) -> MapInfo:
    raw_public_lanes = {
        lane_id: lane
        for lane_id, lane in network.lanes.items()
        if lane.edge_id in network.public_edges and len(lane.shape) >= 2
    }
    public_lanes, pruning_stats = prune_to_main_lane_component(
        network,
        raw_public_lanes,
        preserve_disconnected_components=should_preserve_disconnected_components(metadata),
    )
    successor_map: dict[str, set[str]] = {lane_id: set() for lane_id in public_lanes}
    predecessor_map: dict[str, set[str]] = {lane_id: set() for lane_id in public_lanes}

    graph_edges: list[tuple[str, str]] = []
    for connection in network.connections:
        from_lane = connection.from_lane_id
        to_lane = connection.to_lane_id
        if from_lane not in public_lanes or to_lane not in public_lanes:
            continue
        successor_map[from_lane].add(to_lane)
        predecessor_map[to_lane].add(from_lane)
        graph_edges.append((from_lane, to_lane))

    route_templates = build_route_templates(network, public_lanes)
    road_type = metadata.road_type or infer_road_type(network, route_templates, public_lanes)
    topology = infer_topology(network, public_lanes, route_templates, road_type, metadata.tags)
    tags = infer_tags(metadata.tags, road_type, topology, route_templates)

    lanes = [
        Lane(
            lane_id=lane_id,
            lane_type=infer_lane_type(lane, route_templates),
            centerline=lane.shape,
            boundary_left=offset_polyline(lane.shape, (lane.width or 3.2) / 2.0),
            boundary_right=offset_polyline(lane.shape, -(lane.width or 3.2) / 2.0),
            successors=sorted(successor_map[lane_id]),
            predecessors=sorted(predecessor_map[lane_id]),
            tags=infer_lane_tags(lane, route_templates),
        )
        for lane_id, lane in sorted(public_lanes.items())
    ]

    retrieval_features = RetrievalFeatures(
        supported_scenario_types=infer_supported_scenarios(topology, tags, route_templates),
        available_maneuvers=sorted({route.maneuver for route in route_templates}),
        conflict_patterns=infer_conflict_patterns(topology, tags, route_templates),
        min_lane_length_m=min_lane_length(public_lanes.values()),
        max_curve_complexity=infer_curve_complexity(public_lanes.values()),
    )

    map_info = MapInfo(
        map_id=metadata.map_id,
        source=SourceInfo(type=metadata.source_type, region=metadata.source_region, osm_bbox=metadata.osm_bbox),
        files=FilesInfo(
            osm=metadata.osm_path,
            sumo_net=metadata.sumo_net_path,
            bev_image=metadata.bev_image_path,
            map_info=metadata.map_info_path,
        ),
        coordinate_system="sumo_world",
        scale=1.0,
        road_type=road_type,
        description=metadata.description or build_default_description(road_type, tags, topology),
        tags=tags,
        topology=topology,
        retrieval_features=retrieval_features,
        lanes=lanes,
        lane_graph=LaneGraph(nodes=sorted(public_lanes), edges=sorted(set(graph_edges))),
        route_templates=route_templates,
        quality={"disconnected_component_pruning": pruning_stats},
    )
    return map_info


def write_map_info(map_info: MapInfo, path: str | Path) -> Path:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("w", encoding="utf-8") as fh:
        json.dump(map_info.model_dump(mode="json"), fh, ensure_ascii=False, indent=2)
    return target


def prune_to_main_lane_component(
    network: SumoNetwork,
    public_lanes: dict[str, SumoLane],
    preserve_disconnected_components: bool = False,
) -> tuple[dict[str, SumoLane], dict[str, object]]:
    if len(public_lanes) <= 1:
        return public_lanes, pruning_report(public_lanes, public_lanes, 1 if public_lanes else 0)

    components = connected_lane_components(network, public_lanes)
    if preserve_disconnected_components:
        report = pruning_report(public_lanes, public_lanes, len(components))
        report["enabled"] = False
        report["reason"] = "preserve_disconnected_components"
        return public_lanes, report

    if len(components) <= 1:
        return public_lanes, pruning_report(public_lanes, public_lanes, len(components))

    kept_component = max(
        components,
        key=lambda component: (len(component), total_lane_length(public_lanes[lane_id] for lane_id in component)),
    )
    kept_lanes = {lane_id: lane for lane_id, lane in public_lanes.items() if lane_id in kept_component}
    return kept_lanes, pruning_report(public_lanes, kept_lanes, len(components))


def should_preserve_disconnected_components(metadata: MapBuildMetadata) -> bool:
    tags = set(metadata.tags)
    return metadata.source_type == "synthetic_sumo" and bool({"divided", "median"} & tags)


def connected_lane_components(
    network: SumoNetwork,
    public_lanes: dict[str, SumoLane],
) -> list[set[str]]:
    adjacency: dict[str, set[str]] = {lane_id: set() for lane_id in public_lanes}

    def connect(first: str, second: str) -> None:
        if first == second or first not in adjacency or second not in adjacency:
            return
        adjacency[first].add(second)
        adjacency[second].add(first)

    lanes_by_edge: dict[str, list[str]] = {}
    for lane_id, lane in public_lanes.items():
        lanes_by_edge.setdefault(lane.edge_id, []).append(lane_id)
    for lane_ids in lanes_by_edge.values():
        for index, lane_id in enumerate(lane_ids):
            for other_lane_id in lane_ids[index + 1 :]:
                connect(lane_id, other_lane_id)

    for connection in network.connections:
        connect(connection.from_lane_id, connection.to_lane_id)

    lanes_by_junction: dict[str, list[str]] = {}
    for lane_id, lane in public_lanes.items():
        edge = network.public_edges.get(lane.edge_id)
        if edge is None:
            continue
        for junction_id in (edge.from_node, edge.to_node):
            if junction_id:
                lanes_by_junction.setdefault(junction_id, []).append(lane_id)
    for lane_ids in lanes_by_junction.values():
        for index, lane_id in enumerate(lane_ids):
            for other_lane_id in lane_ids[index + 1 :]:
                connect(lane_id, other_lane_id)

    connect_nearby_lane_endpoints(public_lanes, connect)

    components: list[set[str]] = []
    visited: set[str] = set()
    for lane_id in sorted(public_lanes):
        if lane_id in visited:
            continue
        stack = [lane_id]
        component: set[str] = set()
        visited.add(lane_id)
        while stack:
            current = stack.pop()
            component.add(current)
            for neighbor in adjacency[current]:
                if neighbor in visited:
                    continue
                visited.add(neighbor)
                stack.append(neighbor)
        components.append(component)

    return components


def connect_nearby_lane_endpoints(
    public_lanes: dict[str, SumoLane],
    connect,
    threshold_m: float = 2.0,
) -> None:
    endpoints: list[tuple[str, Point]] = []
    for lane_id, lane in public_lanes.items():
        endpoints.extend([(lane_id, lane.shape[0]), (lane_id, lane.shape[-1])])

    threshold_sq = threshold_m * threshold_m
    for index, (lane_id, point) in enumerate(endpoints):
        for other_lane_id, other_point in endpoints[index + 1 :]:
            if lane_id == other_lane_id:
                continue
            dx = point[0] - other_point[0]
            dy = point[1] - other_point[1]
            if dx * dx + dy * dy <= threshold_sq:
                connect(lane_id, other_lane_id)


def pruning_report(
    raw_public_lanes: dict[str, SumoLane],
    kept_lanes: dict[str, SumoLane],
    component_count: int,
) -> dict[str, object]:
    removed_lane_ids = sorted(set(raw_public_lanes) - set(kept_lanes))
    return {
        "enabled": True,
        "component_count": component_count,
        "input_lane_count": len(raw_public_lanes),
        "kept_lane_count": len(kept_lanes),
        "removed_lane_count": len(removed_lane_ids),
        "removed_lane_ids": removed_lane_ids[:100],
        "removed_lane_ids_truncated": len(removed_lane_ids) > 100,
    }


def total_lane_length(lanes) -> float:
    return sum(lane.length or polyline_length(lane.shape) for lane in lanes)


def polyline_length(points: list[Point]) -> float:
    return sum(math.hypot(second[0] - first[0], second[1] - first[1]) for first, second in zip(points, points[1:]))


def build_route_templates(
    network: SumoNetwork,
    public_lanes: dict[str, SumoLane],
) -> list[RouteTemplate]:
    routes: list[RouteTemplate] = []
    seen: set[tuple[str, tuple[str, ...]]] = set()

    for connection in network.connections:
        from_lane = connection.from_lane_id
        to_lane = connection.to_lane_id
        if from_lane not in public_lanes or to_lane not in public_lanes:
            continue

        maneuver = classify_maneuver(public_lanes[from_lane].shape, public_lanes[to_lane].shape)
        lane_sequence = [from_lane, to_lane]
        key = (maneuver, tuple(lane_sequence))
        if key in seen:
            continue
        seen.add(key)
        routes.append(
            RouteTemplate(
                name=f"route_{maneuver}_{len(routes) + 1}",
                maneuver=maneuver,
                lane_sequence=lane_sequence,
                actor_role=None,
                relation=None,
                tags=[maneuver],
            )
        )

    for lane_id, lane in sorted(public_lanes.items()):
        if lane.length and lane.length >= 20.0:
            key = ("straight", (lane_id,))
            if key in seen:
                continue
            seen.add(key)
            routes.append(
                RouteTemplate(
                    name=f"route_straight_{len(routes) + 1}",
                    maneuver="straight",
                    lane_sequence=[lane_id],
                    actor_role=None,
                    relation=None,
                    tags=["single_lane"],
                )
            )

    return routes


def classify_maneuver(from_shape: list[Point], to_shape: list[Point]) -> str:
    from_heading = segment_heading(from_shape[-2], from_shape[-1])
    to_heading = segment_heading(to_shape[0], to_shape[1])
    delta = normalize_angle(to_heading - from_heading)
    if delta > 35.0:
        return "left_turn"
    if delta < -35.0:
        return "right_turn"
    return "straight"


def segment_heading(start: Point, end: Point) -> float:
    return math.degrees(math.atan2(end[1] - start[1], end[0] - start[0]))


def normalize_angle(angle: float) -> float:
    while angle <= -180.0:
        angle += 360.0
    while angle > 180.0:
        angle -= 360.0
    return angle


def offset_polyline(points: list[Point], distance: float) -> list[Point]:
    if len(points) < 2:
        return []

    result: list[Point] = []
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
        result.append((round(point[0] + normal[0] * distance, 3), round(point[1] + normal[1] * distance, 3)))

    return result


def infer_lane_type(lane: SumoLane, routes: list[RouteTemplate]) -> str:
    maneuvers = {
        route.maneuver
        for route in routes
        if lane.lane_id in route.lane_sequence and route.maneuver != "straight"
    }
    if "left_turn" in maneuvers:
        return "left_turn"
    if "right_turn" in maneuvers:
        return "right_turn"
    return "straight"


def infer_lane_tags(lane: SumoLane, routes: list[RouteTemplate]) -> list[str]:
    tags = {"sumo", infer_lane_type(lane, routes)}
    if len([route for route in routes if lane.lane_id in route.lane_sequence]) > 1:
        tags.add("route_candidate")
    return sorted(tags)


def infer_road_type(
    network: SumoNetwork,
    routes: list[RouteTemplate],
    public_lanes: dict[str, SumoLane] | None = None,
) -> str:
    public_edge_ids = {lane.edge_id for lane in public_lanes.values()} if public_lanes is not None else set(network.public_edges)
    public_edges = {edge_id: edge for edge_id, edge in network.public_edges.items() if edge_id in public_edge_ids}
    junction_edge_counts = []
    for junction in network.junctions.values():
        incoming_edges = {lane_id.rsplit("_", maxsplit=1)[0] for lane_id in junction.incoming_lanes}
        public_incoming = incoming_edges & public_edge_ids
        if public_incoming:
            junction_edge_counts.append(len(public_incoming))

    if any(count >= 4 for count in junction_edge_counts):
        return "four_way_intersection"
    if any(count == 3 for count in junction_edge_counts):
        return "t_intersection"
    if has_merge(routes):
        return "merge_area"
    if max((len(edge.lanes) for edge in public_edges.values()), default=0) >= 2:
        return "multi_lane_straight"
    return "osm_road_network"


def infer_topology(
    network: SumoNetwork,
    public_lanes: dict[str, SumoLane],
    routes: list[RouteTemplate],
    road_type: str,
    tags: list[str],
) -> dict[str, object]:
    public_edge_ids = {lane.edge_id for lane in public_lanes.values()}
    public_edges = {edge_id: edge for edge_id, edge in network.public_edges.items() if edge_id in public_edge_ids}
    incoming_counts = []
    for junction in network.junctions.values():
        incoming_edges = {lane_id.rsplit("_", maxsplit=1)[0] for lane_id in junction.incoming_lanes}
        public_incoming = incoming_edges & public_edge_ids
        if public_incoming:
            incoming_counts.append(len(public_incoming))

    route_maneuvers = {route.maneuver for route in routes}
    predecessors_by_lane: dict[str, int] = {lane_id: 0 for lane_id in public_lanes}
    for connection in network.connections:
        to_lane = connection.to_lane_id
        if to_lane in predecessors_by_lane:
            predecessors_by_lane[to_lane] += 1

    has_ramp = "ramp" in tags or any("ramp" in edge.edge_id.lower() for edge in public_edges.values())
    has_merge_area = has_ramp or any(count > 1 for count in predecessors_by_lane.values())
    signalized_junction_ids = sorted(
        junction.junction_id
        for junction in network.junctions.values()
        if junction.junction_type == "traffic_light"
    )

    return {
        "intersection_type": intersection_type_from_road_type(road_type),
        "has_crosswalk": "crosswalk" in tags,
        "has_left_turn_lane": "left_turn" in route_maneuvers,
        "has_opposite_straight_lane": road_type in {"four_way_intersection", "t_intersection"} and "straight" in route_maneuvers,
        "has_adjacent_lane": max(
            (len([lane for lane in edge.lanes if lane.lane_id in public_lanes]) for edge in public_edges.values()),
            default=0,
        )
        >= 2,
        "has_merge_area": has_merge_area,
        "has_ramp": has_ramp,
        "max_incoming_edges_at_junction": max(incoming_counts, default=0),
        "has_traffic_signals": bool(signalized_junction_ids),
        "signalized_junction_ids": signalized_junction_ids,
    }


def intersection_type_from_road_type(road_type: str) -> str | None:
    if road_type == "four_way_intersection":
        return "four_way"
    if road_type == "t_intersection":
        return "t_intersection"
    return None


def infer_tags(
    base_tags: list[str],
    road_type: str,
    topology: dict[str, object],
    routes: list[RouteTemplate],
) -> list[str]:
    tags = set(base_tags)
    tags.update(["osm", road_type])
    tags.update(route.maneuver for route in routes)
    if topology.get("intersection_type"):
        tags.add("intersection")
    if topology.get("has_adjacent_lane"):
        tags.add("adjacent_lane")
    if topology.get("has_merge_area"):
        tags.add("merge")
    if topology.get("has_ramp"):
        tags.add("ramp")
    if topology.get("has_opposite_straight_lane"):
        tags.add("opposite_straight")
    if topology.get("has_traffic_signals"):
        tags.add("signalized")
    return sorted(tags)


def infer_supported_scenarios(
    topology: dict[str, object],
    tags: list[str],
    routes: list[RouteTemplate],
) -> list[str]:
    maneuvers = {route.maneuver for route in routes}
    scenarios: set[str] = set()
    if topology.get("has_left_turn_lane") and topology.get("has_opposite_straight_lane"):
        scenarios.add("left_turn_conflict")
    if topology.get("has_crosswalk"):
        scenarios.add("pedestrian_crossing")
    if topology.get("has_adjacent_lane"):
        scenarios.update(["cut_in", "lane_change"])
    if topology.get("has_merge_area") or "merge" in tags:
        scenarios.add("merge_conflict")
    if not scenarios and maneuvers:
        scenarios.add("generic")
    return sorted(scenarios)


def infer_conflict_patterns(
    topology: dict[str, object],
    tags: list[str],
    routes: list[RouteTemplate],
) -> list[str]:
    patterns: set[str] = set()
    maneuvers = {route.maneuver for route in routes}
    if "left_turn" in maneuvers and "straight" in maneuvers:
        patterns.add("left_turn_vs_straight")
    if topology.get("has_adjacent_lane"):
        patterns.add("same_direction_cut_in")
    if topology.get("has_merge_area") or "merge" in tags:
        patterns.add("ramp_or_lane_merge")
    return sorted(patterns)


def has_merge(routes: list[RouteTemplate]) -> bool:
    return any(route.maneuver == "merge" for route in routes)


def min_lane_length(lanes) -> float | None:
    lengths = [lane.length for lane in lanes if lane.length]
    return round(min(lengths), 3) if lengths else None


def infer_curve_complexity(lanes) -> str:
    max_turn = 0.0
    for lane in lanes:
        headings = [
            segment_heading(lane.shape[index], lane.shape[index + 1])
            for index in range(len(lane.shape) - 1)
        ]
        for first, second in zip(headings, headings[1:]):
            max_turn = max(max_turn, abs(normalize_angle(second - first)))
    if max_turn < 10.0:
        return "low"
    if max_turn < 45.0:
        return "medium"
    return "high"


def build_default_description(road_type: str, tags: list[str], topology: dict[str, object]) -> str:
    tag_text = ", ".join(tags[:8])
    intersection = topology.get("intersection_type")
    if intersection:
        return f"An OSM-derived {intersection} road structure with tags: {tag_text}."
    return f"An OSM-derived {road_type} road structure with tags: {tag_text}."
