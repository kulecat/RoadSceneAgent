"""Parse SUMO net.xml files into a compact Python representation."""

from __future__ import annotations

import xml.etree.ElementTree as ET
from dataclasses import dataclass, field
from pathlib import Path

Point = tuple[float, float]


@dataclass(frozen=True)
class SumoLane:
    lane_id: str
    edge_id: str
    index: int
    speed: float | None
    length: float | None
    width: float | None
    shape: list[Point]


@dataclass(frozen=True)
class SumoEdge:
    edge_id: str
    from_node: str | None
    to_node: str | None
    function: str | None
    priority: str | None
    lanes: list[SumoLane] = field(default_factory=list)

    @property
    def is_internal(self) -> bool:
        return self.function == "internal" or self.edge_id.startswith(":")


@dataclass(frozen=True)
class SumoConnection:
    from_edge: str
    to_edge: str
    from_lane_index: int
    to_lane_index: int
    via: str | None = None

    @property
    def from_lane_id(self) -> str:
        return f"{self.from_edge}_{self.from_lane_index}"

    @property
    def to_lane_id(self) -> str:
        return f"{self.to_edge}_{self.to_lane_index}"


@dataclass(frozen=True)
class SumoJunction:
    junction_id: str
    junction_type: str | None
    x: float | None
    y: float | None
    shape: list[Point]
    incoming_lanes: list[str]
    internal_lanes: list[str]


@dataclass
class SumoNetwork:
    edges: dict[str, SumoEdge]
    lanes: dict[str, SumoLane]
    connections: list[SumoConnection]
    junctions: dict[str, SumoJunction]

    @property
    def public_edges(self) -> dict[str, SumoEdge]:
        return {edge_id: edge for edge_id, edge in self.edges.items() if not edge.is_internal}


def parse_shape(value: str | None) -> list[Point]:
    if not value:
        return []

    points: list[Point] = []
    for item in value.split():
        x_text, y_text = item.split(",", maxsplit=1)
        points.append((float(x_text), float(y_text)))
    return points


def parse_optional_float(value: str | None) -> float | None:
    return float(value) if value not in (None, "") else None


def parse_sumo_net(path: str | Path) -> SumoNetwork:
    tree = ET.parse(path)
    root = tree.getroot()

    edges: dict[str, SumoEdge] = {}
    lanes: dict[str, SumoLane] = {}

    for edge_node in root.findall("edge"):
        edge_id = edge_node.attrib["id"]
        edge_lanes: list[SumoLane] = []
        for lane_node in edge_node.findall("lane"):
            lane = SumoLane(
                lane_id=lane_node.attrib["id"],
                edge_id=edge_id,
                index=int(lane_node.attrib.get("index", "0")),
                speed=parse_optional_float(lane_node.attrib.get("speed")),
                length=parse_optional_float(lane_node.attrib.get("length")),
                width=parse_optional_float(lane_node.attrib.get("width")),
                shape=parse_shape(lane_node.attrib.get("shape")),
            )
            lanes[lane.lane_id] = lane
            edge_lanes.append(lane)

        edges[edge_id] = SumoEdge(
            edge_id=edge_id,
            from_node=edge_node.attrib.get("from"),
            to_node=edge_node.attrib.get("to"),
            function=edge_node.attrib.get("function"),
            priority=edge_node.attrib.get("priority"),
            lanes=edge_lanes,
        )

    connections: list[SumoConnection] = []
    for connection_node in root.findall("connection"):
        from_edge = connection_node.attrib.get("from")
        to_edge = connection_node.attrib.get("to")
        if not from_edge or not to_edge:
            continue
        connections.append(
            SumoConnection(
                from_edge=from_edge,
                to_edge=to_edge,
                from_lane_index=int(connection_node.attrib.get("fromLane", "0")),
                to_lane_index=int(connection_node.attrib.get("toLane", "0")),
                via=connection_node.attrib.get("via"),
            )
        )

    junctions: dict[str, SumoJunction] = {}
    for junction_node in root.findall("junction"):
        junction_id = junction_node.attrib["id"]
        junctions[junction_id] = SumoJunction(
            junction_id=junction_id,
            junction_type=junction_node.attrib.get("type"),
            x=parse_optional_float(junction_node.attrib.get("x")),
            y=parse_optional_float(junction_node.attrib.get("y")),
            shape=parse_shape(junction_node.attrib.get("shape")),
            incoming_lanes=junction_node.attrib.get("incLanes", "").split(),
            internal_lanes=junction_node.attrib.get("intLanes", "").split(),
        )

    return SumoNetwork(edges=edges, lanes=lanes, connections=connections, junctions=junctions)
