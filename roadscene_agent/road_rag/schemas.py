"""Schemas used by the lightweight map retrieval module."""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field, field_validator

Point2D = tuple[float, float]


class SourceInfo(BaseModel):
    type: str = "manual"
    region: str | None = None
    osm_bbox: list[float] | None = None


class FilesInfo(BaseModel):
    osm: str | None = None
    bev_image: str | None = None
    map_info: str | None = None
    sumo_net: str | None = None
    sumo_node: str | None = None
    sumo_edge: str | None = None


class Lane(BaseModel):
    lane_id: str
    lane_type: str = "unknown"
    centerline: list[Point2D]
    boundary_left: list[Point2D] = Field(default_factory=list)
    boundary_right: list[Point2D] = Field(default_factory=list)
    successors: list[str] = Field(default_factory=list)
    predecessors: list[str] = Field(default_factory=list)
    tags: list[str] = Field(default_factory=list)


class LaneGraph(BaseModel):
    nodes: list[str] = Field(default_factory=list)
    edges: list[tuple[str, str]] = Field(default_factory=list)

    @field_validator("edges", mode="before")
    @classmethod
    def normalize_edges(cls, value: Any) -> list[tuple[str, str]]:
        if value is None:
            return []

        normalized: list[tuple[str, str]] = []
        for edge in value:
            if isinstance(edge, dict):
                start = edge.get("from") or edge.get("source")
                end = edge.get("to") or edge.get("target")
                if start and end:
                    normalized.append((str(start), str(end)))
            elif isinstance(edge, (list, tuple)) and len(edge) >= 2:
                normalized.append((str(edge[0]), str(edge[1])))
        return normalized


class RetrievalFeatures(BaseModel):
    supported_scenario_types: list[str] = Field(default_factory=list)
    available_maneuvers: list[str] = Field(default_factory=list)
    conflict_patterns: list[str] = Field(default_factory=list)
    min_lane_length_m: float | None = None
    max_curve_complexity: str | None = None


class RouteTemplate(BaseModel):
    name: str
    maneuver: str
    lane_sequence: list[str]
    actor_role: str | None = None
    relation: str | None = None
    tags: list[str] = Field(default_factory=list)


class MapInfo(BaseModel):
    map_id: str
    source: SourceInfo = Field(default_factory=SourceInfo)
    files: FilesInfo = Field(default_factory=FilesInfo)
    coordinate_system: str = "bev_pixel"
    scale: float = 1.0
    road_type: str
    description: str = ""
    tags: list[str] = Field(default_factory=list)
    topology: dict[str, Any] = Field(default_factory=dict)
    retrieval_features: RetrievalFeatures = Field(default_factory=RetrievalFeatures)
    lanes: list[Lane] = Field(default_factory=list)
    lane_graph: LaneGraph = Field(default_factory=LaneGraph)
    route_templates: list[RouteTemplate] = Field(default_factory=list)
    conflict_candidates: list[dict[str, Any]] = Field(default_factory=list)
    quality: dict[str, Any] = Field(default_factory=dict)

    def lane_by_id(self) -> dict[str, Lane]:
        return {lane.lane_id: lane for lane in self.lanes}

    def retrieval_text(self) -> str:
        fields: list[str] = [
            self.map_id,
            self.road_type,
            self.description,
            " ".join(self.tags),
            " ".join(self.retrieval_features.supported_scenario_types),
            " ".join(self.retrieval_features.available_maneuvers),
            " ".join(self.retrieval_features.conflict_patterns),
        ]
        for key, value in sorted(self.topology.items()):
            fields.append(f"{key}:{value}")
        for route in self.route_templates:
            fields.extend([route.name, route.maneuver, route.actor_role or "", route.relation or ""])
            fields.extend(route.tags)
        return " ".join(part for part in fields if part)


class ActorRequirement(BaseModel):
    role: str
    maneuver: str
    relation: str | None = None


class RiskRequirements(BaseModel):
    target_ttc: float | None = None
    min_distance: float | None = None
    collision_expected: bool | None = None


class ScenarioQuery(BaseModel):
    raw_text: str
    scenario_type: str
    required_road_types: list[str] = Field(default_factory=list)
    required_tags: list[str] = Field(default_factory=list)
    required_topology: dict[str, Any] = Field(default_factory=dict)
    actor_requirements: list[ActorRequirement] = Field(default_factory=list)
    risk_requirements: RiskRequirements = Field(default_factory=RiskRequirements)
    requires_conflict_point: bool = False
    semantic_text: str = ""

    def expanded_text(self) -> str:
        parts = [
            self.raw_text,
            self.scenario_type,
            " ".join(self.required_road_types),
            " ".join(self.required_tags),
            self.semantic_text,
        ]
        for actor in self.actor_requirements:
            parts.extend([actor.role, actor.maneuver, actor.relation or ""])
        for key, value in sorted(self.required_topology.items()):
            parts.append(f"{key}:{value}")
        return " ".join(part for part in parts if part)


class RetrievalScore(BaseModel):
    total: float
    topology: float
    tags: float
    semantic: float
    route_feasibility: float
    map_quality: float


class RetrievalResult(BaseModel):
    map_info: MapInfo
    score: RetrievalScore
    route_candidates: list[RouteTemplate] = Field(default_factory=list)
    conflict_points: list[Point2D] = Field(default_factory=list)
    reasons: list[str] = Field(default_factory=list)


class MapFailure(BaseModel):
    map_id: str
    reasons: list[str]


class RetrievalReport(BaseModel):
    query: ScenarioQuery
    results: list[RetrievalResult]
    failures: list[MapFailure] = Field(default_factory=list)
