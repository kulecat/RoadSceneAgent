"""Schemas for InteractionGraph-driven skill reuse."""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field


class ActorRole(BaseModel):
    actor_id: str
    role: str
    semantic_role: str
    actor_type: str = "vehicle"
    source: str = "scenario"


class ActorRolePlan(BaseModel):
    scenario_id: str
    vehicle_count: int
    actors: list[ActorRole]
    core_actor_ids: list[str] = Field(default_factory=list)
    background_actor_ids: list[str] = Field(default_factory=list)
    notes: list[str] = Field(default_factory=list)


class InteractionNode(BaseModel):
    actor_id: str
    role: str
    semantic_role: str


class InteractionEdge(BaseModel):
    edge_id: str
    actors: list[str]
    interaction_type: str
    priority: str
    target_ttc: float | None = None
    target_min_distance: float | None = None
    collision_expected: bool = False
    temporal_rule: dict[str, Any] = Field(default_factory=dict)


class InteractionGraph(BaseModel):
    scenario_id: str
    nodes: list[InteractionNode]
    edges: list[InteractionEdge]
    notes: list[str] = Field(default_factory=list)


class SkillMetadata(BaseModel):
    skill_name: str
    skill_type: str
    actor_count: int
    actor_roles: list[str]
    interaction_type: str
    required_map_conditions: dict[str, Any] = Field(default_factory=dict)
    required_primitives: list[str] = Field(default_factory=list)
    temporal_rule: dict[str, Any] = Field(default_factory=dict)
    safety_constraints: dict[str, Any] = Field(default_factory=dict)
    status: str = "metadata_only"


class SkillRetrievalItem(BaseModel):
    edge_id: str
    skill_name: str | None = None
    skill_type: str | None = None
    status: str | None = None
    executable: bool = False
    score: float = 0.0
    reasons: list[str] = Field(default_factory=list)
    missing_conditions: list[str] = Field(default_factory=list)


class SkillRetrievalReport(BaseModel):
    scenario_id: str
    items: list[SkillRetrievalItem]
    metadata_only_skills: list[str] = Field(default_factory=list)
    unsupported_edges: list[str] = Field(default_factory=list)


class OccupiedRegion(BaseModel):
    owner: str
    priority: str
    lanes: list[str] = Field(default_factory=list)
    s_range: tuple[float, float] | None = None
    time_range: tuple[float, float] | None = None
    conflict_points: list[tuple[float, float]] = Field(default_factory=list)


class SceneFragment(BaseModel):
    fragment_id: str
    skill_name: str
    fragment_type: str
    actors: list[str]
    interaction_edge_id: str | None = None
    route_sources: dict[str, str] = Field(default_factory=dict)
    occupied_region: OccupiedRegion
    primitive_plan: dict[str, Any] = Field(default_factory=dict)
    timing_plan: dict[str, Any] = Field(default_factory=dict)
    status: str = "draft"


class ResourceAllocationReport(BaseModel):
    scenario_id: str
    reserved_regions: list[OccupiedRegion] = Field(default_factory=list)
    background_assignments: dict[str, str] = Field(default_factory=dict)
    conflicts: list[dict[str, Any]] = Field(default_factory=list)
    passed: bool = True
    notes: list[str] = Field(default_factory=list)


class ComposedScenarioPlan(BaseModel):
    scenario_id: str
    map_id: str
    fragments: list[str]
    core_fragment_id: str
    background_fragment_ids: list[str] = Field(default_factory=list)
    validation_targets: dict[str, Any] = Field(default_factory=dict)
    notes: list[str] = Field(default_factory=list)
