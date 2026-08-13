"""Schemas for the semantic module-2 pipeline."""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field

Point2D = tuple[float, float]


class BehaviorPhase(BaseModel):
    phase: str
    purpose: str
    actor_id: str
    risk: str | None = None
    params: dict[str, Any] = Field(default_factory=dict)


class BehaviorTree(BaseModel):
    scenario_id: str
    scenario_type: str
    actors: dict[str, list[BehaviorPhase]]


class ManeuverActorSpec(BaseModel):
    actor_id: str
    role: str
    primitive_sequence: list[str]
    lane_relation: str
    relative_position: str | None = None
    interaction_role: str | None = None
    speed_policy: str
    parameters: dict[str, Any] = Field(default_factory=dict)


class ManeuverSpec(BaseModel):
    scenario_id: str
    scenario_type: str
    road_type: str = "multi_lane_straight"
    actors: list[ManeuverActorSpec]
    risk_target: dict[str, Any]
    default_parameters: dict[str, Any]


class PrimitiveSpec(BaseModel):
    actor_id: str
    primitive: str
    phase: str
    lane_relation: str | None = None
    route_lanes: list[str] = Field(default_factory=list)
    adjustable_parameters: list[str] = Field(default_factory=list)
    parameters: dict[str, Any] = Field(default_factory=dict)


class ActorBinding(BaseModel):
    actor_id: str
    role: str
    lane_ids: list[str]
    route_lanes: list[str]


class MapBinding(BaseModel):
    scenario_id: str
    map_id: str
    road_type: str
    lane_roles: dict[str, str]
    actor_bindings: list[ActorBinding]
    lane_width: float
    route_length: float
    binding_notes: list[str] = Field(default_factory=list)


class Anchor(BaseModel):
    actor_id: str
    name: str
    lane_id: str
    s: float
    l: float = 0.0
    phase: str
    metadata: dict[str, Any] = Field(default_factory=dict)


class InteractionPlan(BaseModel):
    id: str
    type: str
    ego_actor_id: str
    target_actor_id: str
    ego_lane_id: str
    target_lane_id: str
    s: float
    l: float
    target_ttc: float
    target_min_distance: float
    collision_expected: bool = False


class InteractionTimingPolicy(BaseModel):
    interaction_id: str
    interaction_type: str
    reference_actor_id: str
    risk_actor_id: str
    arrival_order: str
    delta_t: float
    delta_t_range: tuple[float, float]
    risk_window: tuple[float, float]
    target_ttc: float
    target_min_distance: float
    collision_expected: bool = False
    start_time_adjustable: bool = True
    speed_adjustable: bool = True
    notes: list[str] = Field(default_factory=list)


class AnchorPlan(BaseModel):
    scenario_id: str
    map_id: str
    anchors: dict[str, list[Anchor]]
    interaction: InteractionPlan
    derived_parameters: dict[str, Any]


class FrenetPoint(BaseModel):
    actor_id: str
    lane_id: str
    s: float
    l: float
    phase: str


class FrenetActorPath(BaseModel):
    actor_id: str
    role: str
    route_lanes: list[str]
    target_speed: float
    points: list[FrenetPoint]


class XYPoint(BaseModel):
    x: float
    y: float
    yaw: float
    curvature: float = 0.0
    s: float
    l: float
    lane_id: str
    phase: str


class XYActorPath(BaseModel):
    actor_id: str
    role: str
    route_lanes: list[str]
    target_speed: float
    points: list[XYPoint]
    control_points: list[Point2D] = Field(default_factory=list)


class XYPath(BaseModel):
    scenario_id: str
    map_id: str
    actors: list[XYActorPath]
    interaction_point: Point2D


class TrajectoryPoint(BaseModel):
    t: float
    x: float
    y: float
    yaw: float
    v: float
    curvature: float


class TimedActorTrajectory(BaseModel):
    actor_id: str
    role: str
    route_lanes: list[str]
    start_time: float
    trajectory: list[TrajectoryPoint]


class TimedTrajectory(BaseModel):
    scenario_id: str
    scenario_type: str
    map_id: str
    dt: float
    actors: list[TimedActorTrajectory]
    risk_metrics: dict[str, Any] = Field(default_factory=dict)


class RefinementPlan(BaseModel):
    actor_id: str
    primitive_phase: str
    reason: str
    actions: list[str]
    parameter_changes: dict[str, Any] = Field(default_factory=dict)


class RefinementReport(BaseModel):
    scenario_id: str
    interaction_id: str
    applied: bool
    aggressiveness: float
    plans: list[RefinementPlan] = Field(default_factory=list)
    before_risk: dict[str, Any] = Field(default_factory=dict)
    after_risk: dict[str, Any] = Field(default_factory=dict)
    constraints: dict[str, Any] = Field(default_factory=dict)
    notes: list[str] = Field(default_factory=list)


class ValidationReport(BaseModel):
    scenario_id: str
    passed: bool
    geometry: dict[str, Any]
    behavior: dict[str, Any]
    risk: dict[str, Any]
    repair_suggestions: list[str] = Field(default_factory=list)
