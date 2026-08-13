"""Schemas for module 2: agent-skill trajectory generation."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field

Point2D = tuple[float, float]


class ScenarioIntent(BaseModel):
    scenario_id: str
    scenario_type: str
    selected_skill: str
    map_id: str
    road_type: str
    description: str
    required_actors: list[str]
    risk_type: str
    target_ttc: float | None = None
    target_min_distance: float | None = None
    collision_expected: bool = False


class BehaviorPhase(BaseModel):
    phase: str
    lane: str | None = None
    target: str | None = None
    speed_intent: str | None = None
    risk_intent: str | None = None
    purpose: str | None = None
    params: dict[str, Any] = Field(default_factory=dict)


class BehaviorTree(BaseModel):
    scenario_id: str
    map_id: str
    actors: dict[str, list[BehaviorPhase]]


class InteractionPoint(BaseModel):
    id: str
    type: str
    location: Point2D
    related_actors: list[str]
    target_ttc: float | None = None
    target_min_distance: float | None = None


class ActorSketch(BaseModel):
    id: str
    type: str = "vehicle"
    role: str
    route_lanes: list[str]
    control_points: list[Point2D]
    target_speed: float
    start_time: float | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)


class ScenarioSketch(BaseModel):
    scenario_id: str
    scenario_type: str
    map_id: str
    actors: list[ActorSketch]
    interaction_points: list[InteractionPoint] = Field(default_factory=list)
    constraints: dict[str, Any] = Field(default_factory=dict)


class TrajectoryPoint(BaseModel):
    t: float
    x: float
    y: float
    yaw: float
    v: float
    curvature: float


class ActorTrajectory(BaseModel):
    id: str
    type: str = "vehicle"
    role: str
    start_time: float
    route_lanes: list[str]
    trajectory: list[TrajectoryPoint]


class RiskMetrics(BaseModel):
    target_ttc: float | None = None
    actual_min_ttc: float | None = None
    target_min_distance: float | None = None
    min_distance: float | None = None
    collision: bool = False
    lane_departure: bool = False
    max_curvature: float | None = None


class ExecutableScenario(BaseModel):
    scenario_id: str
    scenario_type: str
    map_id: str
    coordinate_system: str = "sumo_world"
    dt: float
    actors: list[ActorTrajectory]
    risk_metrics: RiskMetrics
    export_format: str = "trajectory_json"


class ScenarioGenerationResult(BaseModel):
    scenario_id: str
    output_dir: str
    scenario_intent_path: str
    behavior_tree_path: str
    scenario_sketch_path: str
    map_context_path: str
    trajectory_path: str
    visualization_path: str

    @classmethod
    def from_paths(
        cls,
        scenario_id: str,
        output_dir: Path,
        scenario_intent_path: Path,
        behavior_tree_path: Path,
        scenario_sketch_path: Path,
        map_context_path: Path,
        trajectory_path: Path,
        visualization_path: Path,
    ) -> "ScenarioGenerationResult":
        return cls(
            scenario_id=scenario_id,
            output_dir=str(output_dir),
            scenario_intent_path=str(scenario_intent_path),
            behavior_tree_path=str(behavior_tree_path),
            scenario_sketch_path=str(scenario_sketch_path),
            map_context_path=str(map_context_path),
            trajectory_path=str(trajectory_path),
            visualization_path=str(visualization_path),
        )
