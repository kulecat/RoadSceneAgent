"""Schemas used for LLM-facing RoadSceneAgent plans."""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field, field_validator

from roadscene_agent.road_rag.schemas import ActorRequirement, RiskRequirements, ScenarioQuery
from roadscene_agent.semantic_trajectory_generation.schemas import BehaviorTree, ManeuverSpec


class LLMScenarioIntent(BaseModel):
    scenario_type: str
    required_road_types: list[str] = Field(default_factory=list)
    required_tags: list[str] = Field(default_factory=list)
    required_topology: dict[str, Any] = Field(default_factory=dict)
    actor_requirements: list[ActorRequirement] = Field(default_factory=list)
    risk_requirements: RiskRequirements = Field(default_factory=RiskRequirements)
    requires_conflict_point: bool = False
    semantic_text: str = ""
    reasoning_summary: str = ""

    @field_validator("required_topology", mode="before")
    @classmethod
    def normalize_optional_topology(cls, value):
        return {} if value is None else value

    def to_query(self, raw_text: str) -> ScenarioQuery:
        return ScenarioQuery(
            raw_text=raw_text,
            scenario_type=self.scenario_type,
            required_road_types=self.required_road_types,
            required_tags=self.required_tags,
            required_topology=self.required_topology,
            actor_requirements=self.actor_requirements,
            risk_requirements=self.risk_requirements,
            requires_conflict_point=self.requires_conflict_point,
            semantic_text=self.semantic_text,
        )


class LLMMapQueryPlan(BaseModel):
    intent: LLMScenarioIntent
    map_generation_hint: dict[str, Any] = Field(default_factory=dict)
    reasoning_summary: str = ""


class LLMManeuverPlan(BaseModel):
    supported: bool
    scenario_type: str = "generic"
    behavior_tree: BehaviorTree | None = None
    maneuver_spec: ManeuverSpec | None = None
    unsupported_reason: str = ""
    reasoning_summary: str = ""


class ActorNarrative(BaseModel):
    actor_id: str
    role: str
    vehicle_type: str = "vehicle"
    initial_position: str = ""
    intended_behavior: str = ""
    key_actions: list[str] = Field(default_factory=list)
    risk_role: str = ""

    @field_validator("actor_id", "role", "vehicle_type", "initial_position", "intended_behavior", "risk_role", mode="before")
    @classmethod
    def normalize_optional_string(cls, value):
        return "" if value is None else value


class EventTimeline(BaseModel):
    step: int
    name: str
    description: str
    involved_actors: list[str] = Field(default_factory=list)
    expected_time_relation: str = ""


class DetailedScenarioDescription(BaseModel):
    scenario_type: str
    road_type_hint: str = ""
    vehicle_count: int = 0
    detailed_description: str
    actors: list[ActorNarrative] = Field(default_factory=list)
    timeline: list[EventTimeline] = Field(default_factory=list)
    main_risk: str = ""
    collision_expected: bool = False
    reasoning_summary: str = ""

    @field_validator("scenario_type", "road_type_hint", "detailed_description", "main_risk", "reasoning_summary", mode="before")
    @classmethod
    def normalize_optional_string(cls, value):
        return "" if value is None else value

    def to_markdown(self, original_request: str) -> str:
        lines = [
            "# Detailed Scenario Description",
            "",
            f"- Original request: {original_request}",
            f"- Scenario type: {self.scenario_type}",
            f"- Road type hint: {self.road_type_hint}",
            f"- Vehicle count: {self.vehicle_count}",
            f"- Collision expected: {self.collision_expected}",
            "",
            "## Description",
            "",
            self.detailed_description,
            "",
            "## Actors",
        ]
        for actor in self.actors:
            lines.extend(
                [
                    "",
                    f"### {actor.actor_id}",
                    f"- Role: {actor.role}",
                    f"- Initial position: {actor.initial_position}",
                    f"- Intended behavior: {actor.intended_behavior}",
                    f"- Risk role: {actor.risk_role}",
                    f"- Key actions: {', '.join(actor.key_actions)}",
                ]
            )
        lines.extend(["", "## Timeline"])
        for event in self.timeline:
            lines.append(f"{event.step}. {event.name}: {event.description}")
        return "\n".join(lines) + "\n"


class PrimitiveStep(BaseModel):
    primitive: str
    phase: str
    route_source: str = ""
    target: str = ""
    parameters: dict[str, Any] = Field(default_factory=dict)


class PrimitiveActorPlan(BaseModel):
    actor_id: str
    role: str
    route_source: str
    target_speed: float = 6.0
    primitive_sequence: list[PrimitiveStep] = Field(default_factory=list)
    is_background: bool = False
    notes: str = ""


class InteractionSpec(BaseModel):
    interaction_id: str = "interaction_1"
    interaction_type: str
    reference_actor_id: str = "ego"
    risk_actor_id: str = "npc_attack"
    conflict_point_source: str = "retrieval_conflict_point_0"
    arrival_order: str = "near_simultaneous"
    delta_t: float = 0.0
    target_ttc: float = 1.0
    target_min_distance: float = 0.8
    collision_expected: bool = False


class BackgroundActorSpec(BaseModel):
    actor_id: str
    route_source: str
    behavior: str = "route_follow"
    target_speed: float = 4.0


class PrimitiveCompositionPlan(BaseModel):
    supported: bool = True
    scenario_type: str = "generic_primitive_composition"
    road_type: str = ""
    actors: list[PrimitiveActorPlan] = Field(default_factory=list)
    interactions: list[InteractionSpec] = Field(default_factory=list)
    background_actors: list[BackgroundActorSpec] = Field(default_factory=list)
    required_primitives: list[str] = Field(default_factory=list)
    unsupported_reason: str = ""
    reasoning_summary: str = ""
