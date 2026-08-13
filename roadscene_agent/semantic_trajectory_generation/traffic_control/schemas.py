"""Schemas for fixed-window, movement-level traffic control."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field, model_validator

SignalState = Literal["RED", "YELLOW", "GREEN", "GREEN_LEFT_ARROW", "PERMISSIVE_GREEN"]
ComplianceMode = Literal["obey", "violate", "permissive_yield", "protected"]
ViolationType = Literal["none", "red_light_running", "unsafe_gap_acceptance"]
OutcomeType = Literal["near_miss", "risk_suppressed"]


class SignalInterval(BaseModel):
    start_s: float
    end_s: float
    state: SignalState


class StopLine(BaseModel):
    lane_id: str
    endpoints: tuple[tuple[float, float], tuple[float, float]]
    center: tuple[float, float]
    forward_direction: tuple[float, float]
    distance_before_junction_m: float = 2.0


class SignalMovement(BaseModel):
    movement_id: str
    incoming_lane_id: str
    outgoing_lane_id: str
    intervals: list[SignalInterval]

    @model_validator(mode="after")
    def validate_intervals(self) -> "SignalMovement":
        previous_end = 0.0
        for interval in self.intervals:
            if interval.start_s < previous_end or interval.end_s <= interval.start_s:
                raise ValueError("signal intervals must be ordered, non-overlapping, and positive")
            previous_end = interval.end_s
        return self


class ActorSignalExpectation(BaseModel):
    actor_id: str
    movement_id: str
    expected_compliance: ComplianceMode
    expected_violation: ViolationType = "none"
    priority_relation: str = ""


class ConflictZone(BaseModel):
    center: tuple[float, float]
    radius_m: float = 3.0


class SignalValidationTargets(BaseModel):
    outcome: OutcomeType
    collision_expected: bool
    min_distance_range: tuple[float, float] | None = None
    ttc_range: tuple[float, float] | None = None
    max_abs_arrival_delta: float | None = None
    min_pet_s: float | None = None
    expected_violations: list[ViolationType] = Field(default_factory=list)


class SignalControlPlan(BaseModel):
    scenario_id: str
    junction_id: str
    control_mode: Literal["fixed_window"] = "fixed_window"
    horizon_s: float = 10.0
    stop_lines: list[StopLine]
    movement_states: list[SignalMovement]
    actor_expectations: list[ActorSignalExpectation]
    conflict_zone: ConflictZone
    targets: SignalValidationTargets

    @model_validator(mode="after")
    def validate_bindings_and_horizon(self) -> "SignalControlPlan":
        movement_ids = [item.movement_id for item in self.movement_states]
        actor_ids = [item.actor_id for item in self.actor_expectations]
        if len(movement_ids) != len(set(movement_ids)):
            raise ValueError("movement IDs must be unique")
        if len(actor_ids) != len(set(actor_ids)):
            raise ValueError("each actor may have only one signal expectation")
        known = set(movement_ids)
        if any(item.movement_id not in known for item in self.actor_expectations):
            raise ValueError("actor expectation references an unknown movement")
        intervals = [interval for movement in self.movement_states for interval in movement.intervals]
        if any(interval.start_s < 0.0 or interval.end_s > self.horizon_s for interval in intervals):
            raise ValueError("signal interval lies outside the control horizon")
        return self

    def state_at(self, movement_id: str, t: float) -> SignalState | None:
        movement = next((item for item in self.movement_states if item.movement_id == movement_id), None)
        if movement is None:
            return None
        for interval in movement.intervals:
            if interval.start_s <= t < interval.end_s:
                return interval.state
        return None

    def stop_line_for_movement(self, movement_id: str) -> StopLine:
        movement = next(item for item in self.movement_states if item.movement_id == movement_id)
        return next(item for item in self.stop_lines if item.lane_id == movement.incoming_lane_id)


class ActorSignalEvent(BaseModel):
    actor_id: str
    movement_id: str
    stop_line_arrival_time: float | None = None
    stop_line_crossing_time: float | None = None
    crossing_point: tuple[float, float] | None = None
    signal_state_at_crossing: SignalState | None = None
    minimum_speed_before_line: float | None = None
    stopped_before_line: bool = False
    stop_duration_s: float = 0.0
    released_after_green: bool = False
    violation_detected: bool = False
    expected_violation: ViolationType = "none"


class SignalEventReport(BaseModel):
    scenario_id: str
    events: list[ActorSignalEvent]

    def event_by_actor(self, actor_id: str) -> ActorSignalEvent:
        return next(item for item in self.events if item.actor_id == actor_id)


class ConflictOccupancy(BaseModel):
    actor_id: str
    entry_time: float | None = None
    exit_time: float | None = None


class SignalValidationReport(BaseModel):
    scenario_id: str
    passed: bool
    geometry: dict[str, Any] = Field(default_factory=dict)
    signal_compliance: dict[str, Any] = Field(default_factory=dict)
    right_of_way: dict[str, Any] = Field(default_factory=dict)
    conflict_zone: dict[str, Any] = Field(default_factory=dict)
    risk: dict[str, Any] = Field(default_factory=dict)
    failures: list[str] = Field(default_factory=list)
