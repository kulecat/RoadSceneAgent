"""Movement-level traffic control for semantic trajectories."""

from roadscene_agent.semantic_trajectory_generation.traffic_control.geometry import (
    build_stop_line,
    derive_conflict_zone,
    first_forward_stop_line_crossing,
    movement_id,
    occupancy_interval,
)
from roadscene_agent.semantic_trajectory_generation.traffic_control.controller import apply_signal_control
from roadscene_agent.semantic_trajectory_generation.traffic_control.planner import (
    ActorSignalDirective,
    build_signal_control_plan,
)
from roadscene_agent.semantic_trajectory_generation.traffic_control.schemas import (
    ActorSignalEvent,
    ActorSignalExpectation,
    ConflictOccupancy,
    ConflictZone,
    SignalControlPlan,
    SignalEventReport,
    SignalInterval,
    SignalMovement,
    SignalValidationReport,
    SignalValidationTargets,
    StopLine,
)

__all__ = [
    "ActorSignalDirective",
    "ActorSignalEvent",
    "ActorSignalExpectation",
    "ConflictOccupancy",
    "ConflictZone",
    "SignalControlPlan",
    "SignalEventReport",
    "SignalInterval",
    "SignalMovement",
    "SignalValidationReport",
    "SignalValidationTargets",
    "StopLine",
    "build_signal_control_plan",
    "apply_signal_control",
    "build_stop_line",
    "derive_conflict_zone",
    "first_forward_stop_line_crossing",
    "movement_id",
    "occupancy_interval",
]
