"""Resolve actor directives into movement-level traffic-control plans."""

from __future__ import annotations

from pydantic import BaseModel

from roadscene_agent.road_rag.schemas import MapInfo, RouteTemplate
from roadscene_agent.semantic_trajectory_generation.traffic_control.geometry import (
    build_stop_line,
    derive_conflict_zone,
    movement_id,
)
from roadscene_agent.semantic_trajectory_generation.traffic_control.schemas import (
    ActorSignalExpectation,
    ComplianceMode,
    SignalControlPlan,
    SignalInterval,
    SignalMovement,
    SignalValidationTargets,
    ViolationType,
)


class ActorSignalDirective(BaseModel):
    actor_id: str
    intervals: list[SignalInterval]
    expected_compliance: ComplianceMode
    expected_violation: ViolationType = "none"
    priority_relation: str = ""


def build_signal_control_plan(
    scenario_id: str,
    map_info: MapInfo,
    route_bindings: dict[str, RouteTemplate],
    reference_actor_id: str,
    risk_actor_id: str,
    directives: list[ActorSignalDirective],
    targets: SignalValidationTargets,
    horizon_s: float = 10.0,
) -> SignalControlPlan:
    if not map_info.topology.get("has_traffic_signals"):
        raise ValueError(f"Map {map_info.map_id!r} is not signalized.")
    junction_ids = list(map_info.topology.get("signalized_junction_ids") or [])
    if not junction_ids:
        raise ValueError("Signalized map does not expose a controlled junction ID.")
    lanes = map_info.lane_by_id()
    movements: dict[str, SignalMovement] = {}
    stop_lines = {}
    expectations: list[ActorSignalExpectation] = []
    for directive in directives:
        route = route_bindings.get(directive.actor_id)
        if route is None:
            raise ValueError(f"Actor {directive.actor_id!r} has no route binding.")
        current_movement_id = movement_id(route)
        incoming_lane_id = route.lane_sequence[0]
        outgoing_lane_id = route.lane_sequence[-1]
        if incoming_lane_id not in lanes:
            raise ValueError(f"Incoming lane {incoming_lane_id!r} is missing from MapInfo.")
        movements.setdefault(
            current_movement_id,
            SignalMovement(
                movement_id=current_movement_id,
                incoming_lane_id=incoming_lane_id,
                outgoing_lane_id=outgoing_lane_id,
                intervals=directive.intervals,
            ),
        )
        stop_lines.setdefault(incoming_lane_id, build_stop_line(lanes[incoming_lane_id]))
        expectations.append(
            ActorSignalExpectation(
                actor_id=directive.actor_id,
                movement_id=current_movement_id,
                expected_compliance=directive.expected_compliance,
                expected_violation=directive.expected_violation,
                priority_relation=directive.priority_relation,
            )
        )
    reference_route = route_bindings.get(reference_actor_id)
    risk_route = route_bindings.get(risk_actor_id)
    if reference_route is None or risk_route is None:
        raise ValueError("Core actors require route bindings before signal planning.")
    return SignalControlPlan(
        scenario_id=scenario_id,
        junction_id=junction_ids[0],
        horizon_s=horizon_s,
        stop_lines=list(stop_lines.values()),
        movement_states=list(movements.values()),
        actor_expectations=expectations,
        conflict_zone=derive_conflict_zone(map_info, reference_route, risk_route),
        targets=targets,
    )
