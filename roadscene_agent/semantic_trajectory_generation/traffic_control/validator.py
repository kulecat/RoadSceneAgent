"""Validation of signal compliance, right of way, and controlled risk."""

from __future__ import annotations

import math

from roadscene_agent.road_rag.schemas import MapInfo, RouteTemplate
from roadscene_agent.semantic_trajectory_generation.schemas import TimedActorTrajectory, TimedTrajectory
from roadscene_agent.semantic_trajectory_generation.traffic_control.geometry import occupancy_interval
from roadscene_agent.semantic_trajectory_generation.traffic_control.calibration import estimate_risk_moment_ttc
from roadscene_agent.semantic_trajectory_generation.traffic_control.schemas import (
    SignalControlPlan,
    SignalEventReport,
    SignalValidationReport,
)
from roadscene_agent.semantic_trajectory_generation.validation.validator import (
    compute_min_distance,
    get_actor,
    validate_geometry,
)


def validate_signal_control(
    timed: TimedTrajectory,
    plan: SignalControlPlan,
    events: SignalEventReport,
    reference_actor_id: str = "ego",
    risk_actor_id: str = "npc_attack",
    map_info: MapInfo | None = None,
    route_bindings: dict[str, RouteTemplate] | None = None,
) -> SignalValidationReport:
    reference = get_actor(timed, reference_actor_id)
    risk_actor = get_actor(timed, risk_actor_id)
    min_distance = compute_min_distance(reference, risk_actor, timed.dt)
    ttc = estimate_risk_moment_ttc(reference, risk_actor, timed.dt)
    collision = min_distance is not None and min_distance < 1.0

    geometry = _geometry_report(timed, map_info, route_bindings)
    signal_compliance = _signal_compliance_report(timed, plan, events)
    near_miss_targets_pass = _near_miss_targets_pass(
        plan,
        reference,
        risk_actor,
        min_distance,
        ttc,
        collision,
    )
    right_of_way = _right_of_way_report(plan, events, near_miss_targets_pass)
    conflict_zone = _conflict_zone_report(reference, risk_actor, plan)

    if plan.targets.outcome == "near_miss":
        risk_passed = near_miss_targets_pass
        core_risk_suppressed = False
    else:
        pet = conflict_zone["pet_s"]
        minimum_pet = plan.targets.min_pet_s or 0.0
        core_risk_suppressed = (
            not collision
            and not conflict_zone["overlap"]
            and (pet is None or pet >= minimum_pet)
        )
        risk_passed = core_risk_suppressed

    risk = {
        "passed": risk_passed,
        "min_distance": round(min_distance, 6) if min_distance is not None else None,
        "ttc": ttc,
        "collision": collision,
        "collision_expected": plan.targets.collision_expected,
        "core_risk_suppressed": core_risk_suppressed,
    }
    section_status = {
        "geometry": bool(geometry["passed"]),
        "signal_compliance": bool(signal_compliance["passed"]),
        "right_of_way": bool(right_of_way["passed"]),
        "conflict_zone": bool(conflict_zone["passed"]),
        "risk": bool(risk["passed"]),
    }
    failures = [name for name, passed in section_status.items() if not passed]
    return SignalValidationReport(
        scenario_id=plan.scenario_id,
        passed=not failures,
        geometry=geometry,
        signal_compliance=signal_compliance,
        right_of_way=right_of_way,
        conflict_zone=conflict_zone,
        risk=risk,
        failures=failures,
    )


def _geometry_report(
    timed: TimedTrajectory,
    map_info: MapInfo | None,
    route_bindings: dict[str, RouteTemplate] | None,
) -> dict[str, object]:
    time_monotonic = all(
        all(second.t > first.t for first, second in zip(actor.trajectory, actor.trajectory[1:]))
        for actor in timed.actors
    )
    non_negative_speed = all(point.v >= -1e-6 for actor in timed.actors for point in actor.trajectory)
    if map_info is None:
        return {
            "passed": time_monotonic and non_negative_speed,
            "time_monotonic": time_monotonic,
            "reverse_motion": not non_negative_speed,
            "map_geometry_checked": False,
        }
    geometry = validate_geometry(
        timed,
        map_info,
        lane_tolerance=1.3,
        max_curvature_threshold=0.45,
        max_lateral_acc_threshold=12.0,
    )
    if route_bindings:
        from roadscene_agent.semantic_trajectory_generation.composer.primitive_composer import (
            _validate_route_corridor,
        )

        corridor = _validate_route_corridor(timed, map_info, route_bindings, tolerance=3.5)
        geometry["lane_constraint_pass"] = corridor["route_corridor_pass"]
        geometry["lane_departure_samples"] = corridor["route_departure_samples"]
        geometry["passed"] = bool(
            corridor["route_corridor_pass"]
            and float(geometry["max_curvature"]) <= float(geometry["max_curvature_threshold"])
            and float(geometry["max_lateral_acc"]) <= float(geometry["max_lateral_acc_threshold"])
        )
    geometry.update(
        {
            "passed": bool(geometry["passed"] and time_monotonic and non_negative_speed),
            "time_monotonic": time_monotonic,
            "reverse_motion": not non_negative_speed,
            "map_geometry_checked": True,
        }
    )
    return geometry


def _signal_compliance_report(
    timed: TimedTrajectory,
    plan: SignalControlPlan,
    events: SignalEventReport,
) -> dict[str, object]:
    expected_red = sorted(
        item.actor_id
        for item in plan.actor_expectations
        if item.expected_violation == "red_light_running"
    )
    observed_red = sorted(
        event.actor_id
        for event in events.events
        if event.stop_line_crossing_time is not None
        and event.signal_state_at_crossing == "RED"
        and event.violation_detected
    )
    actor_roles = {actor.actor_id: actor.role for actor in timed.actors}
    unexpected_background = [
        actor_id
        for actor_id in observed_red
        if actor_roles.get(actor_id) == "background_actor" and actor_id not in expected_red
    ]
    expected_states_pass = True
    for expectation in plan.actor_expectations:
        event = events.event_by_actor(expectation.actor_id)
        if expectation.expected_violation == "red_light_running":
            continue
        if event.signal_state_at_crossing == "RED" and event.stop_line_crossing_time is not None:
            expected_states_pass = False
    passed = observed_red == expected_red and not unexpected_background and expected_states_pass
    return {
        "passed": passed,
        "red_light_violation_count": len(observed_red),
        "violating_actor_ids": observed_red,
        "expected_violating_actor_ids": expected_red,
        "unexpected_background_violations": unexpected_background,
    }


def _right_of_way_report(
    plan: SignalControlPlan,
    events: SignalEventReport,
    near_miss_targets_pass: bool,
) -> dict[str, object]:
    expected = sorted(
        item.actor_id
        for item in plan.actor_expectations
        if item.expected_violation == "unsafe_gap_acceptance"
    )
    observed = sorted(
        item.actor_id
        for item in plan.actor_expectations
        if item.expected_violation == "unsafe_gap_acceptance"
        and events.event_by_actor(item.actor_id).signal_state_at_crossing == "PERMISSIVE_GREEN"
        and near_miss_targets_pass
    )
    return {
        "passed": observed == expected,
        "unsafe_gap_acceptance": bool(observed),
        "unsafe_gap_actor_ids": observed,
        "priority_relations": {
            item.actor_id: item.priority_relation
            for item in plan.actor_expectations
            if item.priority_relation
        },
    }


def _conflict_zone_report(
    reference: TimedActorTrajectory,
    risk_actor: TimedActorTrajectory,
    plan: SignalControlPlan,
) -> dict[str, object]:
    first = occupancy_interval(reference, plan.conflict_zone)
    second = occupancy_interval(risk_actor, plan.conflict_zone)
    overlap = False
    pet: float | None = None
    if first is not None and second is not None:
        first_start, first_end = first
        second_start, second_end = second
        if first_end >= second_start and second_end >= first_start:
            overlap = True
        else:
            pet = max(second_start - first_end, first_start - second_end)
    if plan.targets.outcome == "risk_suppressed":
        passed = not overlap and (pet is None or pet >= (plan.targets.min_pet_s or 0.0))
    else:
        passed = True
    return {
        "passed": passed,
        "reference_occupancy": first,
        "risk_occupancy": second,
        "overlap": overlap,
        "pet_s": round(pet, 6) if pet is not None else None,
    }


def _near_miss_targets_pass(
    plan: SignalControlPlan,
    reference: TimedActorTrajectory,
    risk_actor: TimedActorTrajectory,
    min_distance: float | None,
    ttc: float | None,
    collision: bool,
) -> bool:
    if plan.targets.outcome != "near_miss":
        return True
    if collision != plan.targets.collision_expected:
        return False
    if not _in_range(min_distance, plan.targets.min_distance_range):
        return False
    if not _in_range(ttc, plan.targets.ttc_range):
        return False
    if plan.targets.max_abs_arrival_delta is not None:
        delta = _arrival_time(risk_actor, plan) - _arrival_time(reference, plan)
        if abs(delta) > plan.targets.max_abs_arrival_delta:
            return False
    return True


def _in_range(value: float | None, target: tuple[float, float] | None) -> bool:
    if target is None:
        return True
    return value is not None and target[0] <= value <= target[1]


def _arrival_time(actor: TimedActorTrajectory, plan: SignalControlPlan) -> float:
    cx, cy = plan.conflict_zone.center
    return min(actor.trajectory, key=lambda point: math.hypot(point.x - cx, point.y - cy)).t
