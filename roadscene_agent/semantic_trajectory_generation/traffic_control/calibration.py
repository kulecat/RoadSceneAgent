"""Deterministic timing calibration for signal-aware near misses."""

from __future__ import annotations

import math

from pydantic import BaseModel

from roadscene_agent.semantic_trajectory_generation.schemas import (
    TimedActorTrajectory,
    TimedTrajectory,
)
from roadscene_agent.semantic_trajectory_generation.traffic_control.controller import apply_signal_control
from roadscene_agent.semantic_trajectory_generation.traffic_control.schemas import (
    ActorSignalEvent,
    ActorSignalExpectation,
    SignalControlPlan,
    SignalEventReport,
)
from roadscene_agent.semantic_trajectory_generation.validation.validator import (
    compute_min_distance,
    get_actor,
    interpolate_actor,
)


class SignalCalibrationResult(BaseModel):
    timed: TimedTrajectory
    events: SignalEventReport
    chosen_offset_s: float
    min_distance: float
    ttc: float | None
    arrival_delta_s: float | None
    score: tuple[float, ...]


def calibrate_signal_near_miss(
    timed: TimedTrajectory,
    plan: SignalControlPlan,
    reference_actor_id: str,
    risk_actor_id: str,
    offsets: list[float],
) -> SignalCalibrationResult:
    if not offsets:
        raise ValueError("Near-miss calibration requires at least one candidate offset.")

    candidates: list[SignalCalibrationResult] = []
    semantics_preserved = False
    for offset in offsets:
        shifted = _shift_actor_time(timed, risk_actor_id, offset)
        controlled, events = apply_signal_control(shifted, plan)
        signal_mismatch = _signal_mismatch_count(plan, events)
        if signal_mismatch == 0:
            semantics_preserved = True

        reference = get_actor(controlled, reference_actor_id)
        risk = get_actor(controlled, risk_actor_id)
        min_distance = compute_min_distance(reference, risk, controlled.dt)
        if min_distance is None:
            continue
        ttc = estimate_risk_moment_ttc(reference, risk, controlled.dt)
        arrival_delta = _arrival_time(risk, plan) - _arrival_time(reference, plan)
        collision = min_distance < 1.0
        score = (
            float(collision != plan.targets.collision_expected),
            float(signal_mismatch),
            _range_error(min_distance, plan.targets.min_distance_range),
            _range_error(ttc, plan.targets.ttc_range),
            _arrival_error(arrival_delta, plan.targets.max_abs_arrival_delta),
            abs(float(offset)),
        )
        candidates.append(
            SignalCalibrationResult(
                timed=controlled,
                events=events,
                chosen_offset_s=float(offset),
                min_distance=round(min_distance, 6),
                ttc=ttc,
                arrival_delta_s=round(arrival_delta, 6),
                score=score,
            )
        )

    if not semantics_preserved:
        raise ValueError("No calibration candidate preserves the required signal semantics.")
    valid = [candidate for candidate in candidates if candidate.score[1] == 0.0]
    if not valid:
        raise ValueError("No calibration candidate preserves the required signal semantics.")
    return min(valid, key=lambda candidate: candidate.score)


def _shift_actor_time(timed: TimedTrajectory, actor_id: str, offset: float) -> TimedTrajectory:
    shifted = timed.model_copy(deep=True)
    actor = get_actor(shifted, actor_id)
    actor.start_time = round(actor.start_time + offset, 6)
    for point in actor.trajectory:
        point.t = round(point.t + offset, 6)
    return shifted


def _signal_mismatch_count(plan: SignalControlPlan, events: SignalEventReport) -> int:
    mismatches = 0
    for expectation in plan.actor_expectations:
        event = events.event_by_actor(expectation.actor_id)
        if not _event_matches_expectation(expectation, event):
            mismatches += 1
    return mismatches


def _event_matches_expectation(
    expectation: ActorSignalExpectation,
    event: ActorSignalEvent,
) -> bool:
    if expectation.expected_violation == "red_light_running":
        return event.signal_state_at_crossing == "RED" and event.violation_detected
    if expectation.expected_violation == "unsafe_gap_acceptance":
        return event.signal_state_at_crossing == "PERMISSIVE_GREEN" and not event.violation_detected
    if expectation.expected_compliance == "permissive_yield":
        return event.signal_state_at_crossing == "PERMISSIVE_GREEN" and not event.violation_detected
    if expectation.expected_compliance in {"obey", "protected"}:
        return event.stop_line_crossing_time is None or (
            event.signal_state_at_crossing in {"GREEN", "GREEN_LEFT_ARROW", "PERMISSIVE_GREEN"}
            and not event.violation_detected
        )
    return not event.violation_detected


def _arrival_time(actor: TimedActorTrajectory, plan: SignalControlPlan) -> float:
    center = plan.conflict_zone.center
    point = min(
        actor.trajectory,
        key=lambda item: math.hypot(item.x - center[0], item.y - center[1]),
    )
    return point.t


def _range_error(value: float | None, target: tuple[float, float] | None) -> float:
    if target is None:
        return 0.0
    if value is None:
        return float("inf")
    low, high = target
    if value < low:
        return low - value
    if value > high:
        return value - high
    return 0.0


def _arrival_error(value: float, maximum: float | None) -> float:
    if maximum is None:
        return 0.0
    return max(0.0, abs(value) - maximum)


def estimate_risk_moment_ttc(
    first: TimedActorTrajectory,
    second: TimedActorTrajectory,
    dt: float,
    activation_distance_m: float = 10.0,
) -> float | None:
    """Return projected TTC when a closing pair first enters the risk range."""
    start = max(first.trajectory[0].t, second.trajectory[0].t)
    end = min(first.trajectory[-1].t, second.trajectory[-1].t)
    if end <= start:
        return None
    steps = int(math.ceil((end - start) / dt))
    for step in range(steps):
        t = start + step * dt
        p0 = interpolate_actor(first, t)
        p1 = interpolate_actor(second, t)
        n0 = interpolate_actor(first, t + dt)
        n1 = interpolate_actor(second, t + dt)
        if p0 is None or p1 is None or n0 is None or n1 is None:
            continue
        relative = (p1[0] - p0[0], p1[1] - p0[1])
        distance = math.hypot(relative[0], relative[1])
        if distance > activation_distance_m:
            continue
        v0 = ((n0[0] - p0[0]) / dt, (n0[1] - p0[1]) / dt)
        v1 = ((n1[0] - p1[0]) / dt, (n1[1] - p1[1]) / dt)
        relative_velocity = (v1[0] - v0[0], v1[1] - v0[1])
        closing_speed = -(
            relative[0] * relative_velocity[0] + relative[1] * relative_velocity[1]
        ) / max(distance, 1e-9)
        if closing_speed > 1e-6:
            return round(distance / closing_speed, 3)
    return None
