"""Apply fixed-window signal behavior to timed trajectories."""

from __future__ import annotations

import math

from roadscene_agent.semantic_trajectory_generation.schemas import (
    TimedActorTrajectory,
    TimedTrajectory,
    TrajectoryPoint,
)
from roadscene_agent.semantic_trajectory_generation.traffic_control.geometry import first_forward_stop_line_crossing
from roadscene_agent.semantic_trajectory_generation.traffic_control.schemas import (
    ActorSignalEvent,
    ActorSignalExpectation,
    SignalControlPlan,
    SignalEventReport,
    StopLine,
)

GO_STATES = {"GREEN", "GREEN_LEFT_ARROW", "PERMISSIVE_GREEN"}


def apply_signal_control(
    timed: TimedTrajectory,
    plan: SignalControlPlan,
    braking_duration_s: float = 1.5,
    stop_speed_threshold: float = 0.2,
) -> tuple[TimedTrajectory, SignalEventReport]:
    result = timed.model_copy(deep=True)
    original_arrivals: dict[str, float | None] = {}
    for expectation in plan.actor_expectations:
        actor = _actor_by_id(result, expectation.actor_id)
        stop_line = plan.stop_line_for_movement(expectation.movement_id)
        original_crossing = first_forward_stop_line_crossing(actor, stop_line)
        arrival_time = original_crossing[1] if original_crossing else None
        original_arrivals[expectation.actor_id] = arrival_time
        if arrival_time is None or expectation.expected_compliance not in {"obey", "protected"}:
            continue
        state = plan.state_at(expectation.movement_id, arrival_time)
        if state != "RED":
            continue
        release_time = _first_release_time(plan, expectation, arrival_time)
        replacement = _retime_actor_with_stop(
            actor,
            stop_line,
            arrival_time=arrival_time,
            release_time=release_time,
            dt=result.dt,
            braking_duration_s=braking_duration_s,
        )
        for index, item in enumerate(result.actors):
            if item.actor_id == actor.actor_id:
                result.actors[index] = replacement
                break

    events = [
        _build_event(
            _actor_by_id(result, expectation.actor_id),
            expectation,
            plan,
            original_arrival_time=original_arrivals.get(expectation.actor_id),
            stop_speed_threshold=stop_speed_threshold,
        )
        for expectation in plan.actor_expectations
    ]
    return result, SignalEventReport(scenario_id=plan.scenario_id, events=events)


def _first_release_time(
    plan: SignalControlPlan,
    expectation: ActorSignalExpectation,
    arrival_time: float,
) -> float:
    movement = next(item for item in plan.movement_states if item.movement_id == expectation.movement_id)
    candidates = [
        max(arrival_time, interval.start_s)
        for interval in movement.intervals
        if interval.state in GO_STATES and interval.end_s > arrival_time
    ]
    return min(candidates) if candidates else plan.horizon_s


def _retime_actor_with_stop(
    actor: TimedActorTrajectory,
    stop_line: StopLine,
    arrival_time: float,
    release_time: float,
    dt: float,
    braking_duration_s: float,
) -> TimedActorTrajectory:
    if not actor.trajectory:
        return actor.model_copy(deep=True)
    start_time = actor.trajectory[0].t
    hold_duration = max(0.0, release_time - arrival_time)
    end_time = actor.trajectory[-1].t + hold_duration
    brake_start = max(start_time, arrival_time - braking_duration_s)
    brake_origin = _sample_actor(actor, brake_start)
    sample_count = max(2, int(round((end_time - start_time) / dt)) + 1)
    points: list[TrajectoryPoint] = []
    for index in range(sample_count):
        t = round(start_time + index * dt, 6)
        if t < brake_start:
            source = _sample_actor(actor, t)
            x, y = source.x, source.y
            curvature = source.curvature
        elif t <= arrival_time and arrival_time > brake_start:
            ratio = (t - brake_start) / (arrival_time - brake_start)
            smooth = ratio * ratio * (3.0 - 2.0 * ratio)
            x = brake_origin.x + smooth * (stop_line.center[0] - brake_origin.x)
            y = brake_origin.y + smooth * (stop_line.center[1] - brake_origin.y)
            curvature = brake_origin.curvature
        elif t <= release_time + 1e-9:
            x, y = stop_line.center
            curvature = 0.0
        else:
            source = _sample_actor(actor, t - hold_duration)
            x, y = source.x, source.y
            curvature = source.curvature
        points.append(TrajectoryPoint(t=t, x=x, y=y, yaw=0.0, v=0.0, curvature=curvature))
    if start_time < release_time < end_time and not any(
        abs(point.t - release_time) <= 1e-9 for point in points
    ):
        points.append(
            TrajectoryPoint(
                t=round(release_time, 6),
                x=stop_line.center[0],
                y=stop_line.center[1],
                yaw=0.0,
                v=0.0,
                curvature=0.0,
            )
        )
        points.sort(key=lambda point: point.t)
    _recompute_motion(points, fallback_yaw=actor.trajectory[0].yaw)
    return actor.model_copy(update={"trajectory": points}, deep=True)


def _sample_actor(actor: TimedActorTrajectory, t: float) -> TrajectoryPoint:
    points = actor.trajectory
    if t <= points[0].t:
        return points[0]
    if t >= points[-1].t:
        return points[-1]
    for first, second in zip(points, points[1:]):
        if first.t <= t <= second.t:
            ratio = (t - first.t) / max(second.t - first.t, 1e-9)
            return TrajectoryPoint(
                t=t,
                x=first.x + ratio * (second.x - first.x),
                y=first.y + ratio * (second.y - first.y),
                yaw=first.yaw + ratio * (second.yaw - first.yaw),
                v=first.v + ratio * (second.v - first.v),
                curvature=first.curvature + ratio * (second.curvature - first.curvature),
            )
    return points[-1]


def _recompute_motion(points: list[TrajectoryPoint], fallback_yaw: float) -> None:
    previous_yaw = fallback_yaw
    for index, point in enumerate(points):
        if index + 1 < len(points):
            other = points[index + 1]
            dt = max(other.t - point.t, 1e-9)
            dx, dy = other.x - point.x, other.y - point.y
        elif index > 0:
            other = points[index - 1]
            dt = max(point.t - other.t, 1e-9)
            dx, dy = point.x - other.x, point.y - other.y
        else:
            dx = dy = 0.0
            dt = 1.0
        distance = math.hypot(dx, dy)
        if distance > 1e-9:
            previous_yaw = math.atan2(dy, dx)
        point.yaw = previous_yaw
        point.v = distance / dt


def _build_event(
    actor: TimedActorTrajectory,
    expectation: ActorSignalExpectation,
    plan: SignalControlPlan,
    original_arrival_time: float | None,
    stop_speed_threshold: float,
) -> ActorSignalEvent:
    stop_line = plan.stop_line_for_movement(expectation.movement_id)
    crossing = first_forward_stop_line_crossing(actor, stop_line)
    crossing_time = crossing[1] if crossing else None
    crossing_point = _crossing_point(actor, crossing) if crossing else None
    state = plan.state_at(expectation.movement_id, crossing_time) if crossing_time is not None else None
    before_crossing = [
        point
        for point in actor.trajectory
        if (crossing_time is None or point.t <= crossing_time)
        and (original_arrival_time is None or point.t >= original_arrival_time - 1e-6)
    ]
    minimum_speed = min((point.v for point in before_crossing), default=None)
    stopped = minimum_speed is not None and minimum_speed <= stop_speed_threshold
    stop_duration = sum(
        actor.trajectory[index + 1].t - point.t
        for index, point in enumerate(actor.trajectory[:-1])
        if point.v <= stop_speed_threshold
        and (original_arrival_time is None or point.t >= original_arrival_time - 1e-6)
        and (crossing_time is None or point.t < crossing_time)
    )
    return ActorSignalEvent(
        actor_id=actor.actor_id,
        movement_id=expectation.movement_id,
        stop_line_arrival_time=original_arrival_time,
        stop_line_crossing_time=crossing_time,
        crossing_point=crossing_point,
        signal_state_at_crossing=state,
        minimum_speed_before_line=minimum_speed,
        stopped_before_line=stopped,
        stop_duration_s=round(stop_duration, 6),
        released_after_green=state in GO_STATES,
        violation_detected=state == "RED" and crossing_time is not None,
        expected_violation=expectation.expected_violation,
    )


def _crossing_point(
    actor: TimedActorTrajectory,
    crossing: tuple[int, float],
) -> tuple[float, float]:
    index, t = crossing
    point = _sample_actor(actor, t)
    return (point.x, point.y)


def _actor_by_id(timed: TimedTrajectory, actor_id: str) -> TimedActorTrajectory:
    return next(actor for actor in timed.actors if actor.actor_id == actor_id)
