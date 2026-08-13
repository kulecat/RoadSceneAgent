"""Deterministic showcase-only timing and path derivatives."""

from __future__ import annotations

import math
from typing import Literal

from roadscene_agent.semantic_trajectory_generation.schemas import (
    TimedActorTrajectory,
    TimedTrajectory,
    TrajectoryPoint,
)

from .catalog import ShowcaseCaseBundle
from .geometry import ContactSample, closest_clearance, first_contact, sample_core_contact
from .models import OutcomeVariant


OutcomeName = Literal["collision", "near_miss"]


def shift_actor_time(timed: TimedTrajectory, actor_id: str, delta_s: float) -> TimedTrajectory:
    actors: list[TimedActorTrajectory] = []
    for actor in timed.actors:
        if actor.actor_id != actor_id:
            actors.append(actor.model_copy(deep=True))
            continue
        trajectory = [point.model_copy(update={"t": point.t + delta_s}) for point in actor.trajectory]
        actors.append(
            actor.model_copy(
                update={"start_time": actor.start_time + delta_s, "trajectory": trajectory},
                deep=True,
            )
        )
    return timed.model_copy(update={"actors": actors}, deep=True)


def _offset_actor_laterally(timed: TimedTrajectory, actor_id: str, offset_m: float) -> TimedTrajectory:
    actors: list[TimedActorTrajectory] = []
    for actor in timed.actors:
        if actor.actor_id != actor_id:
            actors.append(actor.model_copy(deep=True))
            continue
        trajectory = [
            point.model_copy(
                update={
                    "x": point.x - math.sin(point.yaw) * offset_m,
                    "y": point.y + math.cos(point.yaw) * offset_m,
                }
            )
            for point in actor.trajectory
        ]
        actors.append(actor.model_copy(update={"trajectory": trajectory}, deep=True))
    return timed.model_copy(update={"actors": actors}, deep=True)


def _shift_values(step: float = 0.05) -> list[float]:
    count = int(round(4.0 / step))
    return [index * step for index in range(-count, count + 1)]


def _candidate_event(timed: TimedTrajectory, outcome: OutcomeName, sample_dt: float) -> tuple[ContactSample, float, float] | None:
    samples = sample_core_contact(timed, sample_dt=sample_dt)
    if not samples:
        return None
    contact = first_contact(samples)
    event = contact if outcome == "collision" else closest_clearance(samples)
    if event is None:
        return None
    if outcome == "collision" and contact is None:
        return None
    if outcome == "near_miss":
        if contact is not None or not 0.20 <= event.clearance_m <= 1.20:
            return None
    return event, event.t - samples[0].t, samples[-1].t - event.t


def _score(outcome: OutcomeName, event: ContactSample, pre_s: float, post_s: float, delta_s: float, lateral_m: float) -> float:
    if outcome == "collision":
        return abs(pre_s - 3.0) + 0.08 * abs(delta_s) + 0.5 * abs(lateral_m) - min(post_s, 2.0) * 0.05
    return (
        abs(event.clearance_m - 0.60)
        + 0.04 * abs(delta_s)
        + 0.5 * abs(lateral_m)
        + max(0.0, 2.0 - post_s) * 2.0
        + max(0.0, 1.5 - pre_s)
    )


def _search(timed: TimedTrajectory, outcome: OutcomeName, lateral_values: list[float]) -> tuple[TimedTrajectory, ContactSample, dict[str, object]] | None:
    coarse: list[tuple[float, float, float, TimedTrajectory]] = []
    shift_step = 0.05 if lateral_values == [0.0] else 0.10
    for lateral_m in lateral_values:
        lateral = _offset_actor_laterally(timed, "npc_attack", lateral_m) if abs(lateral_m) > 1e-9 else timed
        for delta_s in _shift_values(shift_step):
            candidate = shift_actor_time(lateral, "npc_attack", delta_s)
            measured = _candidate_event(candidate, outcome, sample_dt=0.05)
            if measured is None:
                continue
            event, pre_s, post_s = measured
            if pre_s < 1.0:
                continue
            coarse.append((_score(outcome, event, pre_s, post_s, delta_s, lateral_m), delta_s, lateral_m, candidate))
    for _score_value, delta_s, lateral_m, candidate in sorted(coarse, key=lambda item: item[:3]):
        measured = _candidate_event(candidate, outcome, sample_dt=0.02)
        if measured is None:
            continue
        event, pre_s, post_s = measured
        if pre_s < 1.0:
            continue
        return candidate, event, {
            "risk_time_shift_s": round(delta_s, 3),
            "risk_lateral_offset_m": round(lateral_m, 3),
            "pre_event_overlap_s": round(pre_s, 3),
            "post_event_overlap_s": round(post_s, 3),
        }
    return None


def _roundabout_route_points(bundle: ShowcaseCaseBundle, lane_ids: list[str]) -> list[tuple[float, float]]:
    lanes = {lane.lane_id: lane for lane in bundle.map_info.lanes}
    points: list[tuple[float, float]] = []
    for lane_id in lane_ids:
        lane = lanes[lane_id]
        for x, y in lane.centerline:
            point = (float(x), float(y))
            if not points or math.hypot(point[0] - points[-1][0], point[1] - points[-1][1]) > 0.05:
                points.append(point)
    dense: list[tuple[float, float]] = [points[0]]
    for start, end in zip(points, points[1:]):
        distance = math.hypot(end[0] - start[0], end[1] - start[1])
        segments = max(1, math.ceil(distance / 0.75))
        dense.extend(
            (
                start[0] + (end[0] - start[0]) * index / segments,
                start[1] + (end[1] - start[1]) * index / segments,
            )
            for index in range(1, segments + 1)
        )
    return dense


def _roundabout_actor(
    bundle: ShowcaseCaseBundle,
    actor_id: str,
    role: str,
    lane_ids: list[str],
    time_scale: float = 1.0,
    speed_mps: float = 7.0,
) -> TimedActorTrajectory:
    points = _roundabout_route_points(bundle, lane_ids)
    distance = 0.0
    trajectory: list[TrajectoryPoint] = []
    for index, point in enumerate(points):
        if index:
            distance += math.hypot(point[0] - points[index - 1][0], point[1] - points[index - 1][1])
        direction_point = points[index + 1] if index + 1 < len(points) else points[index - 1]
        yaw = math.atan2(direction_point[1] - point[1], direction_point[0] - point[0])
        trajectory.append(
            TrajectoryPoint(
                t=distance / speed_mps * time_scale,
                x=point[0],
                y=point[1],
                yaw=yaw,
                v=speed_mps / time_scale,
                curvature=0.0,
            )
        )
    return TimedActorTrajectory(
        actor_id=actor_id,
        role=role,
        route_lanes=lane_ids,
        start_time=0.0,
        trajectory=trajectory,
    )


def _roundabout_timed(bundle: ShowcaseCaseBundle, risk_time_scale: float) -> TimedTrajectory:
    ego_lanes = ["approach_3_to_r10_0", *[f"ring_{index}_0" for index in range(10, 15)]]
    risk_lanes = [f"ring_{index}_0" for index in range(4, 15)]
    core = [
        _roundabout_actor(bundle, "ego", "ego", ego_lanes),
        _roundabout_actor(bundle, "npc_attack", "risk_actor", risk_lanes, time_scale=risk_time_scale),
    ]
    background_ids = {"npc_bg_1", "npc_bg_3", "npc_bg_5"}
    background: list[TimedActorTrajectory] = []
    for actor in bundle.timed.actors:
        if actor.actor_id not in background_ids:
            continue
        first_t = actor.trajectory[0].t
        trajectory = [point.model_copy(update={"t": point.t - first_t}) for point in actor.trajectory]
        background.append(actor.model_copy(update={"start_time": 0.0, "trajectory": trajectory}, deep=True))
    return TimedTrajectory(
        scenario_id=f"{bundle.spec.case_id}_showcase",
        scenario_type="roundabout_enter_merge_conflict",
        map_id=bundle.map_info.map_id,
        dt=0.1,
        actors=[*core, *background],
        risk_metrics={},
    )


def _search_roundabout(bundle: ShowcaseCaseBundle, outcome: OutcomeName) -> tuple[TimedTrajectory, ContactSample, dict[str, object]] | None:
    candidates: list[tuple[float, float, TimedTrajectory, ContactSample, float, float]] = []
    for step in range(30, 301):
        scale = step / 100.0
        timed = _roundabout_timed(bundle, scale)
        measured = _candidate_event(timed, outcome, sample_dt=0.02)
        if measured is None:
            continue
        event, pre_s, post_s = measured
        if pre_s < 2.0 or post_s < 2.0:
            continue
        score = abs(event.t - 6.0) if outcome == "collision" else abs(event.clearance_m - 0.60)
        candidates.append((score, scale, timed, event, pre_s, post_s))
    if not candidates:
        return None
    _score_value, scale, timed, event, pre_s, post_s = min(candidates, key=lambda item: (item[0], item[1]))
    return timed, event, {
        "roundabout_route_composition": "approach_3_merge_with_ring_4_to_14",
        "risk_time_scale": scale,
        "pre_event_overlap_s": round(pre_s, 3),
        "post_event_overlap_s": round(post_s, 3),
    }


def derive_outcome(bundle: ShowcaseCaseBundle, outcome: OutcomeName) -> OutcomeVariant:
    result = _search_roundabout(bundle, outcome) if bundle.spec.terrain == "roundabout" else _search(bundle.timed, outcome, [0.0])
    if result is None and outcome == "collision":
        offsets = [value for step in range(1, 7) for value in (step * 0.1, -step * 0.1)]
        result = _search(bundle.timed, outcome, offsets)
    if result is None:
        raise ValueError(f"unable to derive {outcome} showcase for {bundle.spec.terrain}")
    timed, event, tuning = result
    source_metrics = dict(bundle.timed.risk_metrics)
    risk_metrics = {key: value for key, value in source_metrics.items() if key != "actual_min_ttc"}
    timing_policy = dict(source_metrics.get("timing_policy", {}))
    timing_policy["interaction_type"] = timed.scenario_type
    risk_metrics.update(
        {
            "collision": outcome == "collision",
            "min_distance": round(event.center_distance_m, 6),
            "obb_clearance": round(event.clearance_m, 6),
            "event_time": round(event.t, 6),
            "showcase_outcome": outcome,
            "source_risk_metrics": source_metrics,
            "timing_policy": timing_policy,
        }
    )
    timed = timed.model_copy(update={"risk_metrics": risk_metrics}, deep=True)
    return OutcomeVariant(
        outcome=outcome,
        timed=timed,
        event_time=event.t,
        center_distance_m=event.center_distance_m,
        obb_clearance_m=event.clearance_m,
        first_contact=outcome == "collision",
        tuning_parameters=tuning,
    )
