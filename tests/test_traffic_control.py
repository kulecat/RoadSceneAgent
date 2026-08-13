from __future__ import annotations

from pathlib import Path

import pytest
from PIL import Image
from pydantic import ValidationError

from roadscene_agent.road_rag.schemas import Lane, MapInfo, RouteTemplate
from roadscene_agent.semantic_trajectory_generation.schemas import (
    AnchorPlan,
    InteractionPlan,
    TimedActorTrajectory,
    TimedTrajectory,
    TrajectoryPoint,
    XYActorPath,
    XYPath,
    XYPoint,
)
from roadscene_agent.semantic_trajectory_generation.traffic_control.controller import apply_signal_control
from roadscene_agent.semantic_trajectory_generation.traffic_control.calibration import calibrate_signal_near_miss
from roadscene_agent.semantic_trajectory_generation.traffic_control.validator import validate_signal_control
from roadscene_agent.semantic_trajectory_generation.visualization.plot import (
    plot_semantic_scenario,
    plot_temporal_scenario,
)
from roadscene_agent.semantic_trajectory_generation.traffic_control.geometry import (
    build_stop_line,
    derive_conflict_zone,
    first_forward_stop_line_crossing,
    movement_id,
)
from roadscene_agent.semantic_trajectory_generation.traffic_control.schemas import (
    ActorSignalExpectation,
    ConflictZone,
    SignalControlPlan,
    SignalInterval,
    SignalMovement,
    SignalValidationTargets,
    StopLine,
)


def sample_stop_line(lane_id: str = "north_in_0") -> StopLine:
    return StopLine(
        lane_id=lane_id,
        endpoints=((-1.75, -2.0), (1.75, -2.0)),
        center=(0.0, -2.0),
        forward_direction=(0.0, 1.0),
    )


def test_signal_control_plan_validates_fixed_windows() -> None:
    plan = SignalControlPlan(
        scenario_id="s1",
        junction_id="center",
        horizon_s=10.0,
        stop_lines=[sample_stop_line()],
        movement_states=[
            SignalMovement(
                movement_id="north_in_0->south_out_0",
                incoming_lane_id="north_in_0",
                outgoing_lane_id="south_out_0",
                intervals=[SignalInterval(start_s=0.0, end_s=10.0, state="RED")],
            )
        ],
        actor_expectations=[
            ActorSignalExpectation(
                actor_id="npc_attack",
                movement_id="north_in_0->south_out_0",
                expected_compliance="violate",
                expected_violation="red_light_running",
            )
        ],
        conflict_zone=ConflictZone(center=(0.0, 0.0), radius_m=3.0),
        targets=SignalValidationTargets(
            outcome="near_miss",
            collision_expected=False,
            min_distance_range=(0.8, 1.5),
            ttc_range=(0.8, 1.2),
            max_abs_arrival_delta=0.35,
            expected_violations=["red_light_running"],
        ),
    )

    assert plan.state_at("north_in_0->south_out_0", 4.0) == "RED"


def test_signal_movement_rejects_overlapping_intervals() -> None:
    with pytest.raises(ValidationError, match="ordered, non-overlapping"):
        SignalMovement(
            movement_id="north_in_0->south_out_0",
            incoming_lane_id="north_in_0",
            outgoing_lane_id="south_out_0",
            intervals=[
                SignalInterval(start_s=0.0, end_s=6.0, state="RED"),
                SignalInterval(start_s=5.0, end_s=10.0, state="GREEN"),
            ],
        )


def test_build_stop_line_is_two_metres_before_lane_end() -> None:
    lane = Lane(
        lane_id="west_in_0",
        centerline=[(-20.0, 0.0), (0.0, 0.0)],
        boundary_left=[(-20.0, 1.75), (0.0, 1.75)],
        boundary_right=[(-20.0, -1.75), (0.0, -1.75)],
    )

    stop_line = build_stop_line(lane, distance_before_junction_m=2.0)

    assert stop_line.center == pytest.approx((-2.0, 0.0))
    assert sorted(point[1] for point in stop_line.endpoints) == pytest.approx([-1.75, 1.75])


def test_forward_stop_line_crossing_is_detected_once() -> None:
    actor = TimedActorTrajectory(
        actor_id="ego",
        role="ego",
        route_lanes=["west_in_0", "east_out_0"],
        start_time=0.0,
        trajectory=[
            TrajectoryPoint(t=0.0, x=-4.0, y=0.0, yaw=0.0, v=2.0, curvature=0.0),
            TrajectoryPoint(t=1.0, x=-2.5, y=0.0, yaw=0.0, v=2.0, curvature=0.0),
            TrajectoryPoint(t=2.0, x=-1.5, y=0.0, yaw=0.0, v=2.0, curvature=0.0),
        ],
    )
    stop_line = StopLine(
        lane_id="west_in_0",
        endpoints=((-2.0, -1.75), (-2.0, 1.75)),
        center=(-2.0, 0.0),
        forward_direction=(1.0, 0.0),
    )

    crossing = first_forward_stop_line_crossing(actor, stop_line)

    assert crossing is not None
    assert crossing[0] == 1
    assert crossing[1] == pytest.approx(1.5)


def test_movement_id_uses_first_and_last_route_lanes() -> None:
    route = RouteTemplate(
        name="route_left_turn",
        maneuver="left_turn",
        lane_sequence=["west_in_0", ":center_0", "north_out_0"],
    )

    assert movement_id(route) == "west_in_0->north_out_0"


def test_conflict_zone_is_derived_from_route_geometry() -> None:
    map_info = MapInfo(
        map_id="cross",
        road_type="four_way_intersection",
        lanes=[
            Lane(lane_id="west_in_0", centerline=[(-10.0, 0.0), (0.0, 0.0)]),
            Lane(lane_id="east_out_0", centerline=[(0.0, 0.0), (10.0, 0.0)]),
            Lane(lane_id="south_in_0", centerline=[(0.0, -10.0), (0.0, 0.0)]),
            Lane(lane_id="north_out_0", centerline=[(0.0, 0.0), (0.0, 10.0)]),
        ],
    )
    horizontal = RouteTemplate(
        name="horizontal",
        maneuver="straight",
        lane_sequence=["west_in_0", "east_out_0"],
    )
    vertical = RouteTemplate(
        name="vertical",
        maneuver="straight",
        lane_sequence=["south_in_0", "north_out_0"],
    )

    zone = derive_conflict_zone(map_info, horizontal, vertical)

    assert zone.center == pytest.approx((0.0, 0.0), abs=0.25)
    assert zone.radius_m == pytest.approx(3.0)


def straight_timed_trajectory(actor_id: str = "npc_attack") -> TimedTrajectory:
    points = [
        TrajectoryPoint(
            t=round(index * 0.5, 3),
            x=-4.0 + index,
            y=0.0,
            yaw=0.0,
            v=2.0,
            curvature=0.0,
        )
        for index in range(13)
    ]
    return TimedTrajectory(
        scenario_id="signal_control_unit",
        scenario_type="signal_control",
        map_id="unit_map",
        dt=0.5,
        actors=[
            TimedActorTrajectory(
                actor_id=actor_id,
                role="risk_actor",
                route_lanes=["west_in_0", "east_out_0"],
                start_time=0.0,
                trajectory=points,
            )
        ],
    )


def single_actor_plan(*, compliance: str, intervals: list[SignalInterval], violation: str = "none") -> SignalControlPlan:
    movement = "west_in_0->east_out_0"
    return SignalControlPlan(
        scenario_id="signal_control_unit",
        junction_id="center",
        horizon_s=10.0,
        stop_lines=[
            StopLine(
                lane_id="west_in_0",
                endpoints=((-2.0, -1.75), (-2.0, 1.75)),
                center=(-2.0, 0.0),
                forward_direction=(1.0, 0.0),
            )
        ],
        movement_states=[
            SignalMovement(
                movement_id=movement,
                incoming_lane_id="west_in_0",
                outgoing_lane_id="east_out_0",
                intervals=intervals,
            )
        ],
        actor_expectations=[
            ActorSignalExpectation(
                actor_id="npc_attack",
                movement_id=movement,
                expected_compliance=compliance,
                expected_violation=violation,
            )
        ],
        conflict_zone=ConflictZone(center=(0.0, 0.0), radius_m=3.0),
        targets=SignalValidationTargets(outcome="risk_suppressed", collision_expected=False, min_pet_s=2.0),
    )


def test_red_compliant_actor_stops_and_releases_after_green() -> None:
    timed = straight_timed_trajectory()
    plan = single_actor_plan(
        compliance="obey",
        intervals=[
            SignalInterval(start_s=0.0, end_s=5.0, state="RED"),
            SignalInterval(start_s=5.0, end_s=10.0, state="GREEN"),
        ],
    )

    controlled, events = apply_signal_control(timed, plan)
    event = events.event_by_actor("npc_attack")

    assert event.stopped_before_line is True
    assert event.stop_duration_s >= 2.5
    assert event.stop_line_crossing_time is not None
    assert event.stop_line_crossing_time >= 5.0
    assert event.signal_state_at_crossing == "GREEN"
    assert event.violation_detected is False
    assert all(
        second.t > first.t
        for first, second in zip(controlled.actors[0].trajectory, controlled.actors[0].trajectory[1:])
    )


def test_off_grid_stop_line_crossing_is_not_backdated_into_red_phase() -> None:
    timed = straight_timed_trajectory()
    timed.actors[0].start_time = -0.07
    for point in timed.actors[0].trajectory:
        point.t = round(point.t - 0.07, 6)
    plan = single_actor_plan(
        compliance="obey",
        intervals=[
            SignalInterval(start_s=0.0, end_s=5.0, state="RED"),
            SignalInterval(start_s=5.0, end_s=10.0, state="GREEN"),
        ],
    )
    plan.stop_lines[0].center = (-2.03, 0.0)
    plan.stop_lines[0].endpoints = ((-2.03, -1.75), (-2.03, 1.75))

    _, events = apply_signal_control(timed, plan)
    event = events.event_by_actor("npc_attack")

    assert event.stop_line_crossing_time is not None
    assert event.stop_line_crossing_time >= 5.0
    assert event.signal_state_at_crossing == "GREEN"
    assert event.violation_detected is False


def test_planned_red_light_runner_crosses_without_being_stopped() -> None:
    timed = straight_timed_trajectory()
    plan = single_actor_plan(
        compliance="violate",
        intervals=[SignalInterval(start_s=0.0, end_s=10.0, state="RED")],
        violation="red_light_running",
    )

    controlled, events = apply_signal_control(timed, plan)
    event = events.event_by_actor("npc_attack")

    assert controlled == timed
    assert event.stop_line_crossing_time == pytest.approx(1.0)
    assert event.signal_state_at_crossing == "RED"
    assert event.stopped_before_line is False
    assert event.violation_detected is True


def test_signal_control_does_not_introduce_position_jumps() -> None:
    timed = straight_timed_trajectory()
    plan = single_actor_plan(
        compliance="obey",
        intervals=[
            SignalInterval(start_s=0.0, end_s=5.0, state="RED"),
            SignalInterval(start_s=5.0, end_s=10.0, state="GREEN"),
        ],
    )

    controlled, _ = apply_signal_control(timed, plan)
    points = controlled.actors[0].trajectory
    step_distances = [
        ((second.x - first.x) ** 2 + (second.y - first.y) ** 2) ** 0.5
        for first, second in zip(points, points[1:])
    ]

    assert max(step_distances) <= 1.05


def crossing_timed_trajectory() -> TimedTrajectory:
    def actor_points(axis: str) -> list[TrajectoryPoint]:
        points = []
        for index in range(41):
            coordinate = -10.0 + 0.5 * index
            x, y = (coordinate, 0.0) if axis == "x" else (0.0, coordinate)
            points.append(
                TrajectoryPoint(
                    t=round(index * 0.08, 3),
                    x=x,
                    y=y,
                    yaw=0.0 if axis == "x" else 1.570796,
                    v=6.25,
                    curvature=0.0,
                )
            )
        return points

    return TimedTrajectory(
        scenario_id="signal_near_miss_unit",
        scenario_type="crossing_conflict",
        map_id="unit_map",
        dt=0.08,
        actors=[
            TimedActorTrajectory(
                actor_id="ego",
                role="ego",
                route_lanes=["west_in_0", "east_out_0"],
                start_time=0.0,
                trajectory=actor_points("x"),
            ),
            TimedActorTrajectory(
                actor_id="npc_attack",
                role="risk_actor",
                route_lanes=["south_in_0", "north_out_0"],
                start_time=0.0,
                trajectory=actor_points("y"),
            ),
        ],
    )


def red_run_near_miss_plan(red_until: float = 10.0) -> SignalControlPlan:
    movement = "south_in_0->north_out_0"
    return SignalControlPlan(
        scenario_id="signal_near_miss_unit",
        junction_id="center",
        horizon_s=10.0,
        stop_lines=[
            StopLine(
                lane_id="south_in_0",
                endpoints=((-1.75, -2.0), (1.75, -2.0)),
                center=(0.0, -2.0),
                forward_direction=(0.0, 1.0),
            )
        ],
        movement_states=[
            SignalMovement(
                movement_id=movement,
                incoming_lane_id="south_in_0",
                outgoing_lane_id="north_out_0",
                intervals=[
                    SignalInterval(start_s=0.0, end_s=red_until, state="RED"),
                    *(
                        [SignalInterval(start_s=red_until, end_s=10.0, state="GREEN")]
                        if red_until < 10.0
                        else []
                    ),
                ],
            )
        ],
        actor_expectations=[
            ActorSignalExpectation(
                actor_id="npc_attack",
                movement_id=movement,
                expected_compliance="violate",
                expected_violation="red_light_running",
            )
        ],
        conflict_zone=ConflictZone(center=(0.0, 0.0), radius_m=1.0),
        targets=SignalValidationTargets(
            outcome="near_miss",
            collision_expected=False,
            min_distance_range=(0.8, 1.5),
            ttc_range=(0.8, 1.2),
            expected_violations=["red_light_running"],
        ),
    )


def test_calibrate_near_miss_hits_distance_and_ttc_targets() -> None:
    result = calibrate_signal_near_miss(
        timed=crossing_timed_trajectory(),
        plan=red_run_near_miss_plan(),
        reference_actor_id="ego",
        risk_actor_id="npc_attack",
        offsets=[round(-0.8 + 0.05 * index, 2) for index in range(33)],
    )

    assert 0.8 <= result.min_distance <= 1.5
    assert result.ttc is not None
    assert 0.8 <= result.ttc <= 1.2
    assert result.events.event_by_actor("npc_attack").signal_state_at_crossing == "RED"


def test_calibration_rejects_candidates_that_break_red_light_semantics() -> None:
    with pytest.raises(ValueError, match="preserves the required signal semantics"):
        calibrate_signal_near_miss(
            timed=crossing_timed_trajectory(),
            plan=red_run_near_miss_plan(red_until=0.5),
            reference_actor_id="ego",
            risk_actor_id="npc_attack",
            offsets=[0.0, 0.2, 0.4],
        )


def permissive_left_plan() -> SignalControlPlan:
    return SignalControlPlan(
        scenario_id="signal_near_miss_unit",
        junction_id="center",
        horizon_s=10.0,
        stop_lines=[
            StopLine(
                lane_id="west_in_0",
                endpoints=((-2.0, -1.75), (-2.0, 1.75)),
                center=(-2.0, 0.0),
                forward_direction=(1.0, 0.0),
            ),
            StopLine(
                lane_id="south_in_0",
                endpoints=((-1.75, -2.0), (1.75, -2.0)),
                center=(0.0, -2.0),
                forward_direction=(0.0, 1.0),
            ),
        ],
        movement_states=[
            SignalMovement(
                movement_id="west_in_0->east_out_0",
                incoming_lane_id="west_in_0",
                outgoing_lane_id="east_out_0",
                intervals=[SignalInterval(start_s=0.0, end_s=10.0, state="PERMISSIVE_GREEN")],
            ),
            SignalMovement(
                movement_id="south_in_0->north_out_0",
                incoming_lane_id="south_in_0",
                outgoing_lane_id="north_out_0",
                intervals=[SignalInterval(start_s=0.0, end_s=10.0, state="GREEN")],
            ),
        ],
        actor_expectations=[
            ActorSignalExpectation(
                actor_id="ego",
                movement_id="west_in_0->east_out_0",
                expected_compliance="permissive_yield",
                expected_violation="unsafe_gap_acceptance",
                priority_relation="yield_to_oncoming",
            ),
            ActorSignalExpectation(
                actor_id="npc_attack",
                movement_id="south_in_0->north_out_0",
                expected_compliance="obey",
            ),
        ],
        conflict_zone=ConflictZone(center=(0.0, 0.0), radius_m=1.0),
        targets=SignalValidationTargets(
            outcome="near_miss",
            collision_expected=False,
            min_distance_range=(0.8, 1.5),
            ttc_range=(0.8, 1.2),
            expected_violations=["unsafe_gap_acceptance"],
        ),
    )


def protected_left_plan() -> SignalControlPlan:
    plan = permissive_left_plan().model_copy(deep=True)
    plan.targets = SignalValidationTargets(
        outcome="risk_suppressed",
        collision_expected=False,
        min_pet_s=2.0,
    )
    plan.movement_states[0].intervals = [
        SignalInterval(start_s=0.0, end_s=10.0, state="GREEN_LEFT_ARROW")
    ]
    plan.movement_states[1].intervals = [
        SignalInterval(start_s=0.0, end_s=5.0, state="RED"),
        SignalInterval(start_s=5.0, end_s=10.0, state="GREEN"),
    ]
    plan.actor_expectations[0].expected_compliance = "protected"
    plan.actor_expectations[0].expected_violation = "none"
    plan.actor_expectations[1].expected_compliance = "obey"
    return plan


def test_s1_validator_requires_exactly_one_planned_red_violation() -> None:
    plan = red_run_near_miss_plan()
    calibrated = calibrate_signal_near_miss(
        crossing_timed_trajectory(),
        plan,
        reference_actor_id="ego",
        risk_actor_id="npc_attack",
        offsets=[round(-0.8 + 0.05 * index, 2) for index in range(33)],
    )

    report = validate_signal_control(calibrated.timed, plan, calibrated.events)

    assert report.passed is True
    assert report.signal_compliance["red_light_violation_count"] == 1
    assert report.signal_compliance["violating_actor_ids"] == ["npc_attack"]


def test_s2_validator_separates_gap_acceptance_from_red_violation() -> None:
    plan = permissive_left_plan()
    calibrated = calibrate_signal_near_miss(
        crossing_timed_trajectory(),
        plan,
        reference_actor_id="ego",
        risk_actor_id="npc_attack",
        offsets=[round(-0.8 + 0.05 * index, 2) for index in range(33)],
    )

    report = validate_signal_control(calibrated.timed, plan, calibrated.events)

    assert report.passed is True
    assert report.right_of_way["unsafe_gap_acceptance"] is True
    assert report.signal_compliance["red_light_violation_count"] == 0


def test_s3_validator_passes_only_when_conflict_is_suppressed() -> None:
    plan = protected_left_plan()
    controlled, events = apply_signal_control(crossing_timed_trajectory(), plan)

    report = validate_signal_control(controlled, plan, events)

    assert report.passed is True
    assert report.conflict_zone["overlap"] is False
    assert report.conflict_zone["pet_s"] >= 2.0
    assert report.risk["core_risk_suppressed"] is True


def test_signal_validator_runs_map_geometry_checks_when_map_is_available() -> None:
    map_info = MapInfo(
        map_id="unit_map",
        road_type="four_way_intersection",
        lanes=[
            Lane(lane_id="west_in_0", centerline=[(-11.0, 0.0), (0.0, 0.0)]),
            Lane(lane_id="east_out_0", centerline=[(0.0, 0.0), (11.0, 0.0)]),
            Lane(lane_id="south_in_0", centerline=[(0.0, -11.0), (0.0, 0.0)]),
            Lane(lane_id="north_out_0", centerline=[(0.0, 0.0), (0.0, 11.0)]),
        ],
    )
    plan = protected_left_plan()
    controlled, events = apply_signal_control(crossing_timed_trajectory(), plan)

    report = validate_signal_control(controlled, plan, events, map_info=map_info)

    assert report.geometry["map_geometry_checked"] is True
    assert report.geometry["time_monotonic"] is True
    assert report.geometry["reverse_motion"] is False
    assert report.geometry["passed"] is True


def test_signal_validator_uses_bound_route_corridor_through_junction_gap() -> None:
    map_info = MapInfo(
        map_id="junction_gap",
        road_type="four_way_intersection",
        lanes=[
            Lane(lane_id="west_in_0", centerline=[(-10.0, 0.0), (-5.0, 0.0)]),
            Lane(lane_id="east_out_0", centerline=[(5.0, 0.0), (10.0, 0.0)]),
            Lane(lane_id="south_in_0", centerline=[(0.0, -10.0), (0.0, -5.0)]),
            Lane(lane_id="north_out_0", centerline=[(0.0, 5.0), (0.0, 10.0)]),
        ],
    )
    route_bindings = {
        "ego": RouteTemplate(
            name="horizontal",
            maneuver="straight",
            lane_sequence=["west_in_0", "east_out_0"],
        ),
        "npc_attack": RouteTemplate(
            name="vertical",
            maneuver="straight",
            lane_sequence=["south_in_0", "north_out_0"],
        ),
    }
    plan = red_run_near_miss_plan()
    calibrated = calibrate_signal_near_miss(
        crossing_timed_trajectory(),
        plan,
        reference_actor_id="ego",
        risk_actor_id="npc_attack",
        offsets=[round(-0.8 + 0.05 * index, 2) for index in range(33)],
    )

    report = validate_signal_control(
        calibrated.timed,
        plan,
        calibrated.events,
        map_info=map_info,
        route_bindings=route_bindings,
    )

    assert report.geometry["lane_constraint_pass"] is True
    assert report.geometry["passed"] is True


def test_signal_visualization_draws_stop_lines_and_states(tmp_path: Path) -> None:
    map_info = MapInfo(
        map_id="unit_map",
        road_type="four_way_intersection",
        lanes=[
            Lane(
                lane_id="west_in_0",
                centerline=[(-6.0, 0.0), (0.0, 0.0)],
                boundary_left=[(-6.0, 1.75), (0.0, 1.75)],
                boundary_right=[(-6.0, -1.75), (0.0, -1.75)],
            ),
            Lane(
                lane_id="east_out_0",
                centerline=[(0.0, 0.0), (6.0, 0.0)],
                boundary_left=[(0.0, 1.75), (6.0, 1.75)],
                boundary_right=[(0.0, -1.75), (6.0, -1.75)],
            ),
            Lane(
                lane_id="south_in_0",
                centerline=[(0.0, -6.0), (0.0, 0.0)],
                boundary_left=[(-1.75, -6.0), (-1.75, 0.0)],
                boundary_right=[(1.75, -6.0), (1.75, 0.0)],
            ),
            Lane(
                lane_id="north_out_0",
                centerline=[(0.0, 0.0), (0.0, 6.0)],
                boundary_left=[(-1.75, 0.0), (-1.75, 6.0)],
                boundary_right=[(1.75, 0.0), (1.75, 6.0)],
            ),
        ],
    )
    plan = red_run_near_miss_plan()
    calibrated = calibrate_signal_near_miss(
        crossing_timed_trajectory(),
        plan,
        reference_actor_id="ego",
        risk_actor_id="npc_attack",
        offsets=[round(-0.8 + 0.05 * index, 2) for index in range(33)],
    )
    validation = validate_signal_control(calibrated.timed, plan, calibrated.events)
    actors = []
    for actor in calibrated.timed.actors:
        lane_id = actor.route_lanes[0]
        actors.append(
            XYActorPath(
                actor_id=actor.actor_id,
                role=actor.role,
                route_lanes=actor.route_lanes,
                target_speed=2.0,
                points=[
                    XYPoint(
                        x=point.x,
                        y=point.y,
                        yaw=point.yaw,
                        curvature=point.curvature,
                        s=float(index) * 0.5,
                        l=0.0,
                        lane_id=lane_id,
                        phase="route_follow",
                    )
                    for index, point in enumerate(actor.trajectory)
                ],
            )
        )
    xy_path = XYPath(
        scenario_id=plan.scenario_id,
        map_id=map_info.map_id,
        actors=actors,
        interaction_point=plan.conflict_zone.center,
    )
    anchor_plan = AnchorPlan(
        scenario_id=plan.scenario_id,
        map_id=map_info.map_id,
        anchors={},
        derived_parameters={},
        interaction=InteractionPlan(
            id="signal_interaction",
            type="crossing_conflict",
            ego_actor_id="ego",
            target_actor_id="npc_attack",
            ego_lane_id="west_in_0",
            target_lane_id="south_in_0",
            s=0.0,
            l=0.0,
            target_ttc=1.0,
            target_min_distance=1.2,
            collision_expected=False,
        ),
    )

    output = plot_semantic_scenario(
        map_info=map_info,
        xy_path=xy_path,
        timed=calibrated.timed,
        anchor_plan=anchor_plan,
        output_path=tmp_path / "signal.png",
        signal_control_plan=plan,
        signal_event_report=calibrated.events,
        signal_validation_report=validation,
    )
    temporal_output = plot_temporal_scenario(
        map_info=map_info,
        xy_path=xy_path,
        timed=calibrated.timed,
        anchor_plan=anchor_plan,
        output_path=tmp_path / "signal_temporal.png",
        signal_control_plan=plan,
        signal_event_report=calibrated.events,
        signal_validation_report=validation,
    )

    image = Image.open(output).convert("RGB")
    pixels = list(image.get_flattened_data())
    assert image.size[0] >= 1800
    assert temporal_output.exists()
    assert sum(pixel == (196, 40, 40) for pixel in pixels) > 20
    assert sum(pixel == (20, 20, 20) for pixel in pixels) > 20
