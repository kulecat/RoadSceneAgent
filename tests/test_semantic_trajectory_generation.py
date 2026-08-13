from __future__ import annotations

import json
from pathlib import Path

import pytest
from PIL import Image, ImageDraw

from roadscene_agent.road_rag.schemas import Lane, MapInfo
from roadscene_agent.semantic_trajectory_generation.binding.lane_binder import MapBindingError, bind_lane_change_overtake_map
from roadscene_agent.semantic_trajectory_generation.geometry.frenet import (
    frenet_to_cartesian,
    quintic_smoothstep_derivative,
    quintic_smoothstep_second_derivative,
)
from roadscene_agent.semantic_trajectory_generation.geometry.polyline import sample_polyline_by_s
from roadscene_agent.semantic_trajectory_generation.primitives.lane_change import quintic_lane_change_profile
from roadscene_agent.semantic_trajectory_generation.primitives import (
    accelerate_points,
    cut_in_points,
    decelerate_points,
    intrusion_points,
    fast_approach_points,
    get_default_style,
    lane_change_points,
    lane_keep_points,
    merge_points,
    recover_to_lane_center_points,
    route_follow_points,
    roundabout_circulate_points,
    roundabout_enter_points,
    roundabout_exit_points,
    stop_or_yield_points,
    turn_left_points,
    turn_right_points,
)
from roadscene_agent.semantic_trajectory_generation.schemas import (
    ActorBinding,
    AnchorPlan,
    InteractionPlan,
    InteractionTimingPolicy,
    ManeuverActorSpec,
    ManeuverSpec,
    MapBinding,
    TimedActorTrajectory,
    TimedTrajectory,
    TrajectoryPoint,
    XYActorPath,
    XYPath,
    XYPoint,
)
from roadscene_agent.semantic_trajectory_generation.visualization import plot as scenario_plot
from roadscene_agent.semantic_trajectory_generation.validation.validator import compute_min_distance
from roadscene_agent.semantic_trajectory_generation.timing.optimizer import optimize_start_times
from roadscene_agent.semantic_trajectory_generation.timing.policy import build_interaction_timing_policy
from roadscene_agent.semantic_trajectory_generation.composer.primitive_composer import (
    _calibrate_actor_pair_start_time,
    _rear_end_interaction_point,
    _refine_path_interaction_point,
    _schedule_background_flow_safely,
    _should_calibrate_core_interaction,
    _stabilize_rear_end_near_miss,
)
from roadscene_agent.pipeline.orchestrator import run_llm_pipeline


def test_semantic_polyline_sampling() -> None:
    point, yaw = sample_polyline_by_s([(0.0, 0.0), (10.0, 0.0)], 4.0)

    assert point == (4.0, 0.0)
    assert yaw == 0.0


def test_frenet_left_offset_direction() -> None:
    point, _yaw = frenet_to_cartesian([(0.0, 0.0), (10.0, 0.0)], 5.0, 2.0)

    assert point == (5.0, 2.0)


def test_quintic_lane_change_profile_boundary_derivatives() -> None:
    assert quintic_lane_change_profile(0.0, 3.2) == pytest.approx(0.0)
    assert quintic_lane_change_profile(1.0, 3.2) == pytest.approx(3.2)
    assert quintic_smoothstep_derivative(0.0) == pytest.approx(0.0)
    assert quintic_smoothstep_derivative(1.0) == pytest.approx(0.0)
    assert quintic_smoothstep_second_derivative(0.0) == pytest.approx(0.0)
    assert quintic_smoothstep_second_derivative(1.0) == pytest.approx(0.0)


def test_style_none_keeps_default_primitives_on_nominal_paths() -> None:
    lane_a = Lane(lane_id="lane_a", lane_type="straight", centerline=[(0.0, 0.0), (100.0, 0.0)])
    lane_b = Lane(lane_id="lane_b", lane_type="straight", centerline=[(0.0, 3.2), (100.0, 3.2)])

    lane_keep = lane_keep_points("ego", "lane_a", 0.0, 20.0, phase="lane_keep")
    fast_approach = fast_approach_points("npc", "lane_a", 0.0, 20.0)
    lane_change = lane_change_points("ego", lane_a, lane_b, 10.0, 40.0)

    assert all(point.l == pytest.approx(0.0) for point in lane_keep)
    assert all(point.l == pytest.approx(0.0) for point in fast_approach)
    assert lane_change[0].l == pytest.approx(0.0)
    assert lane_change[-1].l == pytest.approx(3.2, abs=0.01)


def test_lane_keep_style_is_bounded_and_reproducible() -> None:
    style = get_default_style("aggressive", seed=42)

    first = lane_keep_points("ego", "lane_a", 0.0, 80.0, phase="lane_keep", style=style, lane_width=3.5)
    second = lane_keep_points("ego", "lane_a", 0.0, 80.0, phase="lane_keep", style=style, lane_width=3.5)

    limit = 3.5 / 2.0 - 2.0 / 2.0 - 0.3
    assert [point.l for point in first] == [point.l for point in second]
    assert any(abs(point.l) > 0.01 for point in first)
    assert all(abs(point.l) <= limit + 1e-6 for point in first)


def test_lane_change_profiles_preserve_endpoints_and_change_shape() -> None:
    lane_a = Lane(lane_id="lane_a", lane_type="straight", centerline=[(0.0, 0.0), (100.0, 0.0)])
    lane_b = Lane(lane_id="lane_b", lane_type="straight", centerline=[(0.0, 3.2), (100.0, 3.2)])

    normal = lane_change_points("ego", lane_a, lane_b, 10.0, 50.0, spacing=10.0, profile_type="normal")
    aggressive = lane_change_points("ego", lane_a, lane_b, 10.0, 50.0, spacing=10.0, profile_type="aggressive_late_cut")
    cautious = lane_change_points("ego", lane_a, lane_b, 10.0, 50.0, spacing=10.0, profile_type="cautious_early_drift")

    for points in (normal, aggressive, cautious):
        assert points[0].l == pytest.approx(0.0)
        assert points[-1].l == pytest.approx(3.2, abs=0.01)
    midpoint = len(normal) // 2
    assert aggressive[midpoint].l < normal[midpoint].l
    assert cautious[midpoint].l > normal[midpoint].l


def test_fast_approach_target_directed_offset_stays_inside_lane() -> None:
    points = fast_approach_points(
        "npc",
        "lane_a",
        0.0,
        100.0,
        spacing=10.0,
        target_s=50.0,
        target_l=3.0,
        aggressiveness=1.0,
        lane_width=3.5,
    )

    limit = 3.5 / 2.0 - 2.0 / 2.0 - 0.3
    assert max(point.l for point in points) == pytest.approx(limit)
    assert all(abs(point.l) <= limit + 1e-6 for point in points)


def test_extended_primitives_are_continuous() -> None:
    lane_a = Lane(lane_id="lane_a", lane_type="straight", centerline=[(0.0, 0.0), (100.0, 0.0)])
    lane_b = Lane(lane_id="lane_b", lane_type="straight", centerline=[(0.0, 3.2), (100.0, 3.2)])

    primitive_paths = [
        accelerate_points("ego", "lane_a", 0.0, 12.0),
        decelerate_points("ego", "lane_a", 12.0, 24.0),
        stop_or_yield_points("ego", "lane_a", 24.0, 30.0),
        cut_in_points("npc", lane_a, lane_b, 10.0, 34.0),
        intrusion_points("npc", lane_a, lane_b, 10.0, 22.0, 34.0),
        recover_to_lane_center_points("npc", "lane_a", 34.0, 46.0, l_start=1.0),
        route_follow_points("ego", [("lane_a", 0.0, 10.0), ("lane_a", 10.0, 20.0)]),
        merge_points("npc", lane_a, lane_b, 15.0, 40.0),
        turn_left_points("ego", [("lane_a", 0.0, 10.0)]),
        turn_right_points("ego", [("lane_a", 0.0, 10.0)]),
        roundabout_enter_points("ego", [("lane_a", 0.0, 10.0)]),
        roundabout_circulate_points("ego", [("lane_a", 0.0, 10.0)]),
        roundabout_exit_points("ego", [("lane_a", 0.0, 10.0)]),
    ]

    for points in primitive_paths:
        assert len(points) >= 2
        assert all(second.s >= first.s for first, second in zip(points, points[1:]))

    cut_in = primitive_paths[3]
    intrusion = primitive_paths[4]
    recover = primitive_paths[5]
    assert cut_in[0].l == pytest.approx(0.0)
    assert abs(cut_in[-1].l) == pytest.approx(3.2)
    assert intrusion[0].l == pytest.approx(0.0)
    assert intrusion[-1].l == pytest.approx(0.0, abs=0.01)
    assert recover[-1].l == pytest.approx(0.0)


def test_map_binding_rejects_single_lane() -> None:
    map_info = MapInfo(
        map_id="single_lane",
        road_type="multi_lane_straight",
        tags=["same_direction"],
        lanes=[
            Lane(
                lane_id="lane_0",
                lane_type="straight",
                centerline=[(0.0, 0.0), (120.0, 0.0)],
            )
        ],
    )

    with pytest.raises(MapBindingError):
        bind_lane_change_overtake_map(map_info, _test_lane_change_maneuver_spec("test"))


def test_map_binding_selects_same_direction_adjacent_lanes() -> None:
    path = Path("data/generated_maps/multi_lane_straight/generated_multi_lane_straight_001/map_info.json")
    map_info = MapInfo.model_validate_json(path.read_text(encoding="utf-8"))
    binding = bind_lane_change_overtake_map(map_info, _test_lane_change_maneuver_spec("test"))

    assert binding.lane_roles["ego_start_lane"] != binding.lane_roles["ego_target_lane"]
    assert binding.lane_width == pytest.approx(3.2, abs=0.7)


def test_interaction_timing_policy_uses_semantic_delta() -> None:
    binding = MapBinding(
        scenario_id="timing_test",
        map_id="map",
        road_type="multi_lane_straight",
        lane_roles={"ego_start_lane": "lane_a", "ego_target_lane": "lane_b"},
        actor_bindings=[
            ActorBinding(actor_id="ego", role="ego", lane_ids=["lane_a"], route_lanes=["lane_a"]),
            ActorBinding(actor_id="npc_attack", role="risk", lane_ids=["lane_b"], route_lanes=["lane_b"]),
        ],
        lane_width=3.2,
        route_length=120.0,
    )
    spec = _test_lane_change_maneuver_spec("timing_test")
    anchors = AnchorPlan(
        scenario_id="timing_test",
        map_id="map",
        anchors={},
        interaction=InteractionPlan(
            id="interaction_1",
            type="lane_change_close_interaction",
            ego_actor_id="ego",
            target_actor_id="npc_attack",
            ego_lane_id="lane_a",
            target_lane_id="lane_b",
            s=50.0,
            l=1.6,
            target_ttc=1.5,
            target_min_distance=1.2,
        ),
        derived_parameters={"lane_width": binding.lane_width},
    )

    policy = build_interaction_timing_policy(anchors, spec)

    assert policy.delta_t == pytest.approx(-0.2)
    assert policy.arrival_order == "risk_slightly_before_or_parallel"


def test_risk_calibration_preserves_semantic_arrival_window() -> None:
    reference_points = [
        TrajectoryPoint(t=float(index), x=float(index), y=0.0, yaw=0.0, v=1.0, curvature=0.0)
        for index in range(11)
    ]
    risk_points = [
        TrajectoryPoint(t=float(index), x=10.0, y=float(8 - index), yaw=0.0, v=1.0, curvature=0.0)
        for index in range(9)
    ]
    timed = TimedTrajectory(
        scenario_id="semantic_calibration",
        scenario_type="left_turn_vs_straight_conflict",
        map_id="map",
        dt=1.0,
        actors=[
            TimedActorTrajectory(
                actor_id="ego",
                role="reference",
                route_lanes=["lane_a"],
                start_time=0.0,
                trajectory=reference_points,
            ),
            TimedActorTrajectory(
                actor_id="npc_attack",
                role="risk",
                route_lanes=["lane_b"],
                start_time=0.0,
                trajectory=risk_points,
            ),
        ],
    )
    policy = InteractionTimingPolicy(
        interaction_id="interaction",
        interaction_type="left_turn_vs_straight_conflict",
        reference_actor_id="ego",
        risk_actor_id="npc_attack",
        arrival_order="near_simultaneous",
        delta_t=0.0,
        delta_t_range=(-0.5, 0.5),
        risk_window=(-1.0, 1.0),
        target_ttc=0.8,
        target_min_distance=0.6,
        collision_expected=True,
    )

    calibrated = _calibrate_actor_pair_start_time(
        timed,
        reference_id="ego",
        risk_id="npc_attack",
        target_min_distance=0.6,
        collision_expected=True,
        interaction_point=(10.0, 0.0),
        timing_policy=policy,
        search_window=4.0,
        step=1.0,
    )
    risk_actor = next(actor for actor in calibrated.actors if actor.actor_id == "npc_attack")

    assert risk_actor.start_time == pytest.approx(2.0)
    assert risk_actor.trajectory[-1].t == pytest.approx(10.0)


def test_non_collision_calibration_never_targets_collision_distance() -> None:
    reference_points = [
        TrajectoryPoint(t=float(index), x=float(index), y=0.0, yaw=0.0, v=1.0, curvature=0.0)
        for index in range(11)
    ]
    risk_points = [
        TrajectoryPoint(t=float(index), x=5.0, y=float(index - 5), yaw=1.57, v=1.0, curvature=0.0)
        for index in range(11)
    ]
    timed = TimedTrajectory(
        scenario_id="non_collision_calibration",
        scenario_type="merge_conflict",
        map_id="map",
        dt=1.0,
        actors=[
            TimedActorTrajectory(
                actor_id="ego",
                role="reference",
                route_lanes=["lane_a"],
                start_time=0.0,
                trajectory=reference_points,
            ),
            TimedActorTrajectory(
                actor_id="npc_attack",
                role="risk",
                route_lanes=["lane_b"],
                start_time=0.0,
                trajectory=risk_points,
            ),
        ],
    )
    policy = InteractionTimingPolicy(
        interaction_id="merge_interaction",
        interaction_type="merge_conflict",
        reference_actor_id="ego",
        risk_actor_id="npc_attack",
        arrival_order="near_simultaneous",
        delta_t=0.0,
        delta_t_range=(-0.5, 0.5),
        risk_window=(-1.0, 1.0),
        target_ttc=1.0,
        target_min_distance=0.5,
        collision_expected=False,
    )

    calibrated = _calibrate_actor_pair_start_time(
        timed,
        reference_id="ego",
        risk_id="npc_attack",
        target_min_distance=0.5,
        collision_expected=False,
        interaction_point=(5.0, 0.0),
        timing_policy=policy,
        search_window=1.0,
        step=1.0,
    )
    reference = next(actor for actor in calibrated.actors if actor.actor_id == "ego")
    risk_actor = next(actor for actor in calibrated.actors if actor.actor_id == "npc_attack")

    assert compute_min_distance(reference, risk_actor, calibrated.dt) >= 1.0


def test_intersection_conflict_point_is_refined_to_executable_path_crossing() -> None:
    reference = XYActorPath(
        actor_id="ego",
        role="reference",
        route_lanes=["a"],
        target_speed=5.0,
        points=[
            XYPoint(x=0.0, y=0.0, yaw=0.0, s=0.0, l=0.0, lane_id="a", phase="turn_left"),
            XYPoint(x=5.0, y=0.0, yaw=0.0, s=5.0, l=0.0, lane_id="a", phase="turn_left"),
            XYPoint(x=10.0, y=0.0, yaw=0.0, s=10.0, l=0.0, lane_id="a", phase="turn_left"),
        ],
    )
    risk = XYActorPath(
        actor_id="npc_attack",
        role="risk",
        route_lanes=["b"],
        target_speed=7.0,
        points=[
            XYPoint(x=5.0, y=-5.0, yaw=0.0, s=0.0, l=0.0, lane_id="b", phase="fast_approach"),
            XYPoint(x=5.0, y=0.0, yaw=0.0, s=5.0, l=0.0, lane_id="b", phase="fast_approach"),
            XYPoint(x=5.0, y=5.0, yaw=0.0, s=10.0, l=0.0, lane_id="b", phase="fast_approach"),
        ],
    )

    refined = _refine_path_interaction_point(reference, risk, original=(5.0, 3.0))

    assert refined == pytest.approx((5.0, 0.0))


def test_rear_end_interaction_point_is_inside_reference_route() -> None:
    reference = XYActorPath(
        actor_id="ego",
        role="reference",
        route_lanes=["lane_a"],
        target_speed=5.0,
        points=[
            XYPoint(x=float(index * 10), y=0.0, yaw=0.0, s=float(index * 10), l=0.0, lane_id="lane_a", phase="lane_keep")
            for index in range(11)
        ],
    )

    point = _rear_end_interaction_point(reference)

    assert point == pytest.approx((40.0, 0.0))
    assert point != pytest.approx((0.0, 0.0))


def test_background_flow_skips_core_risk_calibration() -> None:
    assert _should_calibrate_core_interaction("background_flow") is False
    assert _should_calibrate_core_interaction("left_turn_vs_straight_conflict") is True


def test_rear_end_near_miss_matches_lead_vehicle_after_target_gap() -> None:
    reference = TimedActorTrajectory(
        actor_id="ego",
        role="lead",
        route_lanes=["lane"],
        start_time=0.0,
        trajectory=[
            TrajectoryPoint(t=float(index), x=float(index), y=0.0, yaw=0.0, v=1.0, curvature=0.0)
            for index in range(11)
        ],
    )
    risk = TimedActorTrajectory(
        actor_id="npc_attack",
        role="rear",
        route_lanes=["lane"],
        start_time=1.0,
        trajectory=[
            TrajectoryPoint(
                t=float(index + 1),
                x=float(index * 2),
                y=0.0,
                yaw=0.0,
                v=2.0,
                curvature=0.0,
            )
            for index in range(10)
        ],
    )
    timed = TimedTrajectory(
        scenario_id="rear_end_near_miss",
        scenario_type="rear_end_risk",
        map_id="map",
        dt=1.0,
        actors=[reference, risk],
    )

    stabilized = _stabilize_rear_end_near_miss(timed, "ego", "npc_attack", target_gap=2.0)
    stabilized_risk = next(actor for actor in stabilized.actors if actor.actor_id == "npc_attack")
    late_points = [point for point in stabilized_risk.trajectory if point.t >= 5.0]

    assert late_points
    assert all(point.v == pytest.approx(1.0) for point in late_points)
    assert all(point.x <= point.t - 2.0 + 1e-6 for point in late_points)


def test_background_flow_scheduler_separates_crossing_trajectories() -> None:
    horizontal = TimedActorTrajectory(
        actor_id="bg_1",
        role="background",
        route_lanes=["horizontal"],
        start_time=0.0,
        trajectory=[
            TrajectoryPoint(t=float(index), x=float(index), y=0.0, yaw=0.0, v=1.0, curvature=0.0)
            for index in range(11)
        ],
    )
    vertical = TimedActorTrajectory(
        actor_id="bg_2",
        role="background",
        route_lanes=["vertical"],
        start_time=0.0,
        trajectory=[
            TrajectoryPoint(t=float(index), x=5.0, y=float(index - 5), yaw=0.0, v=1.0, curvature=0.0)
            for index in range(11)
        ],
    )
    timed = TimedTrajectory(
        scenario_id="safe_background",
        scenario_type="background_flow",
        map_id="map",
        dt=1.0,
        actors=[horizontal, vertical],
    )

    scheduled = _schedule_background_flow_safely(timed, minimum_separation=2.0, delay_step=1.0)
    first, second = scheduled.actors

    assert second.start_time > first.start_time
    assert compute_min_distance(first, second, scheduled.dt) >= 2.0


def test_visualization_road_surface_includes_sumo_junction_polygon() -> None:
    path = Path(
        "data/generated_maps/four_way_intersection/generated_four_way_intersection_004/map_info.json"
    )
    map_info = MapInfo.model_validate_json(path.read_text(encoding="utf-8"))

    polygons = scenario_plot.road_surface_render_polygons(map_info)

    assert polygons
    assert any(len(exterior) >= 8 for exterior, _holes in polygons)


def test_rear_end_policy_places_rear_actor_after_reference() -> None:
    front = XYActorPath(
        actor_id="front",
        role="front_vehicle",
        route_lanes=["lane_a"],
        target_speed=5.0,
        points=[
            XYPoint(x=0.0, y=0.0, yaw=0.0, s=0.0, l=0.0, lane_id="lane_a", phase="lane_keep"),
            XYPoint(x=30.0, y=0.0, yaw=0.0, s=30.0, l=0.0, lane_id="lane_a", phase="lane_keep"),
            XYPoint(x=50.0, y=0.0, yaw=0.0, s=50.0, l=0.0, lane_id="lane_a", phase="lane_keep"),
        ],
    )
    rear = XYActorPath(
        actor_id="rear",
        role="rear_vehicle",
        route_lanes=["lane_a"],
        target_speed=12.0,
        points=[
            XYPoint(x=0.0, y=0.0, yaw=0.0, s=0.0, l=0.0, lane_id="lane_a", phase="fast_approach"),
            XYPoint(x=30.0, y=0.0, yaw=0.0, s=30.0, l=0.0, lane_id="lane_a", phase="fast_approach"),
            XYPoint(x=50.0, y=0.0, yaw=0.0, s=50.0, l=0.0, lane_id="lane_a", phase="fast_approach"),
        ],
    )
    xy_path = XYPath(scenario_id="rear_end", map_id="map", actors=[front, rear], interaction_point=(30.0, 0.0))
    anchor_plan = AnchorPlan(
        scenario_id="rear_end",
        map_id="map",
        anchors={},
        interaction=InteractionPlan(
            id="interaction_1",
            type="rear_end",
            ego_actor_id="front",
            target_actor_id="rear",
            ego_lane_id="lane_a",
            target_lane_id="lane_a",
            s=30.0,
            l=0.0,
            target_ttc=1.0,
            target_min_distance=1.0,
        ),
        derived_parameters={},
    )
    policy = InteractionTimingPolicy(
        interaction_id="interaction_1",
        interaction_type="rear_end",
        reference_actor_id="front",
        risk_actor_id="rear",
        arrival_order="risk_after_reference",
        delta_t=0.4,
        delta_t_range=(0.2, 1.0),
        risk_window=(-0.5, 1.5),
        target_ttc=1.0,
        target_min_distance=1.0,
    )

    start_times = optimize_start_times(xy_path, anchor_plan, arrival_delta=0.0, timing_policy=policy)
    front_arrival = start_times["front"] + 30.0 / front.target_speed
    rear_arrival = start_times["rear"] + 30.0 / rear.target_speed

    assert rear_arrival - front_arrival == pytest.approx(0.4, abs=0.05)


def test_background_start_times_are_deterministically_staggered() -> None:
    def actor(actor_id: str, y: float, speed: float = 8.0, role: str | None = None) -> XYActorPath:
        return XYActorPath(
            actor_id=actor_id,
            role=role or ("background" if actor_id.startswith("npc_bg") else actor_id),
            route_lanes=[f"lane_{actor_id}"],
            target_speed=speed,
            points=[
                XYPoint(x=0.0, y=y, yaw=0.0, s=0.0, l=0.0, lane_id=f"lane_{actor_id}", phase="route_follow"),
                XYPoint(x=40.0, y=y, yaw=0.0, s=40.0, l=0.0, lane_id=f"lane_{actor_id}", phase="route_follow"),
            ],
        )

    xy_path = XYPath(
        scenario_id="stagger_demo",
        map_id="map",
        actors=[
            actor("ego", 0.0),
            actor("npc_attack", 1.0, 10.0),
            actor("npc_support", 1.5, 7.5, role="roundabout_exit_follow_vehicle"),
            actor("npc_bg_1", 2.0),
            actor("npc_bg_2", 3.0),
            actor("npc_bg_3", 4.0),
        ],
        interaction_point=(20.0, 0.0),
    )
    anchor_plan = AnchorPlan(
        scenario_id="stagger_demo",
        map_id="map",
        anchors={},
        interaction=InteractionPlan(
            id="interaction_1",
            type="roundabout_merge_conflict",
            ego_actor_id="ego",
            target_actor_id="npc_attack",
            ego_lane_id="lane_ego",
            target_lane_id="lane_npc_attack",
            s=20.0,
            l=0.0,
            target_ttc=1.0,
            target_min_distance=1.0,
        ),
        derived_parameters={},
    )

    first = optimize_start_times(xy_path, anchor_plan, arrival_delta=0.0)
    second = optimize_start_times(xy_path, anchor_plan, arrival_delta=0.0)
    background_times = [first[f"npc_bg_{index}"] for index in range(1, 4)]

    assert first == second
    assert len(set(background_times)) == 3
    assert all(time >= 0.0 for time in background_times)
    assert 0.4 <= first["npc_support"] - first["ego"] <= 1.2


def test_visualization_samples_lane_direction() -> None:
    sample_fn = getattr(scenario_plot, "sample_polyline_with_direction", None)
    assert sample_fn is not None

    position, direction = sample_fn([(0.0, 0.0), (10.0, 0.0)], 0.5)

    assert position == pytest.approx((5.0, 0.0))
    assert direction == pytest.approx((1.0, 0.0))


def test_roundabout_visualization_limits_direction_arrows_per_corridor() -> None:
    lanes = []
    for segment in range(24):
        for lane_index in range(6):
            lanes.append(
                Lane(
                    lane_id=f"ring_{segment}_{lane_index}",
                    centerline=[(float(segment), float(lane_index)), (float(segment + 1), float(lane_index))],
                )
            )
    lanes.extend(
        [
            Lane(lane_id="approach_1_to_r0_0", centerline=[(-10.0, 0.0), (0.0, 0.0)]),
            Lane(lane_id="r0_to_approach_1_0", centerline=[(0.0, 1.0), (-10.0, 1.0)]),
            Lane(lane_id="approach_2_to_r8_0", centerline=[(8.0, 10.0), (8.0, 5.0)]),
            Lane(lane_id="r8_to_approach_2_0", centerline=[(9.0, 5.0), (9.0, 10.0)]),
        ]
    )
    map_info = MapInfo(map_id="roundabout_arrows", road_type="roundabout", lanes=lanes)

    selected = scenario_plot.lane_direction_arrow_lanes(map_info)

    assert len(selected) <= 12
    assert any(lane.lane_id.startswith("ring_") for lane in selected)
    assert any(lane.lane_id.startswith("approach_") for lane in selected)


def test_roundabout_render_paths_merge_segmented_ring_lanes() -> None:
    lanes = [
        Lane(
            lane_id=f"ring_{segment}_{lane_index}",
            centerline=[(float(segment), float(lane_index)), (float(segment + 1), float(lane_index))],
        )
        for segment in range(24)
        for lane_index in range(6)
    ]
    lanes.append(Lane(lane_id="approach_1_to_r0_0", centerline=[(-10.0, 0.0), (0.0, 0.0)]))
    map_info = MapInfo(map_id="roundabout_paths", road_type="roundabout", lanes=lanes)

    render_paths = scenario_plot.lane_render_paths(map_info)

    ring_paths = [path for path in render_paths if path.lane_id.startswith("ring_lane_")]
    assert len(ring_paths) == 6
    assert len(render_paths) == 7
    assert all(len(path.centerline) >= 25 for path in ring_paths)


def test_lane_direction_arrow_uses_a_lightweight_stroke() -> None:
    image = Image.new("RGB", (60, 60), (255, 255, 255))
    draw = ImageDraw.Draw(image)

    scenario_plot.draw_direction_arrow(
        draw,
        lambda point: (int(point[0]), int(point[1])),
        (30.0, 30.0),
        (1.0, 0.0),
        16,
        (0, 0, 0),
        None,
    )

    dark_pixels = sum(1 for pixel in image.get_flattened_data() if sum(pixel) < 100)
    assert 12 <= dark_pixels <= 45


def test_publication_layout_reserves_non_overlapping_title_plot_and_footer() -> None:
    layout_fn = getattr(scenario_plot, "publication_layout", None)
    assert layout_fn is not None

    layout = layout_fn()

    assert layout.canvas_size == (1800, 1100)
    assert layout.title_rect[3] < layout.plot_rect[1]
    assert layout.plot_rect[3] < layout.footer_rect[1]


def test_publication_layout_uses_compact_canvas_for_wide_linear_scene() -> None:
    layout = scenario_plot.publication_layout(aspect_ratio=5.0)

    assert layout.canvas_size == (1800, 780)
    assert layout.title_rect[3] < layout.plot_rect[1]
    assert layout.plot_rect[3] < layout.footer_rect[1]


def test_publication_png_embeds_print_resolution(tmp_path: Path) -> None:
    output = tmp_path / "publication.png"
    image = Image.new("RGB", (180, 110), (255, 255, 255))

    scenario_plot.save_publication_image(image, output)

    with Image.open(output) as saved:
        dpi = saved.info.get("dpi")
    assert dpi is not None
    assert dpi[0] == pytest.approx(300.0, abs=1.0)
    assert dpi[1] == pytest.approx(300.0, abs=1.0)


def test_publication_transform_maps_geometry_inside_plot_region() -> None:
    layout = scenario_plot.publication_layout()

    transform, size = scenario_plot.build_transform(
        [(0.0, 0.0), (10.0, 20.0)],
        plot_rect=layout.plot_rect,
        canvas_size=layout.canvas_size,
    )
    first = transform((0.0, 0.0))
    second = transform((10.0, 20.0))

    assert size == layout.canvas_size
    for x, y in (first, second):
        assert layout.plot_rect[0] <= x <= layout.plot_rect[2]
        assert layout.plot_rect[1] <= y <= layout.plot_rect[3]


def test_publication_risk_callout_reports_distance_event_time_and_ttc() -> None:
    closest = scenario_plot.ClosestPairWithTime(
        first_actor_id="ego",
        second_actor_id="npc_attack",
        first_point=(1.0, 2.0),
        second_point=(1.8, 2.0),
        t=3.4,
        distance=0.8,
    )
    timed = TimedTrajectory(
        scenario_id="risk_label",
        scenario_type="cut_in_risk",
        map_id="map",
        dt=0.1,
        actors=[],
        risk_metrics={"actual_min_ttc": 1.25},
    )

    label = scenario_plot.risk_callout_text(closest, timed)

    assert "d_min = 0.80 m" in label
    assert "t = 3.4 s" in label
    assert "TTC = 1.25 s" in label


def test_publication_risk_callout_prefers_authoritative_validation_distance() -> None:
    closest = scenario_plot.ClosestPairWithTime(
        first_actor_id="ego",
        second_actor_id="npc_attack",
        first_point=(1.0, 2.0),
        second_point=(1.8, 2.0),
        t=3.4,
        distance=0.8,
    )
    timed = TimedTrajectory(
        scenario_id="risk_label",
        scenario_type="turn_conflict",
        map_id="map",
        dt=0.1,
        actors=[],
        risk_metrics={"min_distance": 0.42, "actual_min_ttc": 1.25},
    )

    label = scenario_plot.risk_callout_text(closest, timed)

    assert "d_min = 0.42 m" in label


def test_signal_aware_risk_callout_uses_reserved_lower_right_region() -> None:
    layout = scenario_plot.publication_layout()

    position = scenario_plot.risk_callout_position(
        first=(800, 450),
        second=(840, 470),
        layout=layout,
        signal_aware=True,
    )

    assert position[0] >= layout.plot_rect[2] - 500
    assert position[1] >= layout.plot_rect[3] - 120


def test_publication_linear_map_viewport_crops_unused_road_ends() -> None:
    map_info = MapInfo(
        map_id="long_straight",
        road_type="multi_lane_straight",
        lanes=[Lane(lane_id="lane_0", centerline=[(0.0, 0.0), (200.0, 0.0)])],
    )
    xy_path = XYPath(
        scenario_id="focused_view",
        map_id="long_straight",
        interaction_point=(70.0, 0.0),
        actors=[
            XYActorPath(
                actor_id="ego",
                role="ego",
                route_lanes=["lane_0"],
                target_speed=8.0,
                points=[
                    XYPoint(x=40.0, y=0.0, yaw=0.0, s=40.0, l=0.0, lane_id="lane_0", phase="lane_keep"),
                    XYPoint(x=100.0, y=0.0, yaw=0.0, s=100.0, l=0.0, lane_id="lane_0", phase="lane_keep"),
                ],
            )
        ],
    )
    anchor_plan = AnchorPlan(
        scenario_id="focused_view",
        map_id="long_straight",
        anchors={},
        derived_parameters={},
        interaction=InteractionPlan(
            id="interaction",
            type="lane_change_close_interaction",
            ego_actor_id="ego",
            target_actor_id="npc_attack",
            ego_lane_id="lane_0",
            target_lane_id="lane_0",
            s=70.0,
            l=0.0,
            target_ttc=1.5,
            target_min_distance=1.2,
        ),
    )

    points = scenario_plot.publication_view_points(map_info, xy_path, anchor_plan)
    xs = [point[0] for point in points]

    assert min(xs) > 0.0
    assert max(xs) < 200.0
    assert min(xs) <= 40.0
    assert max(xs) >= 100.0


def test_visualization_finds_closest_pair_with_time() -> None:
    closest_fn = getattr(scenario_plot, "find_closest_pair_with_time", None)
    assert closest_fn is not None
    timed = TimedTrajectory(
        scenario_id="closest",
        scenario_type="test",
        map_id="map",
        dt=0.5,
        actors=[
            TimedActorTrajectory(
                actor_id="ego",
                role="ego",
                route_lanes=["lane_a"],
                start_time=0.0,
                trajectory=[
                    TrajectoryPoint(t=0.0, x=0.0, y=0.0, yaw=0.0, v=1.0, curvature=0.0),
                    TrajectoryPoint(t=0.5, x=5.0, y=0.0, yaw=0.0, v=1.0, curvature=0.0),
                ],
            ),
            TimedActorTrajectory(
                actor_id="npc_attack",
                role="risk",
                route_lanes=["lane_b"],
                start_time=0.0,
                trajectory=[
                    TrajectoryPoint(t=0.0, x=2.0, y=0.0, yaw=0.0, v=1.0, curvature=0.0),
                    TrajectoryPoint(t=0.5, x=5.0, y=0.2, yaw=0.0, v=1.0, curvature=0.0),
                ],
            ),
        ],
    )

    closest = closest_fn(timed)

    assert closest is not None
    assert closest.t == pytest.approx(0.5)
    assert closest.distance == pytest.approx(0.2)
    assert closest.first_point == pytest.approx((5.0, 0.0))
    assert closest.second_point == pytest.approx((5.0, 0.2))


def test_visualization_samples_actor_time_markers() -> None:
    sample_fn = getattr(scenario_plot, "sample_actor_time_markers", None)
    assert sample_fn is not None
    actor = TimedActorTrajectory(
        actor_id="ego",
        role="ego",
        route_lanes=["lane_a"],
        start_time=0.0,
        trajectory=[
            TrajectoryPoint(t=0.0, x=0.0, y=0.0, yaw=0.0, v=1.0, curvature=0.0),
            TrajectoryPoint(t=0.5, x=1.0, y=0.0, yaw=0.0, v=1.0, curvature=0.0),
            TrajectoryPoint(t=1.0, x=2.0, y=0.0, yaw=0.0, v=1.0, curvature=0.0),
            TrajectoryPoint(t=1.5, x=3.0, y=0.0, yaw=0.0, v=1.0, curvature=0.0),
            TrajectoryPoint(t=2.0, x=4.0, y=0.0, yaw=0.0, v=1.0, curvature=0.0),
        ],
    )

    markers = sample_fn(actor, dt_marker=1.0)

    assert [marker.t for marker in markers] == [0.0, 1.0, 2.0]


def test_temporal_visualization_path_keeps_dense_timed_points() -> None:
    path_fn = getattr(scenario_plot, "timed_actor_path", None)
    assert path_fn is not None
    actor = TimedActorTrajectory(
        actor_id="ego",
        role="ego",
        route_lanes=["lane_a"],
        start_time=0.0,
        trajectory=[
            TrajectoryPoint(t=0.0, x=0.0, y=0.0, yaw=0.0, v=1.0, curvature=0.0),
            TrajectoryPoint(t=0.1, x=0.5, y=0.1, yaw=0.1, v=1.0, curvature=0.0),
            TrajectoryPoint(t=0.2, x=1.0, y=0.4, yaw=0.2, v=1.0, curvature=0.0),
            TrajectoryPoint(t=1.0, x=2.0, y=1.0, yaw=0.3, v=1.0, curvature=0.0),
        ],
    )

    path = path_fn(actor)
    markers = scenario_plot.sample_actor_time_markers(actor, dt_marker=1.0)

    assert path == [(0.0, 0.0), (0.5, 0.1), (1.0, 0.4), (2.0, 1.0)]
    assert len(path) == len(actor.trajectory)
    assert len(path) > len(markers)


def test_temporal_marker_label_avoids_repeating_actor_id_on_every_frame() -> None:
    label_fn = getattr(scenario_plot, "temporal_marker_label", None)
    assert label_fn is not None

    labels = [label_fn("npc_bg_4", index, 11, float(index), label_every_s=2.0) for index in range(11)]

    assert labels[0] == "npc_bg_4 start"
    assert labels[-1] == "end"
    assert labels[1] == ""
    assert labels[2] == "t=2s"
    assert labels[4] == "t=4s"
    assert all("npc_bg_4" not in label for label in labels[1:])
    assert label_fn("ego", 2, 11, 2.0, label_every_s=2.0, include_intermediate=False) == ""


def test_visualization_uses_centerline_fallback_boundaries_when_lane_edges_missing() -> None:
    boundary_fn = getattr(scenario_plot, "lane_render_boundaries", None)
    assert boundary_fn is not None
    lane = Lane(lane_id="lane_missing_edges", centerline=[(0.0, 0.0), (10.0, 0.0)])

    left, right, used_fallback = boundary_fn(lane, fallback_lane_width=3.5)

    assert used_fallback is True
    assert left[0] == pytest.approx((0.0, 1.75))
    assert right[0] == pytest.approx((0.0, -1.75))
    assert left[-1] == pytest.approx((10.0, 1.75))
    assert right[-1] == pytest.approx((10.0, -1.75))


def test_generate_reusable_lane_change_overtake_outputs(tmp_path: Path) -> None:
    result = run_llm_pipeline(
        "ego follows a slow vehicle and changes lane to overtake while a fast vehicle approaches in the target lane",
        output_root=tmp_path,
        scenario_id="test_lane_change_overtake",
        use_llm=False,
        generate_missing_maps=False,
    )

    expected = [
        result.artifacts["actor_role_plan_json"],
        result.artifacts["interaction_graph_json"],
        result.artifacts["skill_retrieval_report_json"],
        result.artifacts["scene_fragments_json"],
        result.artifacts["resource_allocation_report_json"],
        result.generation["anchor_plan_path"],
        result.generation["frenet_path_path"],
        result.generation["xy_path_path"],
        result.generation["primitive_style_report_path"],
        result.generation["timing_plan_path"],
        result.generation["trajectory_path"],
        result.generation["validation_report_path"],
        result.generation["visualization_path"],
        result.generation["temporal_visualization_path"],
    ]
    assert all(Path(path).exists() for path in expected)

    report = json.loads(Path(result.generation["validation_report_path"]).read_text(encoding="utf-8"))
    trajectory = json.loads(Path(result.generation["trajectory_path"]).read_text(encoding="utf-8"))
    anchors = json.loads(Path(result.generation["anchor_plan_path"]).read_text(encoding="utf-8"))
    timing_policy = json.loads(Path(result.generation["timing_plan_path"]).read_text(encoding="utf-8"))
    primitive_style_report = json.loads(Path(result.generation["primitive_style_report_path"]).read_text(encoding="utf-8"))
    graph = json.loads(Path(result.artifacts["interaction_graph_json"]).read_text(encoding="utf-8"))

    assert report["geometry"]["lane_constraint_pass"] is True
    assert report["behavior"]["risk_occurs_during_lane_change"] is True
    assert trajectory["risk_metrics"]["lane_departure"] is False
    assert trajectory["risk_metrics"]["collision"] is False
    assert trajectory["risk_metrics"]["min_distance"] is not None
    assert anchors["interaction"]["type"] == "lane_change_close_interaction"
    assert timing_policy["delta_t"] == pytest.approx(-0.2)
    assert graph["edges"][0]["interaction_type"] == "lane_change_overtake_risk"
    assert {actor["actor_id"] for actor in primitive_style_report["actors"]} == {"ego", "npc_front", "npc_attack"}


def _test_lane_change_maneuver_spec(scenario_id: str) -> ManeuverSpec:
    return ManeuverSpec(
        scenario_id=scenario_id,
        scenario_type="lane_change_overtake_risk",
        actors=[
            ManeuverActorSpec(
                actor_id="ego",
                role="lane_change_overtaking_vehicle",
                primitive_sequence=["follow", "lane_change", "lane_keep"],
                lane_relation="ego_initial_lane_to_left_neighbor",
                interaction_role="risk_subject",
                speed_policy="moderate_speed",
            ),
            ManeuverActorSpec(
                actor_id="npc_front",
                role="slow_leading_vehicle",
                primitive_sequence=["lane_keep"],
                lane_relation="same_as_ego_initial_lane",
                relative_position="ahead_of_ego",
                interaction_role="overtake_trigger",
                speed_policy="slow",
            ),
            ManeuverActorSpec(
                actor_id="npc_attack",
                role="fast_approaching_vehicle",
                primitive_sequence=["fast_approach"],
                lane_relation="ego_target_lane",
                relative_position="rear_to_interaction_point",
                interaction_role="risk_vehicle",
                speed_policy="fast",
            ),
        ],
        risk_target={"type": "lane_change_close_interaction", "target_ttc": 1.5, "target_min_distance": 1.2, "collision_expected": False},
        default_parameters={"front_vehicle_distance": 25.0, "ego_speed": 8.0, "front_speed": 5.0, "attack_speed": 11.0, "lane_change_duration": 4.0},
    )
