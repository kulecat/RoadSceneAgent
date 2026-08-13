from __future__ import annotations

import math

from scripts.generate_synthetic_clean_maps import (
    GenerationOptions,
    build_specs,
    default_roundabout_bearings,
    nearest_ring_index,
    parse_degrees,
)


def test_parse_degrees() -> None:
    assert parse_degrees("15,105,210,300") == [15.0, 105.0, 210.0, 300.0]
    assert parse_degrees("370,-10") == [10.0, 350.0]
    assert parse_degrees(None) is None


def test_generated_specs_include_realistic_curve_types() -> None:
    specs = build_specs(
        variant_count=1,
        seed=1,
        naturalness=0.5,
        options=GenerationOptions(
            roundabout_bearings_deg=[15.0, 105.0, 210.0, 300.0],
            roundabout_lanes=2,
            roundabout_shape="peanut",
            t_angles_deg=[185.0, 5.0, 92.0],
            three_way_lanes=2,
            four_way_bearings_deg=[0.0, 80.0, 180.0, 260.0],
            four_way_lanes=1,
            intersection_arm_length=22.0,
            t_arm_length=24.0,
            straight_lanes=4,
            bidirectional_lanes_each=1,
            divided_lanes_each=2,
            freeway_mainline_lanes=3,
            curve_turn_angle_deg=105.0,
            curve_lanes=2,
            smooth=True,
            smooth_samples=48,
        ),
    )

    map_ids = {spec.map_id for spec in specs}

    assert "generated_bidirectional_straight_001" in map_ids
    assert "generated_divided_straight_001" in map_ids
    assert "generated_freeway_mainline_001" in map_ids
    assert "generated_left_curve_road_001" in map_ids
    assert "generated_right_curve_road_001" in map_ids
    assert "generated_bidirectional_left_curve_road_001" in map_ids
    assert "generated_bidirectional_right_curve_road_001" in map_ids
    assert "generated_divided_left_curve_road_001" in map_ids
    assert "generated_divided_right_curve_road_001" in map_ids
    assert "generated_s_curve_road_001" in map_ids

    t_intersection = next(spec for spec in specs if spec.map_id == "generated_t_intersection_001")
    assert all(edge.lanes == 2 for edge in t_intersection.edges)
    assert max_node_distance(t_intersection.nodes) < 30.0

    four_way = next(spec for spec in specs if spec.map_id == "generated_four_way_intersection_001")
    assert max_node_distance(four_way.nodes) < 28.0
    actual_bearings = sorted(
        round(math.degrees(math.atan2(node.y, node.x)) % 360.0, 1)
        for node in four_way.nodes
        if node.node_id != "center"
    )
    assert actual_bearings != [0.0, 80.0, 180.0, 260.0]
    assert all(abs(actual - expected) <= 1.1 for actual, expected in zip(actual_bearings, [0.0, 80.0, 180.0, 260.0]))
    described_bearings = [
        float(value)
        for value in four_way.description.split("arm bearings ", 1)[1].split(" and ", 1)[0].split(",")
    ]
    assert described_bearings == actual_bearings

    roundabout = next(spec for spec in specs if spec.map_id == "generated_roundabout_001")
    assert "peanut" in roundabout.tags
    assert {"multi_lane", "same_direction", "lane_change", "cut_in", "exit", "adjacent_lane"} <= set(roundabout.tags)
    assert any(edge.lanes == 2 for edge in roundabout.edges if edge.edge_id.startswith("ring_"))

    left_curve = next(spec for spec in specs if spec.map_id == "generated_left_curve_road_001")
    right_curve = next(spec for spec in specs if spec.map_id == "generated_right_curve_road_001")
    assert significant_heading_delta_signs(left_curve.edges[0].shape) == {1}
    assert significant_heading_delta_signs(right_curve.edges[0].shape) == {-1}

    bidirectional_curve = next(spec for spec in specs if spec.map_id == "generated_bidirectional_left_curve_road_001")
    divided_curve = next(spec for spec in specs if spec.map_id == "generated_divided_left_curve_road_001")
    assert {edge.from_node for edge in bidirectional_curve.edges} == {"start", "end"}
    assert "opposite_direction" in bidirectional_curve.tags
    assert "median" in divided_curve.tags
    assert len(divided_curve.edges) == 4
    assert all(edge.lanes == 1 for edge in divided_curve.edges)


def test_explicit_four_way_bearings_are_exact_when_naturalness_is_zero() -> None:
    options = GenerationOptions(
        roundabout_bearings_deg=None,
        roundabout_lanes=2,
        roundabout_shape="circle",
        t_angles_deg=None,
        three_way_lanes=2,
        four_way_bearings_deg=[0.0, 80.0, 180.0, 260.0],
        four_way_lanes=2,
        intersection_arm_length=22.0,
        t_arm_length=24.0,
        straight_lanes=None,
        bidirectional_lanes_each=2,
        divided_lanes_each=2,
        freeway_mainline_lanes=3,
        curve_turn_angle_deg=40.0,
        curve_lanes=2,
        smooth=True,
        smooth_samples=48,
    )

    specs = build_specs(variant_count=1, seed=1, naturalness=0.0, options=options)
    four_way = next(spec for spec in specs if spec.map_id == "generated_four_way_intersection_001")
    actual_bearings = sorted(
        round(math.degrees(math.atan2(node.y, node.x)) % 360.0, 1)
        for node in four_way.nodes
        if node.node_id != "center"
    )

    assert actual_bearings == [0.0, 80.0, 180.0, 260.0]


def test_roundabout_defaults_are_not_cardinal_only() -> None:
    bearings = default_roundabout_bearings(variant_index=2, rng=__import__("random").Random(1), naturalness=0.3)

    assert len(bearings) == 5
    assert bearings != [0.0, 90.0, 180.0, 270.0]
    assert nearest_ring_index(90.0, ring_count=16) == 4


def test_default_bidirectional_roads_are_four_lane_total() -> None:
    specs = build_specs(variant_count=1, seed=7, naturalness=0.35)

    straight = next(spec for spec in specs if spec.map_id == "generated_bidirectional_straight_001")
    curve = next(spec for spec in specs if spec.map_id == "generated_bidirectional_left_curve_road_001")

    assert len(straight.edges) == 2
    assert len(curve.edges) == 2
    assert all(edge.lanes == 2 for edge in straight.edges)
    assert all(edge.lanes == 2 for edge in curve.edges)


def test_default_intersections_are_six_lane_bidirectional() -> None:
    specs = build_specs(variant_count=1, seed=7, naturalness=0.35)

    four_way = next(spec for spec in specs if spec.map_id == "generated_four_way_intersection_001")
    t_intersection = next(spec for spec in specs if spec.map_id == "generated_t_intersection_001")

    assert all(edge.lanes == 3 for edge in four_way.edges)
    assert all(edge.lanes == 3 for edge in t_intersection.edges)


def significant_heading_delta_signs(points: list[tuple[float, float]]) -> set[int]:
    headings = [
        math.degrees(math.atan2(second[1] - first[1], second[0] - first[0]))
        for first, second in zip(points, points[1:])
    ]
    signs = set()
    for first, second in zip(headings, headings[1:]):
        delta = normalize_angle(second - first)
        if abs(delta) <= 0.3:
            continue
        signs.add(1 if delta > 0 else -1)
    return signs


def normalize_angle(angle: float) -> float:
    while angle <= -180.0:
        angle += 360.0
    while angle > 180.0:
        angle -= 360.0
    return angle


def max_node_distance(nodes) -> float:
    return max(math.hypot(node.x, node.y) for node in nodes)
