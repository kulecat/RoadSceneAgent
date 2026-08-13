from __future__ import annotations

import json

from roadscene_agent.road_rag import MapDatabase, MapRetriever, parse_scenario_query
from roadscene_agent.road_rag.llm_query_parser import parse_query_with_llm_or_rules
from roadscene_agent.road_rag.map_constraints import extract_map_generation_constraints
from roadscene_agent.road_rag.schemas import ActorRequirement, Lane, MapInfo, ScenarioQuery, RouteTemplate


def test_parse_left_turn_query() -> None:
    query = parse_scenario_query("生成一个无保护左转与对向直行车辆冲突的危险场景")

    assert query.scenario_type == "left_turn_conflict"
    assert "left_turn" in query.required_tags
    assert query.requires_conflict_point is True
    assert query.actor_requirements[0].maneuver == "left_turn"


def test_parse_bidirectional_curve_query() -> None:
    query = parse_scenario_query("生成一个无隔离双向弯道上对向车辆越线侵入的危险场景")

    assert query.scenario_type == "opposite_direction_conflict"
    assert query.required_road_types == ["curve_road"]
    assert {"curve", "bidirectional", "opposite_direction", "undivided"} <= set(query.required_tags)


def test_parse_right_turn_rear_end_query() -> None:
    query = parse_scenario_query(
        "ego makes a normal right turn at a four-way intersection and is rear-ended after the turn"
    )

    assert query.scenario_type == "right_turn_rear_end"
    assert query.required_road_types == ["four_way_intersection"]
    assert {"intersection", "four_way", "right_turn", "straight"} <= set(query.required_tags)
    assert query.risk_requirements.collision_expected is True


def test_default_database_loads_generated_clean_maps() -> None:
    database = MapDatabase().load()

    assert len(database) >= 30
    assert database.get("generated_bidirectional_straight_001").map_info.road_type == "multi_lane_straight"
    assert all({"synthetic", "clean"} <= set(record.map_info.tags) for record in database)


def test_retrieve_left_turn_intersection_from_generated_maps() -> None:
    retriever = MapRetriever()
    result = retriever.retrieve_best("生成一个无保护左转与对向直行车辆冲突的危险场景")

    assert result.map_info.map_id.startswith("generated_")
    assert result.map_info.road_type in {"four_way_intersection", "t_intersection"}
    assert {"intersection", "left_turn", "opposite_straight"} <= set(result.map_info.tags)
    assert {route.maneuver for route in result.route_candidates} >= {"left_turn", "straight"}
    assert result.conflict_points


def test_four_way_or_t_candidate_query_does_not_force_t_intersection_constraint() -> None:
    query = ScenarioQuery(
        raw_text="Generate a four-way intersection left-turn conflict.",
        scenario_type="left_turn_conflict",
        required_road_types=["four_way_intersection", "t_intersection"],
        required_tags=[
            "synthetic",
            "clean",
            "intersection",
            "four_way",
            "left_turn",
            "straight",
            "opposite_straight",
        ],
        actor_requirements=[
            ActorRequirement(role="ego", maneuver="left_turn"),
            ActorRequirement(role="npc", maneuver="straight", relation="opposite_direction"),
        ],
        requires_conflict_point=True,
    )

    constraints = extract_map_generation_constraints(query)

    assert constraints.road_type is None


def test_spaced_t_intersection_request_forces_t_intersection_query() -> None:
    query, _metadata = parse_query_with_llm_or_rules(
        "生成一个 T 字路口四车场景：主车转弯后与横向直行车发生碰撞风险。",
        use_llm=False,
    )

    assert query.required_road_types == ["t_intersection"]
    assert "t_intersection" in query.required_tags


def test_retrieve_highway_cut_in_from_generated_maps() -> None:
    retriever = MapRetriever()
    result = retriever.retrieve_best("生成一个高速 cut-in 加塞危险场景")

    assert result.map_info.road_type == "freeway_mainline"
    assert {"freeway", "lane_change", "adjacent_lane"} <= set(result.map_info.tags)
    assert len(result.route_candidates) == 2


def test_retrieve_merge_ramp_from_generated_maps() -> None:
    retriever = MapRetriever()
    result = retriever.retrieve_best("生成一个匝道车辆汇入主路的危险场景")

    assert result.map_info.road_type == "freeway_ramp"
    assert {"ramp", "merge"} <= set(result.map_info.tags)
    assert any("ramp" in lane_id for route in result.route_candidates for lane_id in route.lane_sequence)


def test_retrieve_bidirectional_curve_from_generated_maps() -> None:
    retriever = MapRetriever()
    result = retriever.retrieve_best("生成一个无隔离双向弯道上对向车辆越线侵入的危险场景")

    assert result.map_info.road_type == "curve_road"
    assert {"curve", "bidirectional", "opposite_direction", "undivided"} <= set(result.map_info.tags)
    assert result.map_info.map_id.startswith("generated_bidirectional_")
    assert len(result.route_candidates) == 2


def test_retrieve_roundabout_from_generated_maps() -> None:
    retriever = MapRetriever()
    result = retriever.retrieve_best("生成一个环岛入口汇入冲突危险场景")

    assert result.map_info.road_type == "roundabout"
    assert {"roundabout", "merge", "yield"} <= set(result.map_info.tags)


def test_parse_roundabout_exit_cut_in_query_as_cut_in() -> None:
    query = parse_scenario_query("generate a roundabout exit cut-in scene")

    assert query.scenario_type == "cut_in"
    assert query.required_road_types == ["roundabout"]
    assert {"roundabout", "cut_in", "adjacent_lane", "exit"} <= set(query.required_tags)


def test_parse_multi_lane_background_flow_query() -> None:
    query = parse_scenario_query(
        "\u591a\u8f66\u9053\u76f4\u8def 8 \u8f66\u5b89\u5168\u80cc\u666f\u6d41\uff0c\u8f66\u8f86\u5206\u5e03\u5728\u591a\u6761\u8f66\u9053\u3002"
    )

    assert query.scenario_type == "background_flow"
    assert query.required_road_types == ["multi_lane_straight"]
    assert {"multi_lane", "straight"} <= set(query.required_tags)


def test_parse_ramp_background_flow_query() -> None:
    query = parse_scenario_query(
        "\u9ad8\u901f\u4e3b\u8def\u4e0e\u531d\u9053\u6df7\u5408\u80cc\u666f\u6d41\uff0c\u5305\u542b\u4e3b\u8def\u8f66\u548c\u531d\u9053\u8f66\u3002"
    )

    assert query.scenario_type == "background_flow"
    assert query.required_road_types == ["freeway_ramp"]
    assert {"ramp", "merge"} <= set(query.required_tags)


def test_parse_rear_end_with_background_text_is_not_background_flow() -> None:
    query = parse_scenario_query(
        "A leading vehicle suddenly brakes, a following vehicle creates a rear-end risk, "
        "and additional vehicles are safe background traffic."
    )

    assert query.scenario_type == "rear_end_risk"
    assert query.required_road_types == ["multi_lane_straight"]


def test_roundabout_entry_merge_query_normalizes_to_executable_cut_in() -> None:
    query, _metadata = parse_query_with_llm_or_rules(
        "\u5165\u73af\u8f66\u8f86\u4e0e\u73af\u5185\u8f66\u8f86\u5728\u5165\u53e3\u53d1\u751f\u6c47\u5165\u51b2\u7a81\u3002",
        use_llm=False,
    )

    assert query.scenario_type == "cut_in"
    assert query.required_road_types == ["roundabout"]
    assert {"roundabout", "cut_in", "adjacent_lane"} <= set(query.required_tags)
    assert "entry" not in query.required_tags
    assert query.requires_conflict_point is False


def test_retrieve_roundabout_entry_merge_uses_existing_roundabout_map() -> None:
    query, _metadata = parse_query_with_llm_or_rules(
        "\u5165\u73af\u8f66\u8f86\u4e0e\u73af\u5185\u8f66\u8f86\u5728\u5165\u53e3\u53d1\u751f\u6c47\u5165\u51b2\u7a81\u3002",
        use_llm=False,
    )

    result = MapRetriever().retrieve_best(query)

    assert result.map_info.road_type == "roundabout"
    assert {"roundabout", "adjacent_lane", "merge"} <= set(result.map_info.tags)


def test_parse_curve_rear_end_near_miss_uses_non_collision_gap() -> None:
    query = parse_scenario_query("\u5f2f\u9053\u89c6\u8ddd\u4e0d\u8db3\uff0c\u524d\u8f66\u6162\u884c\uff0c\u540e\u8f66\u8ffd\u8fd1\u5f62\u6210\u98ce\u9669\u3002")

    assert query.scenario_type == "rear_end_risk"
    assert query.required_road_types == ["curve_road"]
    assert query.risk_requirements.collision_expected is False
    assert query.risk_requirements.min_distance >= 2.0


def test_retrieve_right_turn_rear_end_from_generated_maps() -> None:
    retriever = MapRetriever()
    result = retriever.retrieve_best(
        "ego makes a normal right turn at a four-way intersection and is rear-ended after the turn"
    )

    assert result.map_info.road_type == "four_way_intersection"
    assert {"intersection", "four_way", "right_turn", "straight"} <= set(result.map_info.tags)


def test_retrieve_turn_conflict_filters_route_that_leaves_conflict_point(tmp_path) -> None:
    map_dir = tmp_path / "map"
    map_dir.mkdir()
    map_info = MapInfo(
        map_id="directional_retrieval_demo",
        road_type="t_intersection",
        tags=["synthetic", "clean", "intersection", "t_intersection", "left_turn", "straight"],
        topology={"intersection_type": "t_intersection"},
        lanes=[
            Lane(lane_id="arm_1_in_0", centerline=[(0.0, 0.0), (10.0, 0.0)]),
            Lane(lane_id="arm_2_out_0", centerline=[(5.0, 0.0), (20.0, 0.0)]),
            Lane(lane_id="arm_3_in_0", centerline=[(5.0, -10.0), (5.0, 10.0)]),
        ],
        route_templates=[
            RouteTemplate(name="ego_left", maneuver="left_turn", lane_sequence=["arm_1_in_0"]),
            RouteTemplate(name="bad_outgoing_straight", maneuver="straight", lane_sequence=["arm_2_out_0"]),
            RouteTemplate(name="valid_forward_crossing", maneuver="straight", lane_sequence=["arm_3_in_0"]),
        ],
    )
    (map_dir / "map_info.json").write_text(json.dumps(map_info.model_dump(mode="json")), encoding="utf-8")
    query = ScenarioQuery(
        raw_text="left turn conflict",
        scenario_type="left_turn_conflict",
        required_road_types=["t_intersection"],
        required_tags=["synthetic", "clean", "intersection", "t_intersection", "left_turn", "straight"],
        actor_requirements=[
            ActorRequirement(role="ego", maneuver="left_turn"),
            ActorRequirement(role="npc", maneuver="straight", relation="cross_traffic"),
        ],
        requires_conflict_point=True,
    )

    result = MapRetriever(tmp_path).retrieve_best(query)

    assert [route.name for route in result.route_candidates] == ["ego_left", "valid_forward_crossing"]
