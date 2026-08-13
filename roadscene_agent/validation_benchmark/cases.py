"""Benchmark case matrix for RoadSceneAgent capability tracking."""

from __future__ import annotations

from pydantic import BaseModel, Field


REQUIRED_TERRAINS = [
    "multi_lane_straight",
    "curve_road",
    "freeway_mainline",
    "freeway_ramp",
    "four_way_intersection",
    "t_intersection",
    "y_intersection_120",
    "y_intersection_asymmetric",
    "roundabout",
]


class BenchmarkCase(BaseModel):
    case_id: str
    terrain: str
    scenario_name: str
    request: str
    expected_road_type: str
    expected_vehicle_count: int = 3
    collision_expected: bool | None = None
    requires_conflict_point: bool = False
    requires_directionality: bool = True
    min_background_actors: int = 0
    min_background_route_behaviors: int = 0
    expected_map_constraints: dict[str, object] = Field(default_factory=dict)
    tags: list[str] = Field(default_factory=list)


def smoke_cases() -> list[BenchmarkCase]:
    return [
        _case(
            "smoke_multi_lane_straight_lane_change",
            "multi_lane_straight",
            "lane_change_overtake_risk",
            "生成一个三车多车道直路场景：主车跟随慢车后向左变道超车，目标车道后方快车接近形成近距离风险。",
            "multi_lane_straight",
            vehicles=3,
            collision=False,
        ),
        _case(
            "smoke_curve_opposite_intrusion",
            "curve_road",
            "opposite_intrusion",
            "生成一个双向弯道场景：对向车辆在弯道中短暂侵入主车车道，形成近距离风险。",
            "curve_road",
            vehicles=2,
            collision=False,
        ),
        _case(
            "smoke_freeway_cut_in",
            "freeway_mainline",
            "highway_cut_in_risk",
            "Generate a 4 vehicle freeway mainline cut-in risk scene: ego drives on the mainline, "
            "an adjacent-lane risk vehicle approaches and cuts in ahead of ego, and two background "
            "vehicles use safe non-core routes.",
            "freeway_mainline",
            vehicles=4,
            collision=False,
            bg=2,
            bg_behaviors=2,
        ),
        _case(
            "smoke_ramp_merge",
            "freeway_ramp",
            "merge_conflict",
            "Generate a 4 vehicle freeway ramp merge conflict scene: ego travels on the mainline, "
            "a ramp vehicle merges into the mainline near ego, and two background vehicles stay safe.",
            "freeway_ramp",
            vehicles=4,
            collision=False,
            conflict=True,
            bg=2,
            bg_behaviors=2,
        ),
        _case(
            "smoke_four_way_left_turn",
            "four_way_intersection",
            "left_turn_vs_straight_conflict",
            "生成一个四岔路口四车场景：主车无保护左转，对向直行车快速接近，两车在路口中心形成碰撞风险，另外两辆背景车安全通过。",
            "four_way_intersection",
            vehicles=4,
            collision=True,
            conflict=True,
            bg=2,
            bg_behaviors=2,
        ),
        _case(
            "smoke_t_intersection_turn_collision",
            "t_intersection",
            "turn_vs_straight_collision",
            "生成一个 T 字路口四车场景：主车转弯后与横向直行车发生碰撞风险，另外两辆背景车安全通过。",
            "t_intersection",
            vehicles=4,
            collision=True,
            conflict=True,
            bg=2,
            bg_behaviors=2,
        ),
        _case(
            "smoke_y_120_turn_crossing",
            "y_intersection_120",
            "y_turn_vs_crossing_conflict",
            "生成一个 Y 字三岔路口，三个分支夹角约 120 度，双向四车道；主车转弯，与跨向车辆在中心区域碰撞。",
            "t_intersection",
            vehicles=4,
            collision=True,
            conflict=True,
            bg=2,
            bg_behaviors=2,
            constraints={"t_angles_deg": [0, 120, 240], "lanes_per_direction": 2},
        ),
        _case(
            "smoke_y_asymmetric_turn_collision",
            "y_intersection_asymmetric",
            "asymmetric_y_turn_collision",
            "生成一个夹角是 150 度、150 度、60 度的非对称 Y 字三岔路口，双向四车道；主车转弯后被斜向来车撞击。",
            "t_intersection",
            vehicles=4,
            collision=True,
            conflict=True,
            bg=2,
            bg_behaviors=2,
            constraints={"t_angles_deg": [0, 150, 300], "lanes_per_direction": 2},
        ),
        _case(
            "smoke_roundabout_exit_cut_in",
            "roundabout",
            "roundabout_exit_cut_in",
            "生成一个五车环岛场景：主车准备驶出环岛，相邻内侧车辆快速接近并切入出口路径，背景车包含入环、环行和驶出。",
            "roundabout",
            vehicles=5,
            collision=False,
            bg=3,
            bg_behaviors=2,
        ),
    ]


def full_cases() -> list[BenchmarkCase]:
    return [
        *smoke_cases(),
        _case("full_straight_cut_in", "multi_lane_straight", "cut_in_risk", "多车道直路 cut-in 近失误，包含两辆背景车。", "multi_lane_straight", vehicles=4, collision=False, bg=2, bg_behaviors=2),
        _case("full_straight_rear_end", "multi_lane_straight", "rear_end_after_sudden_brake", "多车道直路前车突然减速，后车形成追尾风险。", "multi_lane_straight", vehicles=3, collision=True),
        _case("full_straight_background", "multi_lane_straight", "parallel_dense_background_flow", "多车道直路 8 车安全背景流，车辆分布在多条车道。", "multi_lane_straight", vehicles=8, bg=8, bg_behaviors=2),
        _case("full_freeway_rear_end", "freeway_mainline", "high_speed_rear_end_risk", "高速主线高速度跟车，前车减速后形成追尾风险。", "freeway_mainline", vehicles=3, collision=True),
        _case("full_freeway_background", "freeway_mainline", "multi_lane_background_flow", "高速主线 8 车背景流，不破坏核心车辆安全。", "freeway_mainline", vehicles=8, bg=8, bg_behaviors=2),
        _case("full_ramp_yield_near_miss", "freeway_ramp", "merge_yield_near_miss", "匝道车让行不足，主路车快速接近，在汇入点形成近失误。", "freeway_ramp", vehicles=4, collision=False, conflict=True, bg=2, bg_behaviors=2),
        _case("full_ramp_background", "freeway_ramp", "ramp_background_flow", "高速主路与匝道 6 车混合背景流，包含主路车和匝道车。", "freeway_ramp", vehicles=6, bg=6, bg_behaviors=2),
        _case("full_four_way_right_rear_end", "four_way_intersection", "right_turn_rear_end", "四岔路口 3 车场景：主车右转后被后车追尾，另有 1 辆车安全通过。", "four_way_intersection", vehicles=3, collision=True),
        _case("full_four_way_cross_traffic", "four_way_intersection", "cross_traffic_collision", "四岔路口横向直行车与主车在中心冲突点接近。", "four_way_intersection", vehicles=4, collision=True, conflict=True, bg=2, bg_behaviors=2),
        _case("full_four_way_background", "four_way_intersection", "intersection_background_mixed_flow", "四岔路口 8 车混合背景流，包含直行、左转、右转。", "four_way_intersection", vehicles=8, bg=8, bg_behaviors=3),
        _case("full_t_right_after_conflict", "t_intersection", "right_turn_after_conflict", "T 字路口四车场景：主车右转后被横向车辆撞击，另外两辆背景车安全通过。", "t_intersection", vehicles=4, collision=True, conflict=True, bg=2, bg_behaviors=2),
        _case("full_t_background", "t_intersection", "t_intersection_background_mixed_flow", "T 字路口 6 车混合背景流，背景车动作多样。", "t_intersection", vehicles=6, bg=6, bg_behaviors=2),
        _case("full_y_merge_like", "y_intersection_120", "y_merge_like_conflict", "120 度 Y 字路口两条斜向入口在汇合区域发生近距离交互。", "t_intersection", vehicles=4, collision=False, conflict=True, bg=2, bg_behaviors=2, constraints={"t_angles_deg": [0, 120, 240]}),
        _case("full_y_background", "y_intersection_120", "y_background_flow", "120 度 Y 字路口 6 车背景流，从不同分支进入和离开。", "t_intersection", vehicles=6, bg=6, bg_behaviors=2, constraints={"t_angles_deg": [0, 120, 240]}),
        _case("full_y_asymmetric_close_crossing", "y_intersection_asymmetric", "asymmetric_y_close_crossing", "150/150/60 非对称 Y 字三岔斜向交叉近失误。", "t_intersection", vehicles=4, collision=False, conflict=True, bg=2, bg_behaviors=2, constraints={"t_angles_deg": [0, 150, 300]}),
        _case("full_curve_rear_end", "curve_road", "curve_rear_end", "弯道视距不足，前车慢行，后车追近形成风险。", "curve_road", vehicles=3, collision=False),
        _case("full_curve_background", "curve_road", "curve_safe_background_flow", "弯道 6 车安全背景流，车辆沿各自方向通过。", "curve_road", vehicles=6, bg=6, bg_behaviors=2),
        _case("full_roundabout_enter_merge", "roundabout", "roundabout_enter_merge_conflict", "入环车辆与环内车辆在入口发生汇入冲突。", "roundabout", vehicles=4, collision=False, conflict=True, bg=2, bg_behaviors=2),
        _case("full_roundabout_circulate_close", "roundabout", "roundabout_circulate_close_interaction", "环岛内两车相邻车道环行，形成近距离交互。", "roundabout", vehicles=4, collision=False, bg=2, bg_behaviors=2),
        _case("full_roundabout_background", "roundabout", "roundabout_background_flow", "环岛 8 车混合背景流，包含入环、环行、驶出。", "roundabout", vehicles=8, bg=8, bg_behaviors=3),
    ]


def required_scenarios() -> list[BenchmarkCase]:
    return full_cases()


def _case(
    case_id: str,
    terrain: str,
    scenario_name: str,
    request: str,
    road_type: str,
    vehicles: int,
    collision: bool | None = None,
    conflict: bool = False,
    bg: int = 0,
    bg_behaviors: int = 0,
    constraints: dict[str, object] | None = None,
) -> BenchmarkCase:
    return BenchmarkCase(
        case_id=case_id,
        terrain=terrain,
        scenario_name=scenario_name,
        request=request,
        expected_road_type=road_type,
        expected_vehicle_count=vehicles,
        collision_expected=collision,
        requires_conflict_point=conflict,
        min_background_actors=bg,
        min_background_route_behaviors=bg_behaviors,
        expected_map_constraints=constraints or {},
    )
