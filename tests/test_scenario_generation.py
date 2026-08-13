from __future__ import annotations

import json
from pathlib import Path

from roadscene_agent.scenario_generation import generate_scenario
from roadscene_agent.scenario_generation.geometry import project_point_to_polyline, sample_polyline_by_s
from roadscene_agent.scenario_generation.schemas import ActorSketch
from roadscene_agent.scenario_generation.trajectory import build_lane_aware_path
from roadscene_agent.scenario_generation.visualization import _scenario_focus_bounds


def test_sample_polyline_by_s() -> None:
    point, yaw = sample_polyline_by_s([(0.0, 0.0), (10.0, 0.0)], 4.0)

    assert point == (4.0, 0.0)
    assert yaw == 0.0


def test_project_point_to_polyline() -> None:
    s, projection, distance = project_point_to_polyline((4.0, 2.0), [(0.0, 0.0), (10.0, 0.0)])

    assert s == 4.0
    assert projection == (4.0, 0.0)
    assert distance == 2.0


def test_lane_aware_path_follows_lane_centerline() -> None:
    class Lane:
        lane_id = "lane_1"
        centerline = [(0.0, 0.0), (20.0, 0.0), (30.0, 10.0), (30.0, 30.0)]

    class MapInfoStub:
        def lane_by_id(self):
            return {"lane_1": Lane()}

    actor = ActorSketch(
        id="ego",
        role="lane_keep",
        route_lanes=["lane_1"],
        control_points=[(0.0, 0.0), (20.0, 0.0), (30.0, 10.0), (30.0, 30.0)],
        target_speed=8.0,
    )

    path = build_lane_aware_path(actor, MapInfoStub(), samples=40)
    max_distance = max(project_point_to_polyline(point, Lane.centerline)[2] for point in path)

    assert max_distance < 1e-6


def test_lane_aware_offset_segment_follows_lane_arc() -> None:
    class Lane:
        lane_id = "lane_1"
        centerline = [(0.0, 0.0), (20.0, 0.0), (30.0, 10.0), (30.0, 30.0)]

    class MapInfoStub:
        def lane_by_id(self):
            return {"lane_1": Lane()}

    actor = ActorSketch(
        id="npc",
        role="intrusion",
        route_lanes=["lane_1"],
        control_points=[(0.0, 0.0), (20.0, 0.0), (28.0, 18.0), (30.0, 30.0)],
        target_speed=8.0,
    )

    path = build_lane_aware_path(actor, MapInfoStub(), samples=80)
    max_distance = max(project_point_to_polyline(point, Lane.centerline)[2] for point in path)
    near_curve_points = [point for point in path if 23.0 <= point[0] <= 31.0 and 3.0 <= point[1] <= 14.0]

    assert max_distance <= 2.05
    assert len(near_curve_points) >= 8


def test_legacy_generate_scenario_routes_to_interaction_graph_pipeline(tmp_path: Path) -> None:
    result = generate_scenario(
        "主车跟随慢车后向左变道超车，目标车道后方快车接近形成风险",
        tmp_path / "legacy_lane_change",
        scenario_id="legacy_lane_change",
    )

    trajectory_path = Path(result.generation["trajectory_path"])
    interaction_graph_path = Path(result.artifacts["interaction_graph_json"])
    skill_report_path = Path(result.artifacts["skill_retrieval_report_json"])

    assert result.status == "ok"
    assert result.maneuver_source == "interaction_graph"
    assert trajectory_path.exists()
    assert interaction_graph_path.exists()
    assert skill_report_path.exists()

    graph = json.loads(interaction_graph_path.read_text(encoding="utf-8"))
    skill_report = json.loads(skill_report_path.read_text(encoding="utf-8"))

    assert graph["edges"][0]["priority"] == "dangerous"
    assert any(item["skill_name"] == "lane_change_overtake_risk" for item in skill_report["items"])


def test_legacy_generate_scenario_supports_t_intersection_fragment_pipeline(tmp_path: Path) -> None:
    result = generate_scenario(
        "我需要生成一个有四辆车，在T字路口，主车从左向右转弯之后，被对向车撞击的场景",
        tmp_path / "legacy_t_intersection",
        scenario_id="legacy_t_intersection",
    )

    assert result.status == "ok"
    assert result.selected_map["road_type"] == "t_intersection"
    assert Path(result.generation["trajectory_path"]).exists()
    assert Path(result.artifacts["scene_fragments_json"]).exists()

    trajectory = json.loads(Path(result.generation["trajectory_path"]).read_text(encoding="utf-8"))
    assert len(trajectory["actors"]) == 4
    assert trajectory["risk_metrics"]["lane_departure"] is False


def test_intersection_visualization_focus_bounds_from_core_points() -> None:
    all_points = [
        (-20.0, 0.0),
        (-5.0, 0.0),
        (0.0, 0.0),
        (8.0, 5.0),
        (12.0, 12.0),
    ]

    class MapInfoStub:
        road_type = "t_intersection"

    class SketchStub:
        interaction_points = []

    bounds = _scenario_focus_bounds(MapInfoStub(), SketchStub(), all_points)

    assert bounds is not None
    assert (bounds[2] - bounds[0]) < 80.0
