from __future__ import annotations

from pathlib import Path

from PIL import Image

from roadscene_agent.paper_showcase.cli import build_parser
from roadscene_agent.paper_showcase.compose import compose_showcase_figure
from roadscene_agent.paper_showcase.models import (
    CandidateEvaluation,
    CandidateMetrics,
    CandidateParameters,
    HardGateResult,
    MasterScenarioManifest,
    RenderedPanel,
    ScoreBreakdown,
    ShowcaseSearchConfig,
    canonical_hash,
)
from roadscene_agent.paper_showcase.pipeline import select_best_candidate, verify_master_hashes
from roadscene_agent.paper_showcase.renderer import oriented_vehicle_polygon, panel_layer_configs
from roadscene_agent.paper_showcase.scoring import (
    estimate_display_ttc,
    evaluate_hard_gate,
    score_candidate,
)
from roadscene_agent.paper_showcase.scenario import (
    build_showcase_plan,
    generate_candidate_parameters,
    load_showcase_context,
)


def test_canonical_hash_ignores_dictionary_key_order() -> None:
    assert canonical_hash({"b": 2, "a": 1}) == canonical_hash({"a": 1, "b": 2})


def test_showcase_defaults_encode_the_approved_near_miss_contract() -> None:
    config = ShowcaseSearchConfig()
    assert config.candidate_count == 48
    assert config.seed == 20260704
    assert config.min_distance_range_m == (0.8, 1.5)
    assert config.display_ttc_range_s == (0.8, 1.2)
    assert config.max_refinement_rounds == 5


def test_failed_hard_gate_keeps_machine_readable_reasons() -> None:
    result = HardGateResult(passed=False, reasons=["collision", "lane_departure"])
    assert result.reasons == ["collision", "lane_departure"]


def test_candidate_parameters_are_json_stable() -> None:
    candidate = CandidateParameters(
        candidate_id="candidate_000",
        ego_speed=6.5,
        risk_speed=8.8,
        arrival_delta=0.3,
        target_min_distance=1.1,
        background_speeds=[3.8, 4.4, 4.9],
        background_route_rotation=1,
    )
    assert candidate.model_dump(mode="json")["arrival_delta"] == 0.3


def test_candidate_generation_is_seeded_and_bounded() -> None:
    config = ShowcaseSearchConfig(candidate_count=12, seed=19)
    first = generate_candidate_parameters(config)
    second = generate_candidate_parameters(config)
    assert first == second
    assert len(first) == 12
    assert all(0.2 <= item.arrival_delta <= 0.5 for item in first)
    assert len({item.candidate_id for item in first}) == 12


def test_showcase_plan_uses_one_core_pair_and_three_diverse_background_actors() -> None:
    parameters = generate_candidate_parameters(ShowcaseSearchConfig(candidate_count=4))[0]
    plan = build_showcase_plan(parameters)
    assert plan.scenario_type == "left_turn_vs_straight_near_miss"
    assert plan.interactions[0].collision_expected is False
    assert plan.interactions[0].reference_actor_id == "ego"
    assert plan.interactions[0].risk_actor_id == "npc_attack"
    assert [item.actor_id for item in plan.background_actors] == ["npc_bg_1", "npc_bg_2", "npc_bg_3"]
    assert {item.route_source for item in plan.background_actors} == {
        "route_straight_6",
        "route_right_turn_9",
        "route_left_turn_12",
    }


def test_showcase_context_loads_the_fixed_four_way_map() -> None:
    map_info, retrieval = load_showcase_context()
    assert map_info.map_id == "generated_four_way_intersection_004"
    assert {route.name for route in retrieval.route_candidates} >= {"route_left_turn_4", "route_straight_14"}


def _valid_showcase_metrics() -> CandidateMetrics:
    return CandidateMetrics(
        validation_passed=True,
        collision=False,
        min_distance_m=1.08,
        display_ttc_s=0.96,
        closest_time_s=5.2,
        arrival_delta_s=0.31,
        lane_departure=False,
        max_curvature=0.14,
        max_lateral_acc=3.9,
        core_routes_forward=True,
        all_routes_forward=True,
        distinct_core_approaches=True,
        closest_to_anchor_m=0.35,
        max_speed_jump_mps=0.4,
        max_position_jump_m=1.2,
        background_collision_count=0,
        background_maneuver_count=3,
    )


def test_hard_gate_accepts_only_legal_non_collision_near_miss() -> None:
    config = ShowcaseSearchConfig()
    assert evaluate_hard_gate(_valid_showcase_metrics(), config).passed is True
    collision = _valid_showcase_metrics().model_copy(update={"collision": True})
    result = evaluate_hard_gate(collision, config)
    assert result.passed is False
    assert "collision" in result.reasons


def test_centered_near_miss_scores_higher_than_edge_case() -> None:
    centered = score_candidate(_valid_showcase_metrics(), label_overlap_count=0, path_margin_px=80.0)
    edge = score_candidate(
        _valid_showcase_metrics().model_copy(update={"min_distance_m": 1.49, "display_ttc_s": 1.19}),
        label_overlap_count=3,
        path_margin_px=12.0,
    )
    assert centered.total > edge.total


def test_display_ttc_is_projected_one_second_before_closest_frame() -> None:
    def point(t: float, x: float, velocity: float) -> dict[str, float]:
        return {"t": t, "x": x, "y": 0.0, "yaw": 0.0, "v": velocity, "curvature": 0.0}

    trajectory = {
        "scenario_id": "ttc_demo",
        "scenario_type": "crossing",
        "map_id": "map",
        "dt": 0.5,
        "actors": [
            {
                "actor_id": "ego",
                "role": "ego",
                "route_lanes": ["a"],
                "start_time": 0.0,
                "trajectory": [point(0.0, 0.0, 1.0), point(0.5, 0.5, 1.0), point(1.0, 1.0, 1.0)],
            },
            {
                "actor_id": "npc_attack",
                "role": "risk",
                "route_lanes": ["b"],
                "start_time": 0.0,
                "trajectory": [point(0.0, 2.0, 1.0), point(0.5, 1.5, 1.0), point(1.0, 1.0, 1.0)],
            },
        ],
    }
    assert estimate_display_ttc(trajectory) == 1.0


def test_display_ttc_interpolates_offset_actor_time_grids() -> None:
    def point(t: float, x: float) -> dict[str, float]:
        return {"t": t, "x": x, "y": 0.0, "yaw": 0.0, "v": 1.0, "curvature": 0.0}

    trajectory = {
        "scenario_id": "offset_ttc_demo",
        "scenario_type": "crossing",
        "map_id": "map",
        "dt": 0.5,
        "actors": [
            {
                "actor_id": "ego",
                "role": "ego",
                "route_lanes": ["a"],
                "start_time": 0.0,
                "trajectory": [point(t, t) for t in (0.0, 0.5, 1.0, 1.5, 2.0)],
            },
            {
                "actor_id": "npc_attack",
                "role": "risk",
                "route_lanes": ["b"],
                "start_time": 0.1,
                "trajectory": [point(t, 3.0 - t) for t in (0.1, 0.6, 1.1, 1.6, 2.1)],
            },
        ],
    }
    assert estimate_display_ttc(trajectory) == 1.0


def test_select_best_candidate_ignores_high_scoring_failed_gate(tmp_path) -> None:
    good = CandidateEvaluation(
        parameters=generate_candidate_parameters(ShowcaseSearchConfig(candidate_count=4))[0],
        output_dir=str(tmp_path / "good"),
        metrics=_valid_showcase_metrics(),
        gate=HardGateResult(passed=True),
        score=ScoreBreakdown(total=82.0),
    )
    bad = good.model_copy(deep=True)
    bad.parameters.candidate_id = "candidate_bad"
    bad.gate = HardGateResult(passed=False, reasons=["collision"])
    bad.score = ScoreBreakdown(total=99.0)
    assert select_best_candidate([bad, good]).parameters.candidate_id == good.parameters.candidate_id


def test_master_hash_verification_detects_mutation(tmp_path) -> None:
    artifact = tmp_path / "XYPath.json"
    artifact.write_text('{"actors": []}', encoding="utf-8")
    hashes = {"XYPath.json": canonical_hash({"actors": []})}
    assert verify_master_hashes(tmp_path, hashes) == []
    artifact.write_text('{"actors": [1]}', encoding="utf-8")
    assert verify_master_hashes(tmp_path, hashes) == ["XYPath.json"]


def test_panel_layers_are_strictly_progressive() -> None:
    layers = panel_layer_configs()
    assert layers["a"].show_interaction_graph is False
    assert layers["b"].show_interaction_graph is True
    assert layers["b"].show_spatial_paths is False
    assert layers["c"].show_spatial_paths is True
    assert layers["c"].show_timing is False
    assert layers["d"].show_timing is True
    assert layers["d"].show_validation is True


def test_oriented_vehicle_polygon_has_stable_vehicle_dimensions() -> None:
    polygon = oriented_vehicle_polygon(0.0, 0.0, 0.0)
    xs = [point[0] for point in polygon]
    ys = [point[1] for point in polygon]
    assert max(xs) - min(xs) == 3.2
    assert max(ys) - min(ys) == 1.35


def test_composed_showcase_exports_svg_and_300dpi_png(tmp_path) -> None:
    panels: dict[str, RenderedPanel] = {}
    for panel_id in "abcd":
        image_path = tmp_path / f"panel_{panel_id}.png"
        Image.new("RGB", (1600, 1100), (248, 249, 250)).save(image_path)
        panels[panel_id] = RenderedPanel(
            panel_id=panel_id,
            image_path=image_path,
            camera_hash="camera",
            master_hash="master",
            visible_layers=[panel_id],
        )
    parameters = generate_candidate_parameters(ShowcaseSearchConfig(candidate_count=4))[0]
    evaluation = CandidateEvaluation(
        parameters=parameters,
        output_dir=str(tmp_path),
        metrics=_valid_showcase_metrics(),
        gate=HardGateResult(passed=True),
        score=ScoreBreakdown(total=88.0),
    )
    manifest = MasterScenarioManifest(
        scenario_id="paper_demo",
        selected_candidate_id=parameters.candidate_id,
        source_map_id="map",
        source_map_info_path="map_info.json",
        seed=20260704,
        actor_ids=["ego", "npc_attack"],
        core_actor_ids=["ego", "npc_attack"],
        camera_bounds=(0.0, 0.0, 10.0, 10.0),
        shared_hashes={"XYPath.json": "hash"},
        selected_metrics=evaluation.metrics,
        selected_score=evaluation.score,
    )
    artifacts = compose_showcase_figure(panels, manifest, [evaluation], tmp_path)
    assert artifacts.figure_svg_path.endswith("showcase_figure.svg")
    assert artifacts.figure_png_path.endswith("showcase_figure_300dpi.png")
    with Image.open(artifacts.figure_png_path) as image:
        assert image.width >= 5000
        assert image.height >= 1300
        assert image.info["dpi"][0] >= 299
    svg = Path(artifacts.figure_svg_path).read_text(encoding="utf-8")
    assert svg.count("<image") == 4
    assert all(label in svg for label in ["(a)", "(b)", "(c)", "(d)"])


def test_showcase_cli_defaults_match_the_design_contract() -> None:
    args = build_parser().parse_args([])
    assert args.candidate_count == 48
    assert args.seed == 20260704
    assert args.max_refinement_rounds == 5
    assert args.output_dir.endswith("four_way_near_miss")
