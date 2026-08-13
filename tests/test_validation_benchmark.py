from __future__ import annotations

import json
from pathlib import Path

from PIL import Image

from roadscene_agent.pipeline.report import PipelineResult
from roadscene_agent.validation_benchmark.analyzer import _background_behavior_labels, analyze_case_result
from roadscene_agent.validation_benchmark.ablation import (
    AblationVariantSpec,
    summarize_ablation_variants,
    write_ablation_outputs,
)
from roadscene_agent.validation_benchmark.cases import REQUIRED_TERRAINS, required_scenarios, smoke_cases
from roadscene_agent.validation_benchmark.background_scaling_experiment import (
    BackgroundDensityProbe,
    run_background_scaling_experiment,
    write_background_scaling_outputs,
)
from roadscene_agent.validation_benchmark.baseline_comparison import (
    run_baseline_comparison,
    write_baseline_comparison_outputs,
)
from roadscene_agent.validation_benchmark.completion_audit import (
    audit_experiment_completion,
    write_experiment_completion_outputs,
)
from roadscene_agent.validation_benchmark.failure_analysis import (
    collect_failure_analysis,
    write_failure_analysis_outputs,
)
from roadscene_agent.validation_benchmark.final_paper_charts import (
    build_final_paper_charts,
    write_final_paper_charts_outputs,
)
from roadscene_agent.validation_benchmark.figure_catalog import build_figure_catalog, write_figure_catalog_outputs
from roadscene_agent.validation_benchmark.map_generation_experiment import (
    MapGenerationProbe,
    run_map_generation_fallback_experiment,
    write_map_generation_experiment_outputs,
)
from roadscene_agent.validation_benchmark.live_llm_statistics import (
    collect_live_llm_statistics,
    write_live_llm_statistics_outputs,
)
from roadscene_agent.validation_benchmark.metadata_rejection_experiment import (
    run_metadata_rejection_experiment,
    write_metadata_rejection_outputs,
)
from roadscene_agent.validation_benchmark.module_contribution import (
    summarize_module_contributions,
    write_module_contribution_outputs,
)
from roadscene_agent.validation_benchmark.module_sensitivity import (
    summarize_module_sensitivity,
    write_module_sensitivity_outputs,
)
from roadscene_agent.validation_benchmark.paper_charts import (
    _format_chart_value,
    build_paper_charts,
    write_paper_charts_outputs,
)
from roadscene_agent.validation_benchmark.paper_package import build_paper_experiment_package
from roadscene_agent.validation_benchmark.primitive_coverage import (
    TARGET_PRIMITIVES,
    analyze_primitive_coverage,
    write_primitive_coverage_outputs,
)
from roadscene_agent.validation_benchmark.timing_semantics import (
    _arrival_order_passed,
    _phase_matches,
    analyze_timing_semantics,
    write_timing_semantics_outputs,
)
from roadscene_agent.validation_benchmark.run import build_parser
from roadscene_agent.validation_benchmark.runner import run_benchmark
from roadscene_agent.validation_benchmark.semantic_accuracy import (
    evaluate_semantic_accuracy,
    write_semantic_accuracy_outputs,
)
from roadscene_agent.validation_benchmark.strict_module_ablation import (
    build_strict_module_ablation,
    write_strict_module_ablation_outputs,
)
from roadscene_agent.validation_benchmark.visual_audit import audit_visualization_folder, write_visual_audit_outputs
from roadscene_agent.validation_benchmark.publication_render_audit import (
    audit_publication_render_folder,
    write_publication_render_outputs,
)
from roadscene_agent.validation_benchmark.visual_readability import (
    VisualReadabilityRating,
    build_visual_readability_report,
    write_visual_readability_outputs,
)
from roadscene_agent.validation_benchmark.traffic_signal_cases import traffic_signal_cases
from roadscene_agent.validation_benchmark.traffic_signal_experiment import run_traffic_signal_experiment


def test_smoke_cases_cover_all_required_terrains() -> None:
    cases = smoke_cases()

    assert {case.terrain for case in cases} == set(REQUIRED_TERRAINS)
    assert all(case.request for case in cases)
    assert all(case.expected_road_type for case in cases)


def test_traffic_signal_cases_are_frozen_and_counterfactual() -> None:
    cases = traffic_signal_cases()

    assert [case.case_id for case in cases] == [
        "signal_s1_red_light_near_miss",
        "signal_s2_permissive_left_near_miss",
        "signal_s3_protected_left_negative_control",
    ]
    assert cases[1].master_scenario_id == cases[2].master_scenario_id
    assert cases[1].base_composition_plan == cases[2].base_composition_plan
    assert cases[1].signal_directives != cases[2].signal_directives
    assert all(len(case.base_composition_plan.background_actors) == 2 for case in cases)


def test_traffic_signal_runner_writes_complete_outputs(tmp_path: Path) -> None:
    report = run_traffic_signal_experiment(
        output_dir=tmp_path,
        cases=traffic_signal_cases(),
        run_regression=False,
        keep_going=True,
    )

    assert report.total_cases == 3
    assert report.passed_cases == 3
    assert report.cases[0].arrival_delta_s is not None
    assert abs(report.cases[0].arrival_delta_s) <= 0.35
    assert (tmp_path / "traffic_signal_experiment_report.json").exists()
    assert (tmp_path / "traffic_signal_experiment_matrix.csv").exists()
    assert (tmp_path / "traffic_signal_experiment_summary.md").exists()
    for case in traffic_signal_cases():
        case_dir = tmp_path / "cases" / case.case_id
        assert (case_dir / "signal_control_plan.json").exists()
        assert (case_dir / "signal_event_report.json").exists()
        assert (case_dir / "signal_validation_report.json").exists()
        assert (case_dir / "trajectory.json").exists()
        trajectory = json.loads((case_dir / "trajectory.json").read_text(encoding="utf-8"))
        validation = json.loads((case_dir / "signal_validation_report.json").read_text(encoding="utf-8"))
        assert trajectory["risk_metrics"]["min_distance"] == validation["risk"]["min_distance"]
        assert trajectory["risk_metrics"]["actual_min_ttc"] == validation["risk"]["ttc"]


def test_benchmark_requests_do_not_contain_known_mojibake_sequences() -> None:
    requests = [case.request for case in required_scenarios()]

    assert not any(token in request for request in requests for token in ("鐢", "杞", "璺", "鍦"))


def test_required_scenarios_include_core_capability_targets() -> None:
    scenarios = {case.scenario_name for case in required_scenarios()}

    assert {
        "lane_change_overtake_risk",
        "cut_in_risk",
        "rear_end_after_sudden_brake",
        "merge_conflict",
        "turn_vs_straight_collision",
        "opposite_intrusion",
        "roundabout_exit_cut_in",
        "y_turn_vs_crossing_conflict",
        "asymmetric_y_turn_collision",
    } <= scenarios


def test_smoke_highway_cut_in_request_explicitly_asks_for_background_vehicles() -> None:
    case = next(item for item in smoke_cases() if item.scenario_name == "highway_cut_in_risk")

    assert "4 vehicle" in case.request.lower()
    assert "background" in case.request.lower()


def test_smoke_ramp_merge_request_explicitly_asks_for_background_vehicles() -> None:
    case = next(item for item in smoke_cases() if item.scenario_name == "merge_conflict")

    assert "4 vehicle" in case.request.lower()
    assert "background" in case.request.lower()


def test_analyzer_classifies_map_retrieval_failure() -> None:
    result = PipelineResult(
        request="need a Y intersection",
        scenario_id="case_failed_map",
        status="map_retrieval_failed",
        output_dir="outputs/missing",
        query_source="rules",
        selected_map={},
        errors=["No map satisfies the scenario query."],
    )
    case = smoke_cases()[0].model_copy(update={"expected_road_type": "t_intersection"})

    report = analyze_case_result(case, result)

    assert report.status == "failed_map_retrieval"
    assert any("No map satisfies" in reason for reason in report.failure_reasons)


def test_analyzer_checks_validation_and_visualization_artifacts(tmp_path: Path) -> None:
    scenario_dir = tmp_path / "case_ok"
    scenario_dir.mkdir()
    validation_path = scenario_dir / "validation_report.json"
    visualization_path = scenario_dir / "visualization.png"
    temporal_path = scenario_dir / "temporal_visualization.png"
    trajectory_path = scenario_dir / "trajectory.json"
    composer_report_path = scenario_dir / "primitive_composer_report.json"
    validation_path.write_text(
        json.dumps(
            {
                "passed": True,
                "risk": {"collision": False, "collision_expected": False, "min_distance": 1.2, "actual_min_ttc": 1.1},
                "geometry": {"lane_constraint_pass": True},
            }
        ),
        encoding="utf-8",
    )
    visualization_path.write_bytes(b"\x89PNG\r\n\x1a\nnot-empty")
    temporal_path.write_bytes(b"\x89PNG\r\n\x1a\nnot-empty")
    trajectory_path.write_text("{}", encoding="utf-8")
    composer_report_path.write_text(
        json.dumps(
            {
                "route_bindings": {
                    "ego": {"name": "route_a", "maneuver": "lane_change"},
                    "npc_attack": {"name": "route_b", "maneuver": "straight"},
                },
                "required_primitives": ["lane_change", "fast_approach"],
            }
        ),
        encoding="utf-8",
    )
    result = PipelineResult(
        request="straight lane change",
        scenario_id="case_ok",
        status="ok",
        output_dir=str(scenario_dir),
        query_source="rules",
        selected_map={"road_type": "multi_lane_straight"},
        generation={
            "validation_report_path": str(validation_path),
            "visualization_path": str(visualization_path),
            "temporal_visualization_path": str(temporal_path),
            "trajectory_path": str(trajectory_path),
            "primitive_composer_report_path": str(composer_report_path),
        },
    )
    case = smoke_cases()[0]

    report = analyze_case_result(case, result)

    assert report.status == "passed"
    assert report.passed is True
    assert report.metrics["validation_passed"] is True
    assert report.metrics["visualization_ok"] is True
    assert report.metrics["temporal_visualization_ok"] is True


def test_analyzer_counts_distinct_straight_background_lanes_as_diverse(tmp_path: Path) -> None:
    scenario_dir = tmp_path / "case_background"
    scenario_dir.mkdir()
    validation_path = scenario_dir / "validation_report.json"
    visualization_path = scenario_dir / "visualization.png"
    temporal_path = scenario_dir / "temporal_visualization.png"
    trajectory_path = scenario_dir / "trajectory.json"
    composer_report_path = scenario_dir / "primitive_composer_report.json"
    validation_path.write_text(json.dumps({"passed": True, "risk": {}, "geometry": {}}), encoding="utf-8")
    visualization_path.write_bytes(b"\x89PNG\r\n\x1a\nnot-empty")
    temporal_path.write_bytes(b"\x89PNG\r\n\x1a\nnot-empty")
    trajectory_path.write_text("{}", encoding="utf-8")
    composer_report_path.write_text(
        json.dumps(
            {
                "route_bindings": {
                    "ego": {"name": "route_ego", "maneuver": "straight", "lane_sequence": ["mainline_0"]},
                    "npc_attack": {"name": "route_attack", "maneuver": "straight", "lane_sequence": ["mainline_1"]},
                    "npc_bg_1": {"name": "route_bg_1", "maneuver": "straight", "lane_sequence": ["mainline_2"]},
                    "npc_bg_2": {"name": "route_bg_2", "maneuver": "straight", "lane_sequence": ["mainline_3"]},
                },
                "conflict_point": [10.0, 0.0],
                "required_primitives": ["route_follow", "fast_approach", "cut_in"],
            }
        ),
        encoding="utf-8",
    )
    result = PipelineResult(
        request="four vehicle freeway cut-in",
        scenario_id="case_background",
        status="ok",
        output_dir=str(scenario_dir),
        query_source="rules",
        selected_map={"road_type": "freeway_mainline"},
        generation={
            "validation_report_path": str(validation_path),
            "visualization_path": str(visualization_path),
            "temporal_visualization_path": str(temporal_path),
            "trajectory_path": str(trajectory_path),
            "primitive_composer_report_path": str(composer_report_path),
        },
    )
    case = smoke_cases()[2]

    report = analyze_case_result(case, result)

    assert report.status == "passed"
    assert report.metrics["background_actor_count"] == 2
    assert len(report.metrics["background_route_behaviors"]) >= 2


def test_intersection_background_diversity_requires_distinct_maneuvers_not_only_lanes(tmp_path: Path) -> None:
    scenario_dir = tmp_path / "case_intersection_background"
    scenario_dir.mkdir()
    validation_path = scenario_dir / "validation_report.json"
    visualization_path = scenario_dir / "visualization.png"
    temporal_path = scenario_dir / "temporal_visualization.png"
    trajectory_path = scenario_dir / "trajectory.json"
    composer_report_path = scenario_dir / "primitive_composer_report.json"
    validation_path.write_text(json.dumps({"passed": True, "risk": {}, "geometry": {}}), encoding="utf-8")
    visualization_path.write_bytes(b"\x89PNG\r\n\x1a\nnot-empty")
    temporal_path.write_bytes(b"\x89PNG\r\n\x1a\nnot-empty")
    trajectory_path.write_text("{}", encoding="utf-8")
    composer_report_path.write_text(
        json.dumps(
            {
                "route_bindings": {
                    "ego": {"name": "route_ego", "maneuver": "left_turn", "lane_sequence": ["arm_1_in_0", "arm_2_out_0"]},
                    "npc_attack": {"name": "route_attack", "maneuver": "straight", "lane_sequence": ["arm_2_in_0", "arm_3_out_0"]},
                    "npc_bg_1": {"name": "route_bg_1", "maneuver": "right_turn", "lane_sequence": ["arm_1_in_1", "arm_3_out_1"]},
                    "npc_bg_2": {"name": "route_bg_2", "maneuver": "right_turn", "lane_sequence": ["arm_1_in_2", "arm_3_out_2"]},
                },
                "conflict_point": [0.0, 0.0],
                "required_primitives": ["turn_left", "fast_approach", "route_follow"],
            }
        ),
        encoding="utf-8",
    )
    result = PipelineResult(
        request="Y intersection with two background vehicles",
        scenario_id="case_intersection_background",
        status="ok",
        output_dir=str(scenario_dir),
        query_source="mock",
        selected_map={"road_type": "t_intersection"},
        generation={
            "validation_report_path": str(validation_path),
            "visualization_path": str(visualization_path),
            "temporal_visualization_path": str(temporal_path),
            "trajectory_path": str(trajectory_path),
            "primitive_composer_report_path": str(composer_report_path),
        },
    )
    case = smoke_cases()[6].model_copy(update={"expected_map_constraints": {}})

    report = analyze_case_result(case, result)

    assert report.status == "failed_background_diversity"
    assert report.metrics["background_route_behaviors"] == ["right_turn"]


def test_roundabout_background_diversity_requires_enter_circulate_or_exit_mix(tmp_path: Path) -> None:
    scenario_dir = tmp_path / "case_roundabout_background"
    scenario_dir.mkdir()
    validation_path = scenario_dir / "validation_report.json"
    visualization_path = scenario_dir / "visualization.png"
    temporal_path = scenario_dir / "temporal_visualization.png"
    trajectory_path = scenario_dir / "trajectory.json"
    composer_report_path = scenario_dir / "primitive_composer_report.json"
    validation_path.write_text(json.dumps({"passed": True, "risk": {}, "geometry": {}}), encoding="utf-8")
    visualization_path.write_bytes(b"\x89PNG\r\n\x1a\nnot-empty")
    temporal_path.write_bytes(b"\x89PNG\r\n\x1a\nnot-empty")
    trajectory_path.write_text("{}", encoding="utf-8")
    composer_report_path.write_text(
        json.dumps(
            {
                "route_bindings": {
                    "ego": {"name": "route_ego", "maneuver": "right_turn", "lane_sequence": ["ring_0_0", "exit_1_0"]},
                    "npc_attack": {"name": "route_attack", "maneuver": "straight", "lane_sequence": ["ring_1_0", "ring_2_0"]},
                    "npc_bg_1": {"name": "route_bg_1", "maneuver": "straight", "lane_sequence": ["ring_2_0", "ring_3_0"]},
                    "npc_bg_2": {"name": "route_bg_2", "maneuver": "straight", "lane_sequence": ["ring_3_0", "ring_4_0"]},
                    "npc_bg_3": {"name": "route_bg_3", "maneuver": "straight", "lane_sequence": ["ring_4_0", "ring_5_0"]},
                },
                "conflict_point": [0.0, 0.0],
                "required_primitives": ["route_follow", "cut_in"],
            }
        ),
        encoding="utf-8",
    )
    result = PipelineResult(
        request="roundabout background",
        scenario_id="case_roundabout_background",
        status="ok",
        output_dir=str(scenario_dir),
        query_source="mock",
        selected_map={"road_type": "roundabout"},
        generation={
            "validation_report_path": str(validation_path),
            "visualization_path": str(visualization_path),
            "temporal_visualization_path": str(temporal_path),
            "trajectory_path": str(trajectory_path),
            "primitive_composer_report_path": str(composer_report_path),
        },
    )
    case = smoke_cases()[8]

    report = analyze_case_result(case, result)

    assert report.status == "failed_background_diversity"
    assert report.metrics["background_route_behaviors"] == ["roundabout_circulate"]


def test_analyzer_rejects_selected_map_that_violates_expected_geometry_constraints(tmp_path: Path) -> None:
    scenario_dir = tmp_path / "case_bad_map_constraints"
    scenario_dir.mkdir()
    map_info_path = scenario_dir / "map_info.json"
    validation_path = scenario_dir / "validation_report.json"
    visualization_path = scenario_dir / "visualization.png"
    temporal_path = scenario_dir / "temporal_visualization.png"
    trajectory_path = scenario_dir / "trajectory.json"
    composer_report_path = scenario_dir / "primitive_composer_report.json"
    map_info_path.write_text(
        json.dumps(
            {
                "map_id": "bad_t",
                "road_type": "t_intersection",
                "description": "A clean generated three-way intersection with arm bearings 0.0,90.0,180.0 and 1 lane(s) per directed arm.",
            }
        ),
        encoding="utf-8",
    )
    validation_path.write_text(json.dumps({"passed": True, "risk": {}, "geometry": {}}), encoding="utf-8")
    visualization_path.write_bytes(b"\x89PNG\r\n\x1a\nnot-empty")
    temporal_path.write_bytes(b"\x89PNG\r\n\x1a\nnot-empty")
    trajectory_path.write_text("{}", encoding="utf-8")
    composer_report_path.write_text(
        json.dumps(
            {
                "route_bindings": {
                    "ego": {"name": "route_a", "maneuver": "left_turn", "lane_sequence": ["arm_1_in_0", "arm_2_out_0"]},
                    "npc_attack": {"name": "route_b", "maneuver": "straight", "lane_sequence": ["arm_2_in_0", "arm_3_out_0"]},
                },
                "conflict_point": [0.0, 0.0],
                "required_primitives": ["turn_left", "fast_approach"],
            }
        ),
        encoding="utf-8",
    )
    result = PipelineResult(
        request="Y intersection",
        scenario_id="case_bad_map_constraints",
        status="ok",
        output_dir=str(scenario_dir),
        query_source="mock",
        selected_map={
            "road_type": "t_intersection",
            "map_info_path": str(map_info_path),
        },
        generation={
            "validation_report_path": str(validation_path),
            "visualization_path": str(visualization_path),
            "temporal_visualization_path": str(temporal_path),
            "trajectory_path": str(trajectory_path),
            "primitive_composer_report_path": str(composer_report_path),
        },
    )
    case = smoke_cases()[6]

    report = analyze_case_result(case, result)

    assert report.status == "failed_map_constraint"
    assert report.metrics["map_constraint_pass"] is False
    assert any("map constraint mismatch" in reason for reason in report.failure_reasons)


def test_analyzer_labels_roundabout_enter_circulate_and_exit_background_routes() -> None:
    labels = _background_behavior_labels(
        [
            {"maneuver": "right_turn", "lane_sequence": ["approach_1_to_r23_0", "ring_23_0"]},
            {"maneuver": "straight", "lane_sequence": ["ring_0_0", "ring_1_0"]},
            {"maneuver": "right_turn", "lane_sequence": ["ring_15_0", "r16_to_approach_4_0"]},
        ]
    )

    assert {"roundabout_enter", "roundabout_circulate", "roundabout_exit"} <= set(labels)


def test_benchmark_runner_writes_json_csv_and_markdown_reports(tmp_path: Path) -> None:
    def fake_pipeline(**kwargs):
        case_dir = Path(kwargs["output_root"]) / kwargs["scenario_id"]
        scenario_dir = case_dir / "scenario"
        scenario_dir.mkdir(parents=True)
        validation_path = scenario_dir / "validation_report.json"
        visualization_path = scenario_dir / "visualization.png"
        temporal_path = scenario_dir / "temporal_visualization.png"
        trajectory_path = scenario_dir / "trajectory.json"
        composer_report_path = scenario_dir / "primitive_composer_report.json"
        validation_path.write_text(json.dumps({"passed": True, "risk": {}, "geometry": {}}), encoding="utf-8")
        visualization_path.write_bytes(b"\x89PNG\r\n\x1a\nnot-empty")
        temporal_path.write_bytes(b"\x89PNG\r\n\x1a\nnot-empty")
        trajectory_path.write_text("{}", encoding="utf-8")
        composer_report_path.write_text(
            json.dumps(
                {
                    "route_bindings": {
                        "ego": {"name": "route_a", "maneuver": "lane_change"},
                        "npc_attack": {"name": "route_b", "maneuver": "straight"},
                    },
                    "required_primitives": ["lane_change", "fast_approach"],
                }
            ),
            encoding="utf-8",
        )
        return PipelineResult(
            request=kwargs["request"],
            scenario_id=kwargs["scenario_id"],
            status="ok",
            output_dir=str(case_dir),
            query_source="mock",
            selected_map={"road_type": "multi_lane_straight"},
            generation={
                "validation_report_path": str(validation_path),
                "visualization_path": str(visualization_path),
                "temporal_visualization_path": str(temporal_path),
                "trajectory_path": str(trajectory_path),
                "primitive_composer_report_path": str(composer_report_path),
            },
        )

    output_dir = tmp_path / "benchmark"
    report = run_benchmark(
        cases=[smoke_cases()[0]],
        output_dir=output_dir,
        pipeline_runner=fake_pipeline,
        use_llm=False,
        generate_missing_maps=False,
    )

    assert report.total_cases == 1
    assert report.passed_cases == 1
    assert report.passed_rate == 1.0
    assert (output_dir / "benchmark_report.json").exists()
    assert (output_dir / "benchmark_matrix.csv").exists()
    assert (output_dir / "benchmark_summary.md").exists()
    assert (output_dir / "cases" / smoke_cases()[0].case_id / "case_report.json").exists()


def test_benchmark_runner_passes_expected_map_constraints_to_pipeline(tmp_path: Path) -> None:
    captured_constraints = None

    def fake_pipeline(**kwargs):
        nonlocal captured_constraints
        captured_constraints = kwargs.get("map_constraints_override")
        case_dir = Path(kwargs["output_root"]) / kwargs["scenario_id"]
        scenario_dir = case_dir / "scenario"
        scenario_dir.mkdir(parents=True)
        validation_path = scenario_dir / "validation_report.json"
        visualization_path = scenario_dir / "visualization.png"
        temporal_path = scenario_dir / "temporal_visualization.png"
        trajectory_path = scenario_dir / "trajectory.json"
        composer_report_path = scenario_dir / "primitive_composer_report.json"
        map_info_path = case_dir / "map_info.json"
        map_info_path.write_text(
            json.dumps(
                {
                    "map_id": "matching_y",
                    "road_type": "t_intersection",
                    "description": "A clean generated three-way intersection with arm bearings 0.0,120.0,240.0 and 2 lane(s) per directed arm.",
                }
            ),
            encoding="utf-8",
        )
        validation_path.write_text(json.dumps({"passed": True, "risk": {}, "geometry": {}}), encoding="utf-8")
        visualization_path.write_bytes(b"\x89PNG\r\n\x1a\nnot-empty")
        temporal_path.write_bytes(b"\x89PNG\r\n\x1a\nnot-empty")
        trajectory_path.write_text("{}", encoding="utf-8")
        composer_report_path.write_text(
            json.dumps(
                {
                    "route_bindings": {
                        "npc_bg_1": {"name": "route_a", "maneuver": "left_turn", "lane_sequence": ["arm_1_in_0"]},
                        "npc_bg_2": {"name": "route_b", "maneuver": "right_turn", "lane_sequence": ["arm_2_in_0"]},
                    },
                    "required_primitives": ["route_follow"],
                }
            ),
            encoding="utf-8",
        )
        return PipelineResult(
            request=kwargs["request"],
            scenario_id=kwargs["scenario_id"],
            status="ok",
            output_dir=str(case_dir),
            query_source="mock",
            selected_map={"road_type": "t_intersection", "map_info_path": str(map_info_path)},
            generation={
                "validation_report_path": str(validation_path),
                "visualization_path": str(visualization_path),
                "temporal_visualization_path": str(temporal_path),
                "trajectory_path": str(trajectory_path),
                "primitive_composer_report_path": str(composer_report_path),
            },
        )

    case = smoke_cases()[6]

    run_benchmark(
        cases=[case],
        output_dir=tmp_path / "benchmark",
        pipeline_runner=fake_pipeline,
        use_llm=False,
        generate_missing_maps=False,
    )

    assert captured_constraints == case.expected_map_constraints


def test_benchmark_runner_passes_collision_expectation_to_pipeline(tmp_path: Path) -> None:
    captured_risk_override = None

    def fake_pipeline(**kwargs):
        nonlocal captured_risk_override
        captured_risk_override = kwargs.get("risk_requirements_override")
        case_dir = Path(kwargs["output_root"]) / kwargs["scenario_id"]
        scenario_dir = case_dir / "scenario"
        scenario_dir.mkdir(parents=True)
        validation_path = scenario_dir / "validation_report.json"
        visualization_path = scenario_dir / "visualization.png"
        temporal_path = scenario_dir / "temporal_visualization.png"
        trajectory_path = scenario_dir / "trajectory.json"
        composer_report_path = scenario_dir / "primitive_composer_report.json"
        validation_path.write_text(json.dumps({"passed": True, "risk": {}, "geometry": {}}), encoding="utf-8")
        visualization_path.write_bytes(b"\x89PNG\r\n\x1a\nnot-empty")
        temporal_path.write_bytes(b"\x89PNG\r\n\x1a\nnot-empty")
        trajectory_path.write_text("{}", encoding="utf-8")
        composer_report_path.write_text(
            json.dumps(
                {
                    "route_bindings": {
                        "ego": {"name": "route_a", "maneuver": "lane_change"},
                        "npc_attack": {"name": "route_b", "maneuver": "straight"},
                    },
                    "required_primitives": ["lane_change", "fast_approach"],
                }
            ),
            encoding="utf-8",
        )
        return PipelineResult(
            request=kwargs["request"],
            scenario_id=kwargs["scenario_id"],
            status="ok",
            output_dir=str(case_dir),
            query_source="mock",
            selected_map={"road_type": "multi_lane_straight"},
            generation={
                "validation_report_path": str(validation_path),
                "visualization_path": str(visualization_path),
                "temporal_visualization_path": str(temporal_path),
                "trajectory_path": str(trajectory_path),
                "primitive_composer_report_path": str(composer_report_path),
            },
        )

    case = smoke_cases()[0]

    run_benchmark(
        cases=[case],
        output_dir=tmp_path / "benchmark",
        pipeline_runner=fake_pipeline,
        use_llm=False,
        generate_missing_maps=False,
    )

    assert captured_risk_override == {"collision_expected": case.collision_expected}


def test_benchmark_runner_writes_rq_experiment_folders(tmp_path: Path) -> None:
    def fake_pipeline(**kwargs):
        case_dir = Path(kwargs["output_root"]) / kwargs["scenario_id"]
        scenario_dir = case_dir / "scenario"
        scenario_dir.mkdir(parents=True)
        validation_path = scenario_dir / "validation_report.json"
        visualization_path = scenario_dir / "visualization.png"
        temporal_path = scenario_dir / "temporal_visualization.png"
        trajectory_path = scenario_dir / "trajectory.json"
        composer_report_path = scenario_dir / "primitive_composer_report.json"
        validation_path.write_text(
            json.dumps(
                {
                    "passed": True,
                    "risk": {
                        "collision": False,
                        "collision_expected": False,
                        "min_distance": 1.4,
                        "actual_min_ttc": 1.2,
                    },
                    "geometry": {"lane_constraint_pass": True, "max_curvature": 0.04},
                }
            ),
            encoding="utf-8",
        )
        visualization_path.write_bytes(b"\x89PNG\r\n\x1a\nnot-empty")
        temporal_path.write_bytes(b"\x89PNG\r\n\x1a\nnot-empty")
        trajectory_path.write_text("{}", encoding="utf-8")
        composer_report_path.write_text(
            json.dumps(
                {
                    "route_bindings": {
                        "ego": {"name": "route_a", "maneuver": "lane_change"},
                        "npc_attack": {"name": "route_b", "maneuver": "straight"},
                    },
                    "required_primitives": ["lane_change", "fast_approach"],
                }
            ),
            encoding="utf-8",
        )
        return PipelineResult(
            request=kwargs["request"],
            scenario_id=kwargs["scenario_id"],
            status="ok",
            output_dir=str(case_dir),
            query_source="mock",
            selected_map={"road_type": "multi_lane_straight"},
            generation={
                "validation_report_path": str(validation_path),
                "visualization_path": str(visualization_path),
                "temporal_visualization_path": str(temporal_path),
                "trajectory_path": str(trajectory_path),
                "primitive_composer_report_path": str(composer_report_path),
            },
        )

    output_dir = tmp_path / "benchmark"
    run_benchmark(
        cases=[smoke_cases()[0]],
        output_dir=output_dir,
        pipeline_runner=fake_pipeline,
        use_llm=False,
        generate_missing_maps=False,
    )

    index_path = output_dir / "experiments" / "experiment_index.json"
    assert index_path.exists()
    index = json.loads(index_path.read_text(encoding="utf-8"))
    expected_groups = {
        "RQ1_semantic",
        "RQ2_map",
        "RQ3_interaction",
        "RQ4_trajectory",
        "RQ5_risk",
        "RQ6_background",
        "RQ7_visualization",
    }
    assert expected_groups <= set(index["groups"])
    for group in expected_groups:
        group_dir = output_dir / "experiments" / group
        assert (group_dir / "metrics.json").exists()
        assert (group_dir / "cases.csv").exists()
        assert (group_dir / "summary.md").exists()


def test_benchmark_background_board_marks_empty_density_buckets_as_na(tmp_path: Path) -> None:
    def fake_pipeline(**kwargs):
        case_dir = Path(kwargs["output_root"]) / kwargs["scenario_id"]
        scenario_dir = case_dir / "scenario"
        scenario_dir.mkdir(parents=True)
        validation_path = scenario_dir / "validation_report.json"
        visualization_path = scenario_dir / "visualization.png"
        temporal_path = scenario_dir / "temporal_visualization.png"
        trajectory_path = scenario_dir / "trajectory.json"
        composer_report_path = scenario_dir / "primitive_composer_report.json"
        validation_path.write_text(json.dumps({"passed": True, "risk": {}, "geometry": {}}), encoding="utf-8")
        visualization_path.write_bytes(b"\x89PNG\r\n\x1a\nnot-empty")
        temporal_path.write_bytes(b"\x89PNG\r\n\x1a\nnot-empty")
        trajectory_path.write_text("{}", encoding="utf-8")
        composer_report_path.write_text(
            json.dumps(
                {
                    "route_bindings": {
                        "ego": {"name": "route_a", "maneuver": "lane_change"},
                        "npc_attack": {"name": "route_b", "maneuver": "straight"},
                    },
                    "required_primitives": ["lane_change", "fast_approach"],
                }
            ),
            encoding="utf-8",
        )
        return PipelineResult(
            request=kwargs["request"],
            scenario_id=kwargs["scenario_id"],
            status="ok",
            output_dir=str(case_dir),
            query_source="mock",
            selected_map={"road_type": "multi_lane_straight"},
            generation={
                "validation_report_path": str(validation_path),
                "visualization_path": str(visualization_path),
                "temporal_visualization_path": str(temporal_path),
                "trajectory_path": str(trajectory_path),
                "primitive_composer_report_path": str(composer_report_path),
            },
        )

    report = run_benchmark(
        cases=[smoke_cases()[0]],
        output_dir=tmp_path / "benchmark",
        pipeline_runner=fake_pipeline,
        use_llm=False,
        generate_missing_maps=False,
    )

    assert report.background_board["4-car mixed background"] == "N/A"
    assert report.background_board["6-car mixed background"] == "N/A"
    assert report.background_board["8-car mixed background"] == "N/A"


def test_ablation_summary_reports_delta_from_full_system(tmp_path: Path) -> None:
    baseline_path = tmp_path / "ours_full" / "benchmark_report.json"
    weak_path = tmp_path / "without_map_constraints" / "benchmark_report.json"
    _write_minimal_benchmark_report(
        baseline_path,
        run_id="ours_full",
        cases=[
            _minimal_case("case_a", passed=True),
            _minimal_case("case_y", passed=True),
        ],
    )
    _write_minimal_benchmark_report(
        weak_path,
        run_id="without_map_constraints",
        cases=[
            _minimal_case("case_a", passed=True),
            _minimal_case("case_y", passed=False, status="failed_map_constraint"),
        ],
    )

    comparison = summarize_ablation_variants(
        [
            AblationVariantSpec(
                name="ours_full",
                report_path=baseline_path,
                description="Full InteractionGraph + SceneFragment pipeline.",
            ),
            AblationVariantSpec(
                name="without_map_constraints",
                report_path=weak_path,
                description="Map retrieval does not receive explicit geometric constraints.",
            ),
        ],
        baseline_name="ours_full",
    )

    weak_variant = next(item for item in comparison.variants if item.name == "without_map_constraints")
    assert comparison.baseline_name == "ours_full"
    assert weak_variant.passed_cases == 1
    assert weak_variant.pass_rate_delta == -0.5
    assert weak_variant.passed_cases_delta == -1
    assert weak_variant.newly_failed_case_ids == ["case_y"]
    assert weak_variant.status_counts["failed_map_constraint"] == 1


def test_ablation_outputs_write_json_csv_and_markdown(tmp_path: Path) -> None:
    baseline_path = tmp_path / "ours_full" / "benchmark_report.json"
    weak_path = tmp_path / "without_fix" / "benchmark_report.json"
    _write_minimal_benchmark_report(
        baseline_path,
        run_id="ours_full",
        cases=[_minimal_case("case_a", passed=True)],
    )
    _write_minimal_benchmark_report(
        weak_path,
        run_id="without_fix",
        cases=[_minimal_case("case_a", passed=False, status="failed_map_constraint")],
    )
    comparison = summarize_ablation_variants(
        [
            AblationVariantSpec(name="ours_full", report_path=baseline_path),
            AblationVariantSpec(name="without_fix", report_path=weak_path),
        ],
        baseline_name="ours_full",
    )

    output_dir = tmp_path / "ablation"
    write_ablation_outputs(output_dir, comparison)

    assert (output_dir / "ablation_report.json").exists()
    matrix = (output_dir / "ablation_matrix.csv").read_text(encoding="utf-8")
    summary = (output_dir / "ablation_summary.md").read_text(encoding="utf-8")
    assert "without_fix" in matrix
    assert "failed_map_constraint" in matrix
    assert "case_a" in summary
    assert "Passed rate delta" in summary


def test_paper_package_writes_table_summary_and_sample_visualization_index(tmp_path: Path) -> None:
    benchmark_root = tmp_path / "benchmark"
    report_path = benchmark_root / "benchmark_report.json"
    case_dir = benchmark_root / "cases" / "case_a" / "scenario"
    sample_dir = benchmark_root / "sample_visualizations"
    experiments_dir = benchmark_root / "experiments" / "RQ1_semantic"
    _write_minimal_benchmark_report(
        report_path,
        run_id="paper_run",
        cases=[
            {
                **_minimal_case("case_a", passed=True),
                "terrain": "curve_road",
                "scenario_name": "opposite_intrusion",
                "metrics": {
                    "pipeline_status": "ok",
                    "expected_road_type": "curve_road",
                    "selected_road_type": "curve_road",
                    "validation_passed": True,
                    "visualization_ok": True,
                    "temporal_visualization_ok": True,
                    "risk": {"passed": True, "min_distance": 1.2, "actual_min_ttc": 1.5},
                },
                "output_dir": str(benchmark_root / "cases" / "case_a"),
            }
        ],
    )
    case_dir.mkdir(parents=True)
    sample_dir.mkdir(parents=True)
    experiments_dir.mkdir(parents=True)
    (sample_dir / "case_a_visualization.png").write_bytes(b"png")
    (experiments_dir / "metrics.json").write_text(
        json.dumps(
            {
                "group_id": "RQ1_semantic",
                "title": "RQ1 Semantic",
                "total_cases": 1,
                "passed_cases": 1,
                "failed_cases": 0,
                "passed_rate": 1.0,
                "metric_summary": {"pipeline_ok_rate": 1.0},
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    package = build_paper_experiment_package(
        benchmark_root=benchmark_root,
        output_dir=tmp_path / "paper_package",
        ablation_root=None,
        live_root=None,
    )

    assert package.output_dir == str(tmp_path / "paper_package")
    assert (tmp_path / "paper_package" / "tables" / "main_benchmark_table.csv").exists()
    assert (tmp_path / "paper_package" / "tables" / "rq_metrics_table.csv").exists()
    assert (tmp_path / "paper_package" / "figures" / "sample_visualizations" / "case_a_visualization.png").exists()
    summary = (tmp_path / "paper_package" / "paper_experiment_summary.md").read_text(encoding="utf-8")
    assert "paper_run" in summary
    assert "opposite_intrusion" in summary


def test_paper_package_can_include_module_and_visual_audit_notes(tmp_path: Path) -> None:
    benchmark_root = tmp_path / "benchmark"
    report_path = benchmark_root / "benchmark_report.json"
    sample_dir = benchmark_root / "sample_visualizations"
    experiments_dir = benchmark_root / "experiments" / "RQ1_semantic"
    module_dir = tmp_path / "module_contribution"
    sensitivity_dir = tmp_path / "module_sensitivity"
    failure_dir = tmp_path / "failure_analysis"
    figure_catalog_dir = tmp_path / "figure_catalog"
    charts_dir = tmp_path / "paper_charts"
    visual_dir = tmp_path / "visual_audit"
    completion_dir = tmp_path / "completion_audit"
    baseline_dir = tmp_path / "baseline_comparison"
    _write_minimal_benchmark_report(report_path, run_id="paper_run", cases=[_minimal_case("case_a", passed=True)])
    sample_dir.mkdir(parents=True)
    experiments_dir.mkdir(parents=True)
    module_dir.mkdir()
    sensitivity_dir.mkdir()
    failure_dir.mkdir()
    figure_catalog_dir.mkdir()
    charts_dir.mkdir()
    visual_dir.mkdir()
    completion_dir.mkdir()
    baseline_dir.mkdir()
    (experiments_dir / "metrics.json").write_text(
        json.dumps({"group_id": "RQ1_semantic", "total_cases": 1, "passed_cases": 1, "failed_cases": 0}),
        encoding="utf-8",
    )
    (module_dir / "module_contribution_summary.md").write_text("module summary", encoding="utf-8")
    (module_dir / "module_contribution_matrix.csv").write_text("module,cases\n", encoding="utf-8")
    (module_dir / "module_contribution_report.json").write_text("{}", encoding="utf-8")
    (sensitivity_dir / "module_sensitivity_summary.md").write_text("sensitivity summary", encoding="utf-8")
    (sensitivity_dir / "module_sensitivity_matrix.csv").write_text("variant,cases\n", encoding="utf-8")
    (sensitivity_dir / "module_sensitivity_report.json").write_text("{}", encoding="utf-8")
    (failure_dir / "failure_analysis_summary.md").write_text("failure summary", encoding="utf-8")
    (failure_dir / "failure_analysis_matrix.csv").write_text("case,category\n", encoding="utf-8")
    (failure_dir / "failure_analysis_report.json").write_text("{}", encoding="utf-8")
    (figure_catalog_dir / "figure_catalog_summary.md").write_text("figure summary", encoding="utf-8")
    (figure_catalog_dir / "figure_catalog_matrix.csv").write_text("figure,path\n", encoding="utf-8")
    (figure_catalog_dir / "figure_catalog_report.json").write_text("{}", encoding="utf-8")
    (figure_catalog_dir / "contact_sheet.png").write_bytes(b"png")
    (charts_dir / "paper_charts_summary.md").write_text("charts summary", encoding="utf-8")
    (charts_dir / "paper_charts_matrix.csv").write_text("chart,value\n", encoding="utf-8")
    (charts_dir / "paper_charts_report.json").write_text("{}", encoding="utf-8")
    (charts_dir / "terrain_success_rate.png").write_bytes(b"png")
    (visual_dir / "visual_audit_summary.md").write_text("visual summary", encoding="utf-8")
    (visual_dir / "visual_audit_matrix.csv").write_text("file,valid\n", encoding="utf-8")
    (visual_dir / "visual_audit_report.json").write_text("{}", encoding="utf-8")
    (completion_dir / "experiment_completion_summary.md").write_text("completion summary", encoding="utf-8")
    (completion_dir / "experiment_completion_matrix.csv").write_text("requirement,status\n", encoding="utf-8")
    (completion_dir / "experiment_completion_report.json").write_text("{}", encoding="utf-8")
    (baseline_dir / "baseline_comparison_summary.md").write_text("baseline summary", encoding="utf-8")
    (baseline_dir / "baseline_comparison_report.json").write_text("{}", encoding="utf-8")

    package = build_paper_experiment_package(
        benchmark_root=benchmark_root,
        output_dir=tmp_path / "paper_package",
        module_contribution_root=module_dir,
        module_sensitivity_root=sensitivity_dir,
        failure_analysis_root=failure_dir,
        figure_catalog_root=figure_catalog_dir,
        paper_charts_root=charts_dir,
        visual_audit_root=visual_dir,
        completion_audit_root=completion_dir,
        additional_experiment_roots={"baseline_comparison": baseline_dir},
    )

    assert (tmp_path / "paper_package" / "notes" / "module_contribution" / "module_contribution_summary.md").exists()
    assert (tmp_path / "paper_package" / "notes" / "module_sensitivity" / "module_sensitivity_summary.md").exists()
    assert (tmp_path / "paper_package" / "notes" / "failure_analysis" / "failure_analysis_summary.md").exists()
    assert (tmp_path / "paper_package" / "figures" / "figure_catalog" / "figure_catalog_summary.md").exists()
    assert (tmp_path / "paper_package" / "figures" / "paper_charts" / "paper_charts_summary.md").exists()
    assert (tmp_path / "paper_package" / "notes" / "visual_audit" / "visual_audit_summary.md").exists()
    assert (tmp_path / "paper_package" / "notes" / "completion_audit" / "experiment_completion_summary.md").exists()
    assert (
        tmp_path
        / "paper_package"
        / "notes"
        / "additional_experiments"
        / "baseline_comparison"
        / "baseline_comparison_summary.md"
    ).exists()
    assert "module_contribution_notes" in package.files
    assert "module_sensitivity_notes" in package.files
    assert "failure_analysis_notes" in package.files
    assert "figure_catalog" in package.files
    assert "paper_charts" in package.files
    assert "visual_audit_notes" in package.files
    assert "completion_audit_notes" in package.files
    assert "experiment_baseline_comparison" in package.files


def test_visual_audit_reports_png_integrity_and_dimensions(tmp_path: Path) -> None:
    source = tmp_path / "figures"
    source.mkdir()
    Image.new("RGB", (120, 80), color="white").save(source / "case_a_visualization.png")
    Image.new("RGB", (100, 60), color="black").save(source / "case_a_temporal_visualization.png")

    report = audit_visualization_folder(source)
    output_dir = tmp_path / "visual_audit"
    write_visual_audit_outputs(output_dir, report)

    assert report.total_png == 2
    assert report.valid_png == 2
    assert report.nonblank_png == 2
    assert report.min_width == 100
    assert report.min_height == 60
    assert (output_dir / "visual_audit_report.json").exists()
    assert (output_dir / "visual_audit_matrix.csv").exists()
    assert "Valid PNG: 2/2" in (output_dir / "visual_audit_summary.md").read_text(encoding="utf-8")


def test_publication_render_audit_checks_canvas_and_dpi(tmp_path: Path) -> None:
    source = tmp_path / "figures"
    source.mkdir()
    Image.new("RGB", (1800, 1100), color="white").save(source / "ready.png", dpi=(300, 300))
    Image.new("RGB", (1200, 700), color="white").save(source / "low_resolution.png", dpi=(96, 96))

    report = audit_publication_render_folder(source)
    output = tmp_path / "publication_audit"
    write_publication_render_outputs(output, report)

    assert report.total_images == 2
    assert report.publication_ready_images == 1
    assert report.pass_rate == 0.5
    assert report.items[0].dpi_passed is False or report.items[1].dpi_passed is False
    assert (output / "publication_render_audit.json").exists()
    assert (output / "publication_render_audit.csv").exists()
    assert (output / "publication_render_audit.md").exists()


def test_module_contribution_summary_reads_case_artifacts(tmp_path: Path) -> None:
    benchmark_dir = tmp_path / "benchmark"
    case_dir = benchmark_dir / "cases" / "case_a"
    case_dir.mkdir(parents=True)
    (benchmark_dir / "benchmark_report.json").write_text(
        json.dumps(
            {
                "total_cases": 1,
                "passed_cases": 1,
                "cases": [
                    {
                        "case_id": "case_a",
                        "passed": True,
                        "metrics": {
                            "expected_road_type": "t_intersection",
                            "selected_road_type": "t_intersection",
                            "map_constraint_pass": True,
                            "risk": {"passed": True},
                            "validation_passed": True,
                        },
                        "output_dir": str(case_dir),
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    (case_dir / "interaction_graph.json").write_text(
        json.dumps({"edges": [{"priority": "dangerous"}, {"priority": "background"}]}),
        encoding="utf-8",
    )
    (case_dir / "scene_fragments.json").write_text(
        json.dumps({"fragments": [{"fragment_type": "dangerous"}, {"fragment_type": "background"}]}),
        encoding="utf-8",
    )
    (case_dir / "resource_allocation_report.json").write_text(
        json.dumps({"passed": True, "reserved_regions": [{"owner": "frag_core_1"}]}),
        encoding="utf-8",
    )
    (case_dir / "validation_report.json").write_text(
        json.dumps({"passed": True, "risk": {"passed": True}}),
        encoding="utf-8",
    )

    report = summarize_module_contributions(benchmark_dir / "benchmark_report.json")
    output_dir = tmp_path / "module_contribution"
    write_module_contribution_outputs(output_dir, report)

    by_module = {item.module_name: item for item in report.modules}
    assert by_module["Map-RAG and map constraints"].evidence_cases == 1
    assert by_module["InteractionGraph"].evidence_cases == 1
    assert by_module["SceneFragment composition"].evidence_cases == 1
    assert by_module["ResourceAllocator"].evidence_cases == 1
    assert by_module["Timing and risk validation"].evidence_cases == 1
    assert (output_dir / "module_contribution_report.json").exists()
    assert (output_dir / "module_contribution_matrix.csv").exists()
    assert "InteractionGraph" in (output_dir / "module_contribution_summary.md").read_text(encoding="utf-8")


def test_module_sensitivity_ablation_marks_missing_core_modules_as_failures(tmp_path: Path) -> None:
    benchmark_dir = tmp_path / "benchmark"
    case_dir = benchmark_dir / "cases" / "case_a"
    case_dir.mkdir(parents=True)
    _write_minimal_benchmark_report(
        benchmark_dir / "benchmark_report.json",
        run_id="sensitivity_run",
        cases=[
            {
                **_minimal_case("case_a", passed=True),
                "metrics": {
                    "expected_road_type": "t_intersection",
                    "selected_road_type": "t_intersection",
                    "risk": {"passed": True},
                    "validation_passed": True,
                },
                "output_dir": str(case_dir),
            }
        ],
    )
    (case_dir / "pipeline_report.json").write_text("{}", encoding="utf-8")
    (case_dir / "visualization.png").write_bytes(b"png")
    (case_dir / "temporal_visualization.png").write_bytes(b"png")
    (case_dir / "interaction_graph.json").write_text(
        json.dumps({"edges": [{"priority": "dangerous"}, {"priority": "background"}]}),
        encoding="utf-8",
    )
    (case_dir / "scene_fragments.json").write_text(
        json.dumps({"fragments": [{"fragment_type": "dangerous"}, {"fragment_type": "background"}]}),
        encoding="utf-8",
    )
    (case_dir / "resource_allocation_report.json").write_text(
        json.dumps({"passed": True, "reserved_regions": [{"owner": "frag_core_1"}]}),
        encoding="utf-8",
    )
    (case_dir / "validation_report.json").write_text(
        json.dumps({"passed": True, "risk": {"passed": True}}),
        encoding="utf-8",
    )

    report = summarize_module_sensitivity(benchmark_dir / "benchmark_report.json")
    output_dir = tmp_path / "module_sensitivity"
    write_module_sensitivity_outputs(output_dir, report)

    by_variant = {item.variant_name: item for item in report.variants}
    assert by_variant["baseline_full_pipeline"].accepted_cases == 1
    assert by_variant["without_interaction_graph"].accepted_cases == 0
    assert by_variant["without_resource_allocator"].accepted_cases == 0
    assert by_variant["without_timing_and_risk_validation"].accepted_cases == 0
    assert (output_dir / "module_sensitivity_report.json").exists()
    assert (output_dir / "module_sensitivity_matrix.csv").exists()
    assert "without_interaction_graph" in (output_dir / "module_sensitivity_summary.md").read_text(encoding="utf-8")


def test_failure_analysis_collects_failed_cases_and_evidence(tmp_path: Path) -> None:
    benchmark_dir = tmp_path / "benchmark"
    case_dir = benchmark_dir / "cases" / "case_failed"
    scenario_dir = case_dir / "scenario"
    scenario_dir.mkdir(parents=True)
    _write_minimal_benchmark_report(
        benchmark_dir / "benchmark_report.json",
        run_id="failure_run",
        cases=[
            {
                **_minimal_case("case_failed", passed=False, status="failed_map_constraint"),
                "failure_reasons": ["map constraint mismatch: expected 150/150/60"],
                "metrics": {"expected_road_type": "t_intersection", "selected_road_type": "t_intersection"},
                "output_dir": str(case_dir),
            }
        ],
    )
    (case_dir / "pipeline_report.json").write_text(
        json.dumps({"request": "need asymmetric Y intersection"}),
        encoding="utf-8",
    )
    (case_dir / "map_retrieval_report.json").write_text("{}", encoding="utf-8")
    (scenario_dir / "validation_report.json").write_text("{}", encoding="utf-8")
    (scenario_dir / "visualization.png").write_bytes(b"png")

    report = collect_failure_analysis([benchmark_dir / "benchmark_report.json"])
    output_dir = tmp_path / "failure_analysis"
    write_failure_analysis_outputs(output_dir, report)

    assert report.total_failures == 1
    record = report.failures[0]
    assert record.failure_category == "map_constraint_error"
    assert record.original_request == "need asymmetric Y intersection"
    assert "pipeline_report.json" in record.evidence_files
    assert "temporal_visualization.png" in record.missing_evidence
    assert (output_dir / "failure_analysis_report.json").exists()
    assert (output_dir / "failure_analysis_matrix.csv").exists()
    assert (output_dir / "cases" / record.record_id / "evidence_manifest.json").exists()
    assert "map_constraint_error" in (output_dir / "failure_analysis_summary.md").read_text(encoding="utf-8")


def test_failure_analysis_categorizes_selected_road_type_mismatch(tmp_path: Path) -> None:
    benchmark_dir = tmp_path / "benchmark"
    case_dir = benchmark_dir / "cases" / "case_wrong_map"
    case_dir.mkdir(parents=True)
    _write_minimal_benchmark_report(
        benchmark_dir / "benchmark_report.json",
        run_id="failure_run",
        cases=[
            {
                **_minimal_case("case_wrong_map", passed=False, status="failed_map_retrieval"),
                "failure_reasons": ["selected road_type 't_intersection' != expected 'curve_road'"],
                "output_dir": str(case_dir),
            }
        ],
    )

    report = collect_failure_analysis([benchmark_dir / "benchmark_report.json"])

    assert report.failures[0].failure_category == "map_constraint_error"


def test_figure_catalog_selects_figures_and_writes_contact_sheet(tmp_path: Path) -> None:
    source = tmp_path / "sample_visualizations"
    source.mkdir()
    Image.new("RGB", (120, 80), color="white").save(source / "case_a_visualization.png")
    Image.new("RGB", (120, 80), color="gray").save(source / "case_a_temporal_visualization.png")

    report = build_figure_catalog(
        source,
        selected_files=["case_a_visualization.png", "case_a_temporal_visualization.png"],
    )
    output_dir = tmp_path / "figure_catalog"
    write_figure_catalog_outputs(output_dir, report)

    assert report.total_selected == 2
    assert all(item.available for item in report.items)
    assert (output_dir / "figure_catalog_report.json").exists()
    assert (output_dir / "figure_catalog_matrix.csv").exists()
    assert (output_dir / "figure_catalog_summary.md").exists()
    assert (output_dir / "selected_figures" / "01_case_a_visualization.png").exists()
    assert (output_dir / "contact_sheet.png").exists()


def test_paper_charts_builds_core_experiment_charts(tmp_path: Path) -> None:
    tables = tmp_path / "tables"
    tables.mkdir()
    (tables / "main_benchmark_table.csv").write_text(
        "case_id,terrain,scenario_name,status,passed\n"
        "case_a,t_intersection,a,passed,True\n"
        "case_b,t_intersection,b,failed,False\n"
        "case_c,roundabout,c,passed,True\n",
        encoding="utf-8",
    )
    (tables / "background_metrics_table.csv").write_text(
        "case_id,terrain,scenario_name,background_actor_count,background_route_behaviors\n"
        "case_a,t_intersection,a,2,left_turn;straight\n"
        "case_c,roundabout,c,3,roundabout_enter;roundabout_exit;roundabout_circulate\n",
        encoding="utf-8",
    )
    ablation = tmp_path / "ablation_matrix.csv"
    ablation.write_text(
        "variant,passed_rate\nwithout_fix,0.5\nours_full,1.0\n",
        encoding="utf-8",
    )
    failure = tmp_path / "failure_analysis_matrix.csv"
    failure.write_text(
        "record_id,failure_category\nfail_a,map_constraint_error\nfail_b,map_constraint_error\nfail_c,validation_error\n",
        encoding="utf-8",
    )

    report = build_paper_charts(
        main_benchmark_table=tables / "main_benchmark_table.csv",
        background_metrics_table=tables / "background_metrics_table.csv",
        ablation_matrix=ablation,
        failure_matrix=failure,
    )
    output_dir = tmp_path / "paper_charts"
    write_paper_charts_outputs(output_dir, report)

    assert report.total_charts == 4
    assert {item.chart_name for item in report.charts} == {
        "terrain_success_rate",
        "ablation_pass_rate",
        "failure_category_counts",
        "background_behavior_diversity",
    }
    assert (output_dir / "terrain_success_rate.png").exists()
    assert (output_dir / "paper_charts_report.json").exists()
    assert (output_dir / "paper_charts_matrix.csv").exists()
    assert "failure_category_counts" in (output_dir / "paper_charts_summary.md").read_text(encoding="utf-8")


def test_completion_audit_distinguishes_direct_partial_and_missing_evidence(tmp_path: Path) -> None:
    benchmark = tmp_path / "full"
    experiments = benchmark / "experiments"
    experiments.mkdir(parents=True)
    terrains = [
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
    cases = []
    for index in range(29):
        terrain = terrains[index % len(terrains)]
        cases.append(
            {
                **_minimal_case(f"case_{index}", passed=True),
                "terrain": terrain,
                "scenario_name": f"scenario_{index}",
                "metrics": {
                    "expected_road_type": terrain,
                    "selected_road_type": terrain,
                    "validation_passed": True,
                    "directionality_valid": True,
                    "visualization_ok": True,
                    "temporal_visualization_ok": True,
                    "risk": {"passed": True, "collision": True, "collision_expected": True},
                },
            }
        )
    _write_minimal_benchmark_report(benchmark / "benchmark_report.json", "audit_run", cases)
    for group in ("RQ1_semantic", "RQ2_map", "RQ3_interaction", "RQ4_trajectory", "RQ5_risk", "RQ6_background", "RQ7_visualization"):
        group_dir = experiments / group
        group_dir.mkdir()
        (group_dir / "metrics.json").write_text(
            json.dumps({"group_id": group, "total_cases": 29, "passed_cases": 29, "passed_rate": 1.0}),
            encoding="utf-8",
        )

    ablation = tmp_path / "ablation"
    ablation.mkdir()
    (ablation / "ablation_report.json").write_text(
        json.dumps(
            {
                "variants": [
                    {"name": "without_map_constraint_override", "total_cases": 1, "passed_cases": 0},
                    {"name": "ours_full", "total_cases": 1, "passed_cases": 1},
                ]
            }
        ),
        encoding="utf-8",
    )

    sensitivity = tmp_path / "sensitivity"
    sensitivity.mkdir()
    (sensitivity / "module_sensitivity_report.json").write_text(
        json.dumps(
            {
                "variants": [
                    {"variant_name": "baseline_full_pipeline", "accepted_rate": 1.0},
                    {"variant_name": "without_interaction_graph", "accepted_rate": 0.0},
                ]
            }
        ),
        encoding="utf-8",
    )

    visual = tmp_path / "visual"
    visual.mkdir()
    (visual / "visual_audit_report.json").write_text(
        json.dumps({"total_png": 2, "valid_png": 2, "nonblank_png": 2}),
        encoding="utf-8",
    )

    report = audit_experiment_completion(
        benchmark_root=benchmark,
        ablation_root=ablation,
        module_sensitivity_root=sensitivity,
        visual_audit_root=visual,
    )
    output_dir = tmp_path / "completion"
    write_experiment_completion_outputs(output_dir, report)

    by_id = {item.requirement_id: item for item in report.requirements}
    assert by_id["benchmark.full_matrix"].status == "complete"
    assert by_id["ablation.map_constraints"].status == "complete"
    assert by_id["ablation.strict_module_disable_runs"].status == "partial"
    assert by_id["rq1.human_labeled_field_accuracy"].status == "missing"
    assert by_id["rq7.png_integrity"].status == "complete"
    assert by_id["rq7.human_readability_audit"].status == "missing"
    assert report.overall_status == "incomplete"
    assert (output_dir / "experiment_completion_report.json").exists()
    assert (output_dir / "experiment_completion_matrix.csv").exists()
    assert "Strict module disable-run ablation" in (
        output_dir / "experiment_completion_summary.md"
    ).read_text(encoding="utf-8")


def test_completion_audit_requires_executed_primitives_and_accepts_timing_semantics(tmp_path: Path) -> None:
    benchmark = tmp_path / "full"
    _write_minimal_benchmark_report(
        benchmark / "benchmark_report.json",
        "audit_execution_strength",
        [_minimal_case("case", passed=True)],
    )
    primitive = tmp_path / "primitive"
    primitive.mkdir()
    (primitive / "primitive_coverage_report.json").write_text(
        json.dumps(
            {
                "covered_primitives": list(TARGET_PRIMITIVES),
                "execution_confirmed_primitives": list(TARGET_PRIMITIVES[:-1]),
                "declared_only_primitives": [TARGET_PRIMITIVES[-1]],
            }
        ),
        encoding="utf-8",
    )
    timing = tmp_path / "timing"
    timing.mkdir()
    (timing / "timing_semantics_report.json").write_text(
        json.dumps(
            {
                "analyzed_cases": 3,
                "arrival_order_accuracy": 1.0,
                "risk_phase_accuracy": 1.0,
                "overall_pass_rate": 1.0,
            }
        ),
        encoding="utf-8",
    )

    report = audit_experiment_completion(
        benchmark_root=benchmark,
        primitive_coverage_root=primitive,
        timing_analysis_root=timing,
    )
    by_id = {item.requirement_id: item for item in report.requirements}

    assert by_id["rq4.primitive_level_coverage"].status == "partial"
    assert by_id["rq5.arrival_order_and_phase_accuracy"].status == "complete"


def test_map_generation_experiment_starts_empty_and_records_successful_fallback(tmp_path: Path) -> None:
    calls: list[dict] = []

    def fake_pipeline_runner(**kwargs) -> PipelineResult:
        calls.append(kwargs)
        maps_root = Path(kwargs["maps_root"])
        generated_dir = maps_root / "t_intersection" / "generated_t_intersection_001"
        generated_dir.mkdir(parents=True)
        map_info = generated_dir / "map_info.json"
        map_info.write_text(
            json.dumps({"map_id": "generated_t_intersection_001", "road_type": "t_intersection"}),
            encoding="utf-8",
        )
        output = Path(kwargs["output_root"]) / kwargs["scenario_id"]
        output.mkdir(parents=True)
        retrieval = output / "map_retrieval_report.json"
        retrieval.write_text(json.dumps({"results": [{"map_id": "generated_t_intersection_001"}]}), encoding="utf-8")
        return PipelineResult(
            request=kwargs["request"],
            scenario_id=kwargs["scenario_id"],
            status="ok",
            output_dir=str(output),
            query_source="rules",
            selected_map={
                "map_id": "generated_t_intersection_001",
                "road_type": "t_intersection",
                "map_info_path": str(map_info),
            },
            retrieval={"results": [{"map_id": "generated_t_intersection_001"}]},
            generation={"trajectory_path": str(output / "scenario" / "trajectory.json")},
        )

    report = run_map_generation_fallback_experiment(
        output_dir=tmp_path / "map_generation",
        probes=[
            MapGenerationProbe(
                case_id="custom_y",
                request="Generate a 150/150/60 asymmetric Y intersection.",
                expected_road_type="t_intersection",
                map_constraints={"road_type": "t_intersection", "t_angles_deg": [0, 150, 300]},
            )
        ],
        pipeline_runner=fake_pipeline_runner,
    )
    write_map_generation_experiment_outputs(tmp_path / "map_generation", report)

    assert calls[0]["generate_missing_maps"] is True
    assert report.total_cases == 1
    assert report.triggered_cases == 1
    assert report.successful_fallback_cases == 1
    assert report.cases[0].initial_map_count == 0
    assert report.cases[0].final_map_count == 1
    assert report.cases[0].passed is True
    assert (tmp_path / "map_generation" / "map_generation_report.json").exists()
    assert (tmp_path / "map_generation" / "map_generation_matrix.csv").exists()
    assert "1/1" in (tmp_path / "map_generation" / "map_generation_summary.md").read_text(encoding="utf-8")


def test_background_scaling_experiment_compares_matched_density_levels(tmp_path: Path) -> None:
    def fake_pipeline_runner(**kwargs) -> PipelineResult:
        background_count = int(kwargs["scenario_id"].rsplit("_", 1)[-1])
        output = Path(kwargs["output_root"]) / kwargs["scenario_id"]
        output.mkdir(parents=True)
        actor_path = output / "actor_role_plan.json"
        resource_path = output / "resource_allocation_report.json"
        validation_path = output / "validation_report.json"
        actor_path.write_text(
            json.dumps({"background_actor_ids": [f"bg_{index}" for index in range(background_count)]}),
            encoding="utf-8",
        )
        resource_path.write_text(json.dumps({"passed": True, "conflicts": []}), encoding="utf-8")
        validation_path.write_text(
            json.dumps(
                {
                    "passed": True,
                    "risk": {
                        "passed": True,
                        "min_distance": 1.1 + 0.01 * background_count,
                        "actual_min_ttc": 1.2,
                        "collision": False,
                        "collision_expected": False,
                    },
                }
            ),
            encoding="utf-8",
        )
        return PipelineResult(
            request=kwargs["request"],
            scenario_id=kwargs["scenario_id"],
            status="ok",
            output_dir=str(output),
            query_source="rules",
            selected_map={"map_id": "fixed_map", "road_type": "multi_lane_straight"},
            generation={
                "actor_role_plan_path": str(actor_path),
                "resource_allocation_report_path": str(resource_path),
                "validation_report_path": str(validation_path),
                "trajectory_path": str(output / "trajectory.json"),
            },
        )

    probes = [
        BackgroundDensityProbe(
            background_count=count,
            request=f"Lane-change close interaction with {count} safe background vehicles.",
        )
        for count in (0, 2, 4, 6)
    ]
    report = run_background_scaling_experiment(
        output_dir=tmp_path / "background_scaling",
        probes=probes,
        expected_road_type="multi_lane_straight",
        pipeline_runner=fake_pipeline_runner,
    )
    write_background_scaling_outputs(tmp_path / "background_scaling", report)

    assert report.density_levels == [0, 2, 4, 6]
    assert report.total_cases == 4
    assert report.passed_cases == 4
    assert report.core_risk_preserved_cases == 4
    assert report.same_map_all_cases is True
    assert all(item.requested_background_count == item.actual_background_count for item in report.cases)
    assert (tmp_path / "background_scaling" / "background_scaling_report.json").exists()
    assert (tmp_path / "background_scaling" / "background_scaling_matrix.csv").exists()
    assert "0 / 2 / 4 / 6" in (
        tmp_path / "background_scaling" / "background_scaling_summary.md"
    ).read_text(encoding="utf-8")


def test_metadata_rejection_experiment_blocks_non_executable_skill(tmp_path: Path) -> None:
    report = run_metadata_rejection_experiment()
    write_metadata_rejection_outputs(tmp_path / "metadata_rejection", report)

    by_case = {item.case_id: item for item in report.cases}
    assert report.total_cases == 2
    assert report.rejected_cases == 1
    assert report.correct_decisions == 2
    assert by_case["metadata_only_probe"].selected_status == "metadata_only"
    assert by_case["metadata_only_probe"].retrieval_executable is False
    assert by_case["metadata_only_probe"].fragment_count == 0
    assert by_case["executable_probe"].retrieval_executable is True
    assert by_case["executable_probe"].fragment_count == 1
    assert (tmp_path / "metadata_rejection" / "metadata_rejection_report.json").exists()
    assert (tmp_path / "metadata_rejection" / "metadata_rejection_matrix.csv").exists()


def test_primitive_coverage_aggregates_direct_case_evidence(tmp_path: Path) -> None:
    benchmark = tmp_path / "benchmark"
    case_dir = benchmark / "cases" / "case_all_primitives"
    scenario = case_dir / "scenario"
    scenario.mkdir(parents=True)
    _write_minimal_benchmark_report(
        benchmark / "benchmark_report.json",
        "primitive_run",
        [
            {
                **_minimal_case("case_all_primitives", passed=True),
                "metrics": {"validation_passed": True, "directionality_valid": True},
                "output_dir": str(case_dir),
            }
        ],
    )
    (scenario / "primitive_composition_plan.json").write_text(
        json.dumps(
            {
                "required_primitives": list(TARGET_PRIMITIVES),
                "actors": [
                    {
                        "actor_id": f"actor_{index}",
                        "primitive_sequence": [{"primitive": primitive}],
                    }
                    for index, primitive in enumerate(TARGET_PRIMITIVES)
                ],
                "background_actors": [],
            }
        ),
        encoding="utf-8",
    )
    (scenario / "validation_report.json").write_text(
        json.dumps(
            {
                "passed": True,
                "geometry": {
                    "passed": True,
                    "lane_constraint_pass": True,
                    "max_curvature": 0.1,
                    "max_lateral_acc": 1.2,
                    "max_heading_delta": 0.02,
                },
            }
        ),
        encoding="utf-8",
    )

    report = analyze_primitive_coverage(benchmark / "benchmark_report.json")
    write_primitive_coverage_outputs(tmp_path / "primitive_coverage", report)

    assert len(report.covered_primitives) == len(TARGET_PRIMITIVES)
    assert report.missing_primitives == []
    assert report.coverage_rate == 1.0
    assert all(item.validated_case_count == 1 for item in report.primitives)
    assert (tmp_path / "primitive_coverage" / "primitive_coverage_report.json").exists()
    assert (tmp_path / "primitive_coverage" / "primitive_coverage_matrix.csv").exists()


def test_timing_semantics_measures_arrival_order_and_risk_phase(tmp_path: Path) -> None:
    benchmark = tmp_path / "benchmark"
    case_dir = benchmark / "cases" / "cut_in_case"
    scenario = case_dir / "scenario"
    scenario.mkdir(parents=True)
    _write_minimal_benchmark_report(
        benchmark / "benchmark_report.json",
        "timing_run",
        [
            {
                **_minimal_case("cut_in_case", passed=True),
                "metrics": {"validation_passed": True, "directionality_valid": True},
                "output_dir": str(case_dir),
            }
        ],
    )
    (scenario / "primitive_composer_report.json").write_text(
        json.dumps({"conflict_point": [10.0, 0.0]}),
        encoding="utf-8",
    )
    (scenario / "interaction_timing_policy.json").write_text(
        json.dumps(
            {
                "interaction_type": "cut_in_risk",
                "reference_actor_id": "ego",
                "risk_actor_id": "npc_attack",
                "arrival_order": "risk_before_reference",
                "delta_t": -0.5,
                "delta_t_range": [-0.8, -0.2],
            }
        ),
        encoding="utf-8",
    )
    (scenario / "trajectory.json").write_text(
        json.dumps(
            {
                "actors": [
                    {
                        "actor_id": "ego",
                        "trajectory": [
                            {"t": 0.0, "x": 0.0, "y": 0.0},
                            {"t": 2.0, "x": 10.0, "y": 0.0},
                            {"t": 4.0, "x": 20.0, "y": 0.0},
                        ],
                    },
                    {
                        "actor_id": "npc_attack",
                        "trajectory": [
                            {"t": 0.0, "x": 0.0, "y": 3.0},
                            {"t": 1.5, "x": 10.0, "y": 0.2},
                            {"t": 3.5, "x": 20.0, "y": 0.0},
                        ],
                    },
                ]
            }
        ),
        encoding="utf-8",
    )
    (scenario / "XYPath.json").write_text(
        json.dumps(
            {
                "actors": [
                    {
                        "actor_id": "ego",
                        "points": [
                            {"x": 0.0, "y": 0.0, "phase": "route_follow"},
                            {"x": 10.0, "y": 0.0, "phase": "route_follow"},
                            {"x": 20.0, "y": 0.0, "phase": "route_follow"},
                        ],
                    },
                    {
                        "actor_id": "npc_attack",
                        "points": [
                            {"x": 0.0, "y": 3.0, "phase": "fast_approach_before_cut_in"},
                            {"x": 10.0, "y": 0.2, "phase": "cut_in"},
                            {"x": 20.0, "y": 0.0, "phase": "post_cut_in"},
                        ],
                    },
                ]
            }
        ),
        encoding="utf-8",
    )

    report = analyze_timing_semantics(benchmark / "benchmark_report.json")
    write_timing_semantics_outputs(tmp_path / "timing_semantics", report)

    assert report.analyzed_cases == 1
    assert report.arrival_order_passed_cases == 1
    assert report.risk_phase_passed_cases == 1
    assert report.cases[0].actual_delta_t == -0.5
    assert report.cases[0].risk_phase == "cut_in"
    assert report.cases[0].passed is True
    assert (tmp_path / "timing_semantics" / "timing_semantics_report.json").exists()
    assert (tmp_path / "timing_semantics" / "timing_semantics_matrix.csv").exists()


def test_timing_semantics_accepts_connector_phase_as_primitive_phase() -> None:
    assert _phase_matches("turn_left_connector", ("turn_left",)) is True
    assert _phase_matches("merge_connector", ("merge",)) is True
    assert _phase_matches("route_follow", ("turn_left",)) is False


def test_timing_semantics_uses_half_step_quantization_tolerance() -> None:
    assert _arrival_order_passed("risk_before_reference", 0.023, [-1.0, 0.0], tolerance=0.05)
    assert not _arrival_order_passed("risk_before_reference", 0.08, [-1.0, 0.0], tolerance=0.05)


def test_semantic_accuracy_scores_author_curated_case_fields(tmp_path: Path) -> None:
    benchmark = tmp_path / "benchmark"
    case_dir = benchmark / "cases" / "semantic_case"
    case_dir.mkdir(parents=True)
    _write_minimal_benchmark_report(
        benchmark / "benchmark_report.json",
        "semantic_accuracy",
        [
            {
                **_minimal_case("semantic_case", passed=True),
                "metrics": {
                    "selected_road_type": "t_intersection",
                    "map_constraint_pass": True,
                    "directionality_valid": True,
                    "background_actor_count": 2,
                    "background_route_behaviors": ["straight", "turn_right"],
                    "risk": {"collision_expected": True},
                    "conflict_point": [1.0, 2.0],
                },
                "output_dir": str(case_dir),
            }
        ],
    )
    (case_dir / "actor_role_plan.json").write_text(
        json.dumps({"vehicle_count": 4, "background_actor_ids": ["bg_1", "bg_2"]}),
        encoding="utf-8",
    )
    labels = [
        {
            "case_id": "semantic_case",
            "expected_road_type": "t_intersection",
            "expected_vehicle_count": 4,
            "collision_expected": True,
            "requires_conflict_point": True,
            "requires_directionality": True,
            "min_background_actors": 2,
            "min_background_route_behaviors": 2,
            "expected_map_constraints": {"t_angles_deg": [0, 90, 180]},
        }
    ]

    report = evaluate_semantic_accuracy(benchmark / "benchmark_report.json", labels)
    write_semantic_accuracy_outputs(tmp_path / "semantic_accuracy", report)

    assert report.labeled_cases == 1
    assert report.total_field_labels == 8
    assert report.correct_field_labels == 8
    assert report.overall_field_accuracy == 1.0
    assert all(item.accuracy == 1.0 for item in report.fields)
    assert (tmp_path / "semantic_accuracy" / "semantic_accuracy_report.json").exists()
    assert (tmp_path / "semantic_accuracy" / "semantic_accuracy_matrix.csv").exists()


def test_baseline_comparison_emits_b0_to_b4_and_full_method(tmp_path: Path) -> None:
    benchmark = tmp_path / "benchmark"
    _write_minimal_benchmark_report(
        benchmark / "benchmark_report.json",
        "baseline_fixture",
        [
            {
                **_minimal_case("fixture_case", passed=True),
                "scenario_name": "cut_in_risk",
                "metrics": {
                    "selected_road_type": "multi_lane_straight",
                    "validation_passed": True,
                    "directionality_valid": True,
                    "risk": {"passed": True, "collision": False, "collision_expected": False},
                },
                "output_dir": str(benchmark / "cases" / "fixture_case"),
            }
        ],
    )
    labels = [
        {
            "case_id": "fixture_case",
            "scenario_name": "cut_in_risk",
            "expected_road_type": "multi_lane_straight",
            "collision_expected": False,
        }
    ]

    report = run_baseline_comparison(
        benchmark / "benchmark_report.json",
        labels=labels,
        maps_root=tmp_path / "maps",
        output_dir=tmp_path / "baseline_work",
    )
    write_baseline_comparison_outputs(tmp_path / "baseline", report)

    assert report.baseline_count == 5
    assert {variant.variant_id for variant in report.variants} == {
        "B0_random_map_random_route",
        "B1_direct_plan_no_interaction_graph",
        "B2_scenario_specific_skill",
        "B3_no_timing_alignment",
        "B4_no_resource_allocator",
        "ours_full",
    }
    assert next(item for item in report.variants if item.variant_id == "ours_full").passed_cases == 1
    assert (tmp_path / "baseline" / "baseline_comparison_report.json").exists()
    assert (tmp_path / "baseline" / "baseline_comparison_matrix.csv").exists()


def test_strict_module_ablation_is_derived_from_actual_replays(tmp_path: Path) -> None:
    baseline_payload = {
        "source_report": "full.json",
        "baseline_count": 5,
        "variants": [
            {
                "variant_id": variant_id,
                "description": variant_id,
                "total_cases": 10,
                "passed_cases": passed,
                "passed_rate": passed / 10,
                "execution_mode": mode,
                "cases": [],
            }
            for variant_id, passed, mode in [
                ("B0_random_map_random_route", 2, "actual_generation_rerun"),
                ("B1_direct_plan_no_interaction_graph", 3, "actual_direct_planner_rerun"),
                ("B2_scenario_specific_skill", 4, "coverage_constrained_upper_bound"),
                ("B3_no_timing_alignment", 5, "actual_timing_replay"),
                ("B4_no_resource_allocator", 6, "actual_resource_replay"),
                ("ours_full", 10, "authoritative_rerun"),
            ]
        ],
    }
    baseline_dir = tmp_path / "baseline"
    baseline_dir.mkdir()
    (baseline_dir / "baseline_comparison_report.json").write_text(
        json.dumps(baseline_payload), encoding="utf-8"
    )
    no_refinement_dir = tmp_path / "no_refinement"
    no_refinement_dir.mkdir()
    _write_minimal_benchmark_report(
        no_refinement_dir / "benchmark_report.json",
        "no_refinement",
        [_minimal_case("case", passed=False, status="failed_validation")],
    )

    report = build_strict_module_ablation(baseline_dir, no_refinement_dir)
    write_strict_module_ablation_outputs(tmp_path / "strict", report)

    assert report.rerun_variants == 5
    assert {item.module for item in report.variants} == {
        "map_rag",
        "interaction_graph_and_scene_fragment",
        "timing_alignment",
        "resource_allocator",
        "interaction_refinement",
    }
    assert all(item.direct_execution_evidence for item in report.variants)
    assert (tmp_path / "strict" / "strict_module_ablation_report.json").exists()


def test_live_llm_statistics_aggregate_repeated_pipeline_reports(tmp_path: Path) -> None:
    roots = []
    for index, status in enumerate(("ok", "unsupported_scenario"), start=1):
        root = tmp_path / f"live_run_{index}" / "case"
        root.mkdir(parents=True)
        (root / "pipeline_report.json").write_text(
            json.dumps(
                {
                    "scenario_id": "shared_prompt_case",
                    "status": status,
                    "query_source": "langchain" if index == 1 else "rules_fallback",
                    "map_aware_expansion_source": "langchain",
                    "llm_trace": [
                        {"stage": "scenario_expansion", "source": "langchain", "elapsed_s": 1.5},
                        {"stage": "scenario_query", "source": "langchain", "elapsed_s": 2.0},
                    ],
                    "errors": [] if status == "ok" else ["planner unsupported"],
                }
            ),
            encoding="utf-8",
        )
        roots.append(root.parent)

    report = collect_live_llm_statistics(roots)
    write_live_llm_statistics_outputs(tmp_path / "live_stats", report)

    assert report.total_trials == 2
    assert report.successful_trials == 1
    assert report.success_rate == 0.5
    assert report.total_llm_stages == 4
    assert report.fallback_trials == 1
    assert report.repeated_prompt_groups == 1
    assert (tmp_path / "live_stats" / "live_llm_statistics.json").exists()
    assert (tmp_path / "live_stats" / "live_llm_trials.csv").exists()


def test_visual_readability_report_requires_explicit_author_confirmation(tmp_path: Path) -> None:
    ratings = [
        VisualReadabilityRating(
            image_path="case_visualization.png",
            terrain="t_intersection",
            view_type="trajectory",
            lane_direction=4,
            road_boundary=5,
            actor_color=5,
            temporal_readability=4,
            risk_annotation=4,
            clutter_control=4,
            semantic_plausibility=5,
            notes="junction outline is continuous",
        )
    ]

    report = build_visual_readability_report(
        ratings,
        reviewer="assistant_pre_audit",
        author_confirmed=False,
    )
    write_visual_readability_outputs(tmp_path / "visual_readability", report)

    assert report.rated_images == 1
    assert report.author_confirmed is False
    assert report.mean_score >= 4.0
    assert (tmp_path / "visual_readability" / "human_visual_audit_report.json").exists()
    assert (tmp_path / "visual_readability" / "visual_readability_matrix.csv").exists()

    benchmark = tmp_path / "benchmark"
    _write_minimal_benchmark_report(
        benchmark / "benchmark_report.json",
        "visual_confirmation",
        [_minimal_case("case", passed=True)],
    )
    completion = audit_experiment_completion(
        benchmark_root=benchmark,
        human_visual_audit_root=tmp_path / "visual_readability",
    )
    requirement = next(
        item for item in completion.requirements if item.requirement_id == "rq7.human_readability_audit"
    )
    assert requirement.status == "partial"


def test_final_paper_charts_cover_new_experiment_results(tmp_path: Path) -> None:
    inputs = tmp_path / "inputs"
    inputs.mkdir()
    (inputs / "baseline.json").write_text(
        json.dumps(
            {
                "variants": [
                    {"variant_id": "B3_no_timing_alignment", "passed_rate": 0.2},
                    {"variant_id": "ours_full", "passed_rate": 1.0},
                ]
            }
        ),
        encoding="utf-8",
    )
    (inputs / "semantic.json").write_text(
        json.dumps({"fields": [{"field": "road_type", "accuracy": 1.0}]}), encoding="utf-8"
    )
    (inputs / "timing.json").write_text(
        json.dumps(
            {
                "arrival_order_accuracy": 1.0,
                "arrival_window_accuracy": 1.0,
                "risk_phase_accuracy": 1.0,
                "overall_pass_rate": 1.0,
            }
        ),
        encoding="utf-8",
    )
    (inputs / "primitive.json").write_text(
        json.dumps(
            {
                "primitives": [
                    {"primitive": "lane_keep", "validation_rate": 1.0, "executed_case_count": 2}
                ]
            }
        ),
        encoding="utf-8",
    )
    (inputs / "background.json").write_text(
        json.dumps(
            {
                "cases": [
                    {
                        "requested_background_count": 0,
                        "min_distance": 1.4,
                        "actual_min_ttc": 0.9,
                    }
                ]
            }
        ),
        encoding="utf-8",
    )

    report = build_final_paper_charts(
        baseline_report=inputs / "baseline.json",
        semantic_report=inputs / "semantic.json",
        timing_report=inputs / "timing.json",
        primitive_report=inputs / "primitive.json",
        background_report=inputs / "background.json",
    )
    write_final_paper_charts_outputs(tmp_path / "charts", report)

    assert report.total_charts == 5
    assert (tmp_path / "charts" / "baseline_comparison.png").exists()
    assert (tmp_path / "charts" / "semantic_field_accuracy.png").exists()
    assert (tmp_path / "charts" / "final_paper_charts_report.json").exists()


def test_paper_chart_metric_values_keep_decimal_precision() -> None:
    assert _format_chart_value(1.399, "metric value", 1.5) == "1.40"
    assert _format_chart_value(0.241, "pass rate", 1.0) == "24%"


def test_validation_benchmark_cli_parser_supports_modes() -> None:
    args = build_parser().parse_args(["--mode", "full", "--mock-llm", "--keep-going"])

    assert args.mode == "full"
    assert args.mock_llm is True
    assert args.keep_going is True


def _minimal_case(case_id: str, passed: bool, status: str = "passed") -> dict:
    return {
        "case_id": case_id,
        "terrain": "t_intersection",
        "scenario_name": case_id,
        "status": status,
        "passed": passed,
        "failure_reasons": [] if passed else [status],
        "metrics": {"pipeline_status": "ok"},
        "output_dir": f"outputs/{case_id}",
    }


def _write_minimal_benchmark_report(path: Path, run_id: str, cases: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    total = len(cases)
    passed = sum(1 for item in cases if item["passed"])
    status_counts: dict[str, int] = {}
    for item in cases:
        status_counts[item["status"]] = status_counts.get(item["status"], 0) + 1
    payload = {
        "run_id": run_id,
        "total_cases": total,
        "passed_cases": passed,
        "failed_cases": total - passed,
        "passed_rate": round(passed / total, 6) if total else 0.0,
        "status_counts": status_counts,
        "terrain_board": {
            terrain: "PASS" if all(item["passed"] for item in cases if item.get("terrain") == terrain) else "FAIL"
            for terrain in sorted({str(item.get("terrain", "t_intersection")) for item in cases})
        },
        "scenario_board": {item["scenario_name"]: "PASS" if item["passed"] else "FAIL" for item in cases},
        "background_board": {},
        "cases": cases,
    }
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
