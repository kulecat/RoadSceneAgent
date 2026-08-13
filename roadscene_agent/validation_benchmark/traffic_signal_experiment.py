"""Run deterministic traffic-control-aware supplementary experiments."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import platform
import shutil
import sys
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field

from roadscene_agent.llm.schemas import PrimitiveCompositionPlan
from roadscene_agent.map_builder.map_info_builder import MapBuildMetadata, build_map_info
from roadscene_agent.map_builder.sumo_net_parser import parse_sumo_net
from roadscene_agent.road_rag.schemas import MapInfo, RetrievalResult, RetrievalScore, RouteTemplate
from roadscene_agent.semantic_trajectory_generation.composer.primitive_composer import compose_primitive_scenario
from roadscene_agent.semantic_trajectory_generation.export.writer import write_json_data, write_json_model
from roadscene_agent.semantic_trajectory_generation.schemas import AnchorPlan, TimedTrajectory, XYPath
from roadscene_agent.semantic_trajectory_generation.traffic_control.calibration import calibrate_signal_near_miss
from roadscene_agent.semantic_trajectory_generation.traffic_control.controller import apply_signal_control
from roadscene_agent.semantic_trajectory_generation.traffic_control.planner import build_signal_control_plan
from roadscene_agent.semantic_trajectory_generation.traffic_control.schemas import (
    SignalControlPlan,
    SignalEventReport,
    SignalValidationReport,
)
from roadscene_agent.semantic_trajectory_generation.traffic_control.validator import validate_signal_control
from roadscene_agent.semantic_trajectory_generation.visualization.plot import (
    plot_semantic_scenario,
    plot_temporal_scenario,
)
from roadscene_agent.validation_benchmark.traffic_signal_cases import (
    SIGNALIZED_MAP_INFO,
    TrafficSignalExperimentCase,
    traffic_signal_cases,
)


class BaseScenarioBundle(BaseModel):
    master_scenario_id: str
    map_info: MapInfo
    plan: PrimitiveCompositionPlan
    route_bindings: dict[str, RouteTemplate]
    xy_path: XYPath
    anchor_plan: AnchorPlan
    timed: TimedTrajectory
    source_dir: str
    base_validation: dict[str, Any] = Field(default_factory=dict)


class TrafficSignalCaseReport(BaseModel):
    case_id: str
    master_scenario_id: str
    passed: bool
    outcome: str
    output_dir: str
    min_distance: float | None = None
    ttc: float | None = None
    collision: bool | None = None
    pet_s: float | None = None
    red_light_violation_count: int = 0
    chosen_offset_s: float | None = None
    arrival_delta_s: float | None = None
    source_hashes: dict[str, str] = Field(default_factory=dict)
    failures: list[str] = Field(default_factory=list)


class TrafficSignalExperimentReport(BaseModel):
    experiment_id: str = "traffic_signal_v1"
    total_cases: int
    passed_cases: int
    failed_cases: int
    cases: list[TrafficSignalCaseReport]
    environment: dict[str, Any] = Field(default_factory=dict)
    main_benchmark_regression: dict[str, Any] = Field(default_factory=dict)


def run_traffic_signal_experiment(
    output_dir: str | Path,
    cases: list[TrafficSignalExperimentCase] | None = None,
    map_info_path: str | Path | None = None,
    run_regression: bool = False,
    keep_going: bool = False,
) -> TrafficSignalExperimentReport:
    selected_cases = cases or traffic_signal_cases()
    target = Path(output_dir)
    target.mkdir(parents=True, exist_ok=True)
    case_root = target / "cases"
    master_root = target / "masters"
    sample_root = target / "sample_visualizations"
    for directory in (case_root, master_root, sample_root):
        directory.mkdir(parents=True, exist_ok=True)

    source_map_path = Path(map_info_path or selected_cases[0].map_info_path if selected_cases else SIGNALIZED_MAP_INFO)
    map_info = load_signalized_experiment_map(source_map_path)
    write_json_model(map_info, target / "hydrated_signalized_map_info.json")

    masters: dict[str, BaseScenarioBundle] = {}
    case_reports: list[TrafficSignalCaseReport] = []
    counterfactual_hashes: dict[str, str] | None = None
    for case in selected_cases:
        case_dir = case_root / case.case_id
        case_dir.mkdir(parents=True, exist_ok=True)
        try:
            bundle = masters.get(case.master_scenario_id)
            if bundle is None:
                master_name = (
                    "s1_crossing"
                    if case.case_id.startswith("signal_s1")
                    else "s2_s3_left_turn"
                )
                bundle = compose_base_signal_scenario(
                    case,
                    map_info,
                    master_root / master_name,
                )
                masters[case.master_scenario_id] = bundle
            report = _run_case(case, bundle, case_dir)
            if case.case_id.startswith("signal_s2"):
                counterfactual_hashes = report.source_hashes
            elif case.case_id.startswith("signal_s3"):
                if counterfactual_hashes is None or report.source_hashes != counterfactual_hashes:
                    report.passed = False
                    report.failures.append("S2/S3 counterfactual source hashes differ.")
            _write_case_report(case_dir, report)
            _copy_visualizations(case_dir, sample_root, case.case_id)
        except Exception as exc:  # noqa: BLE001 - experiment must retain failed evidence.
            report = TrafficSignalCaseReport(
                case_id=case.case_id,
                master_scenario_id=case.master_scenario_id,
                passed=False,
                outcome=case.targets.outcome,
                output_dir=str(case_dir),
                failures=[str(exc)],
            )
            _write_case_report(case_dir, report)
            if not keep_going:
                case_reports.append(report)
                break
        case_reports.append(report)

    regression = _run_regression(target) if run_regression else {}
    experiment = TrafficSignalExperimentReport(
        total_cases=len(case_reports),
        passed_cases=sum(item.passed for item in case_reports),
        failed_cases=sum(not item.passed for item in case_reports),
        cases=case_reports,
        environment={
            "python": sys.version.split()[0],
            "platform": platform.platform(),
            "command": "python -m roadscene_agent.validation_benchmark.traffic_signal_experiment",
            "live_llm_used": False,
        },
        main_benchmark_regression=regression,
    )
    _write_experiment_outputs(target, experiment)
    return experiment


def load_signalized_experiment_map(path: str | Path) -> MapInfo:
    source = Path(path)
    existing = MapInfo.model_validate_json(source.read_text(encoding="utf-8"))
    if not existing.files.sumo_net:
        raise ValueError(f"Map {existing.map_id!r} does not reference a SUMO network.")
    network = parse_sumo_net(existing.files.sumo_net)
    hydrated = build_map_info(
        network,
        MapBuildMetadata(
            map_id=existing.map_id,
            road_type=existing.road_type,
            description=existing.description,
            tags=existing.tags,
            source_type=existing.source.type,
            source_region=existing.source.region,
            osm_bbox=existing.source.osm_bbox,
            osm_path=existing.files.osm,
            sumo_net_path=existing.files.sumo_net,
            bev_image_path=existing.files.bev_image,
            map_info_path=existing.files.map_info,
        ),
    )
    if not hydrated.topology.get("has_traffic_signals"):
        raise ValueError(f"Map {existing.map_id!r} is not signalized after hydration.")
    if hydrated.topology.get("signalized_junction_ids") != ["center"]:
        raise ValueError("The supplementary experiment requires signalized junction 'center'.")
    return hydrated


def compose_base_signal_scenario(
    case: TrafficSignalExperimentCase,
    map_info: MapInfo,
    output_dir: str | Path,
) -> BaseScenarioBundle:
    retrieval = RetrievalResult(
        map_info=map_info,
        score=RetrievalScore(
            total=1.0,
            topology=1.0,
            tags=1.0,
            semantic=1.0,
            route_feasibility=1.0,
            map_quality=1.0,
        ),
        route_candidates=map_info.route_templates,
        conflict_points=[],
        reasons=["fixed deterministic traffic-control experiment map"],
    )
    result = compose_primitive_scenario(
        scenario_id=case.master_scenario_id,
        output_dir=output_dir,
        map_info=map_info,
        retrieval_result=retrieval,
        plan=case.base_composition_plan,
        dt=0.1,
    )
    source_dir = Path(result.output_dir)
    route_bindings = {
        actor_id: RouteTemplate.model_validate(payload)
        for actor_id, payload in result.composer_report["route_bindings"].items()
    }
    validation_path = Path(result.validation_report_path)
    return BaseScenarioBundle(
        master_scenario_id=case.master_scenario_id,
        map_info=map_info,
        plan=case.base_composition_plan,
        route_bindings=route_bindings,
        xy_path=XYPath.model_validate_json(Path(result.xy_path_path).read_text(encoding="utf-8")),
        anchor_plan=AnchorPlan.model_validate_json(Path(result.anchor_plan_path).read_text(encoding="utf-8")),
        timed=TimedTrajectory.model_validate_json(Path(result.trajectory_path).read_text(encoding="utf-8")),
        source_dir=str(source_dir),
        base_validation=json.loads(validation_path.read_text(encoding="utf-8")),
    )


def _run_case(
    case: TrafficSignalExperimentCase,
    bundle: BaseScenarioBundle,
    case_dir: Path,
) -> TrafficSignalCaseReport:
    plan = build_signal_control_plan(
        scenario_id=case.case_id,
        map_info=bundle.map_info,
        route_bindings=bundle.route_bindings,
        reference_actor_id=case.reference_actor_id,
        risk_actor_id=case.risk_actor_id,
        directives=case.signal_directives,
        targets=case.targets,
        horizon_s=10.0,
    )
    chosen_offset: float | None = None
    arrival_delta: float | None = None
    if case.targets.outcome == "near_miss":
        calibration = calibrate_signal_near_miss(
            timed=bundle.timed,
            plan=plan,
            reference_actor_id=case.reference_actor_id,
            risk_actor_id=case.risk_actor_id,
            offsets=[round(-3.0 + 0.05 * index, 2) for index in range(121)],
        )
        controlled = calibration.timed
        events = calibration.events
        chosen_offset = calibration.chosen_offset_s
        arrival_delta = calibration.arrival_delta_s
    else:
        controlled, events = apply_signal_control(bundle.timed, plan)
    validation = validate_signal_control(
        controlled,
        plan,
        events,
        reference_actor_id=case.reference_actor_id,
        risk_actor_id=case.risk_actor_id,
        map_info=bundle.map_info,
        route_bindings=bundle.route_bindings,
    )
    controlled.scenario_id = case.case_id
    controlled.risk_metrics = {
        **controlled.risk_metrics,
        "min_distance": validation.risk.get("min_distance"),
        "actual_min_ttc": validation.risk.get("ttc"),
        "collision": validation.risk.get("collision"),
        "pet_s": validation.conflict_zone.get("pet_s"),
        "traffic_control_outcome": case.targets.outcome,
        "ttc_definition": "projected TTC at first entry into the 10 m risk range",
    }
    _write_case_artifacts(case_dir, bundle, plan, events, validation, controlled)
    source_hashes = _source_hashes(bundle)
    return TrafficSignalCaseReport(
        case_id=case.case_id,
        master_scenario_id=case.master_scenario_id,
        passed=validation.passed,
        outcome=case.targets.outcome,
        output_dir=str(case_dir),
        min_distance=validation.risk.get("min_distance"),
        ttc=validation.risk.get("ttc"),
        collision=validation.risk.get("collision"),
        pet_s=validation.conflict_zone.get("pet_s"),
        red_light_violation_count=int(validation.signal_compliance.get("red_light_violation_count", 0)),
        chosen_offset_s=chosen_offset,
        arrival_delta_s=arrival_delta,
        source_hashes=source_hashes,
        failures=validation.failures,
    )


def _write_case_artifacts(
    case_dir: Path,
    bundle: BaseScenarioBundle,
    plan: SignalControlPlan,
    events: SignalEventReport,
    validation: SignalValidationReport,
    controlled: TimedTrajectory,
) -> None:
    write_json_model(plan, case_dir / "signal_control_plan.json")
    write_json_model(events, case_dir / "signal_event_report.json")
    write_json_model(validation, case_dir / "signal_validation_report.json")
    write_json_model(controlled, case_dir / "trajectory.json")
    write_json_data(bundle.base_validation, case_dir / "validation_report.json")
    plot_semantic_scenario(
        bundle.map_info,
        bundle.xy_path,
        controlled,
        bundle.anchor_plan,
        case_dir / "visualization.png",
        signal_control_plan=plan,
        signal_event_report=events,
        signal_validation_report=validation,
    )
    plot_temporal_scenario(
        bundle.map_info,
        bundle.xy_path,
        controlled,
        bundle.anchor_plan,
        case_dir / "temporal_visualization.png",
        signal_control_plan=plan,
        signal_event_report=events,
        signal_validation_report=validation,
    )


def _source_hashes(bundle: BaseScenarioBundle) -> dict[str, str]:
    return {
        "map_info": _hash_payload(bundle.map_info.model_dump(mode="json")),
        "base_composition_plan": _hash_payload(bundle.plan.model_dump(mode="json")),
        "base_xy_path": _hash_payload(bundle.xy_path.model_dump(mode="json")),
        "route_bindings": _hash_payload(
            {key: value.model_dump(mode="json") for key, value in sorted(bundle.route_bindings.items())}
        ),
        "base_timed_trajectory": _hash_payload(bundle.timed.model_dump(mode="json")),
    }


def _hash_payload(payload: Any) -> str:
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _write_case_report(case_dir: Path, report: TrafficSignalCaseReport) -> None:
    write_json_model(report, case_dir / "case_report.json")


def _copy_visualizations(case_dir: Path, sample_root: Path, case_id: str) -> None:
    for name in ("visualization.png", "temporal_visualization.png"):
        source = case_dir / name
        if source.exists():
            shutil.copy2(source, sample_root / f"{case_id}_{name}")


def _write_experiment_outputs(target: Path, report: TrafficSignalExperimentReport) -> None:
    write_json_model(report, target / "traffic_signal_experiment_report.json")
    with (target / "traffic_signal_experiment_matrix.csv").open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=[
                "case_id",
                "outcome",
                "passed",
                "min_distance",
                "ttc",
                "collision",
                "pet_s",
                "red_light_violation_count",
                "chosen_offset_s",
                "arrival_delta_s",
            ],
        )
        writer.writeheader()
        for item in report.cases:
            writer.writerow({field: getattr(item, field) for field in writer.fieldnames})
    lines = [
        "# Traffic-Control-Aware Supplementary Experiments",
        "",
        f"- Passed: {report.passed_cases}/{report.total_cases}",
        "- Live LLM used: no",
        "",
        "| Case | Outcome | Status | d_min (m) | TTC (s) | Delta t (s) | PET (s) |",
        "|---|---|---:|---:|---:|---:|---:|",
    ]
    for item in report.cases:
        lines.append(
            f"| {item.case_id} | {item.outcome} | {'PASS' if item.passed else 'FAIL'} | "
            f"{_display(item.min_distance)} | {_display(item.ttc)} | "
            f"{_display(item.arrival_delta_s)} | {_display(item.pet_s)} |"
        )
    (target / "traffic_signal_experiment_summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def _display(value: float | None) -> str:
    return "-" if value is None else f"{value:.3f}"


def _run_regression(target: Path) -> dict[str, Any]:
    from roadscene_agent.validation_benchmark.cases import required_scenarios
    from roadscene_agent.validation_benchmark.runner import run_benchmark

    report = run_benchmark(
        cases=required_scenarios(),
        output_dir=target / "regression_29",
        use_llm=False,
        use_langchain=False,
        generate_missing_maps=True,
        keep_going=True,
        run_id="traffic_signal_v1_regression_29",
    )
    return {
        "passed": report.passed_cases,
        "total": report.total_cases,
        "signal_control_default_disabled": True,
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("outputs/experiments/traffic_signal_v1"))
    parser.add_argument("--map-info", type=Path, default=Path(SIGNALIZED_MAP_INFO))
    parser.add_argument("--run-regression", action="store_true")
    parser.add_argument("--keep-going", action="store_true")
    return parser


def main() -> int:
    args = build_parser().parse_args()
    report = run_traffic_signal_experiment(
        output_dir=args.output,
        map_info_path=args.map_info,
        run_regression=args.run_regression,
        keep_going=args.keep_going,
    )
    for item in report.cases:
        print(f"{item.case_id}: {'PASS' if item.passed else 'FAIL'}")
    print(f"Passed: {report.passed_cases}/{report.total_cases}")
    return 0 if report.failed_cases == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
