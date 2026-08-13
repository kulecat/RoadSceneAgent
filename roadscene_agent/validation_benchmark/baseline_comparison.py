"""Run paper baselines B0-B4 against a completed deterministic benchmark."""

from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path
from typing import Any, Iterable

from pydantic import BaseModel, Field

from roadscene_agent.llm.primitive_composition_planner import plan_primitive_composition_with_llm_or_rules
from roadscene_agent.llm.schemas import DetailedScenarioDescription
from roadscene_agent.road_rag.map_database import MapDatabase
from roadscene_agent.road_rag.schemas import RetrievalResult, RetrievalScore, ScenarioQuery
from roadscene_agent.semantic_trajectory_generation.composer import compose_primitive_scenario
from roadscene_agent.semantic_trajectory_generation.reuse import generate_reusable_scene
from roadscene_agent.semantic_trajectory_generation.schemas import TimedTrajectory, XYPath
from roadscene_agent.semantic_trajectory_generation.timing.optimizer import actor_path_to_timed, distance_to_xy_point
from roadscene_agent.semantic_trajectory_generation.validation.validator import compute_min_distance
from roadscene_agent.validation_benchmark.timing_semantics import _arrival_order_passed


class BaselineCaseResult(BaseModel):
    case_id: str
    passed: bool
    failure_reason: str = ""
    metrics: dict[str, Any] = Field(default_factory=dict)
    output_dir: str = ""


class BaselineVariantResult(BaseModel):
    variant_id: str
    description: str
    total_cases: int
    passed_cases: int
    passed_rate: float
    execution_mode: str
    cases: list[BaselineCaseResult]


class BaselineComparisonReport(BaseModel):
    source_report: str
    baseline_count: int = 5
    variants: list[BaselineVariantResult]


_SCENARIO_SPECIFIC_INTERACTIONS = {
    "lane_change_close_interaction",
    "left_turn_vs_straight_conflict",
    "turn_vs_straight_collision",
}


def run_baseline_comparison(
    benchmark_report_path: str | Path,
    *,
    labels: Iterable[dict[str, Any]],
    maps_root: str | Path,
    output_dir: str | Path,
) -> BaselineComparisonReport:
    report_path = Path(benchmark_report_path)
    benchmark = _read_json(report_path)
    benchmark_cases = {
        str(case.get("case_id")): case
        for case in benchmark.get("cases", [])
        if isinstance(case, dict)
    }
    labels_by_id = {str(label.get("case_id")): dict(label) for label in labels}
    ordered_ids = [case_id for case_id in labels_by_id if case_id in benchmark_cases]
    database = MapDatabase(maps_root).load()
    target = Path(output_dir)
    target.mkdir(parents=True, exist_ok=True)

    outcomes: dict[str, list[BaselineCaseResult]] = {
        "ours_full": [],
        "B0_random_map_random_route": [],
        "B1_direct_plan_no_interaction_graph": [],
        "B2_scenario_specific_skill": [],
        "B3_no_timing_alignment": [],
        "B4_no_resource_allocator": [],
    }
    for case_id in ordered_ids:
        case = benchmark_cases[case_id]
        label = labels_by_id[case_id]
        case_dir = _case_dir(case, report_path.parent)
        outcomes["ours_full"].append(
            BaselineCaseResult(
                case_id=case_id,
                passed=bool(case.get("passed")),
                failure_reason="" if case.get("passed") else "; ".join(case.get("failure_reasons", [])),
                metrics={"source": "authoritative_full_run"},
                output_dir=str(case_dir),
            )
        )
        outcomes["B0_random_map_random_route"].append(
            _run_random_map_case(case_id, case_dir, label, database, target / "B0_random_map_random_route")
        )
        outcomes["B1_direct_plan_no_interaction_graph"].append(
            _run_direct_plan_case(case_id, case_dir, label, database, target / "B1_direct_plan_no_interaction_graph")
        )
        outcomes["B2_scenario_specific_skill"].append(_scenario_specific_case(case_id, case_dir, case))
        outcomes["B3_no_timing_alignment"].append(_no_timing_case(case_id, case_dir))
        outcomes["B4_no_resource_allocator"].append(_no_resource_case(case_id, case_dir))

    descriptions = {
        "ours_full": "Full InteractionGraph + SceneFragment + timing + resource allocation pipeline.",
        "B0_random_map_random_route": "Deterministic random map and route candidates, then actual scene generation.",
        "B1_direct_plan_no_interaction_graph": "Direct rule primitive planning and execution without InteractionGraph/SceneFragment.",
        "B2_scenario_specific_skill": "Coverage-constrained upper bound for an old scenario-type-specific router.",
        "B3_no_timing_alignment": "Re-executes XY paths with every actor starting at t=0 and checks temporal semantics.",
        "B4_no_resource_allocator": "Replays timed trajectories after removing background start-time reservations.",
    }
    execution_modes = {
        "ours_full": "authoritative_rerun",
        "B0_random_map_random_route": "actual_generation_rerun",
        "B1_direct_plan_no_interaction_graph": "actual_direct_planner_rerun",
        "B2_scenario_specific_skill": "coverage_constrained_upper_bound",
        "B3_no_timing_alignment": "actual_timing_replay",
        "B4_no_resource_allocator": "actual_resource_replay",
    }
    order = [
        "B0_random_map_random_route",
        "B1_direct_plan_no_interaction_graph",
        "B2_scenario_specific_skill",
        "B3_no_timing_alignment",
        "B4_no_resource_allocator",
        "ours_full",
    ]
    variants = []
    for variant_id in order:
        rows = outcomes[variant_id]
        passed = sum(item.passed for item in rows)
        variants.append(
            BaselineVariantResult(
                variant_id=variant_id,
                description=descriptions[variant_id],
                total_cases=len(rows),
                passed_cases=passed,
                passed_rate=_ratio(passed, len(rows)),
                execution_mode=execution_modes[variant_id],
                cases=rows,
            )
        )
    return BaselineComparisonReport(source_report=str(report_path), variants=variants)


def write_baseline_comparison_outputs(output_dir: str | Path, report: BaselineComparisonReport) -> None:
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    (output / "baseline_comparison_report.json").write_text(
        report.model_dump_json(indent=2), encoding="utf-8"
    )
    with (output / "baseline_comparison_matrix.csv").open("w", encoding="utf-8", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(["variant_id", "execution_mode", "total_cases", "passed_cases", "passed_rate"])
        for item in report.variants:
            writer.writerow(
                [item.variant_id, item.execution_mode, item.total_cases, item.passed_cases, item.passed_rate]
            )
    (output / "baseline_comparison_summary.md").write_text(_summary(report), encoding="utf-8")


def _run_random_map_case(
    case_id: str,
    case_dir: Path,
    label: dict[str, Any],
    database: MapDatabase,
    output_root: Path,
) -> BaselineCaseResult:
    if not database.records:
        return _failed(case_id, "map database is empty")
    index = int.from_bytes(hashlib.sha256(case_id.encode("utf-8")).digest()[:4], "big") % len(database.records)
    record = database.records[index]
    expected_road_type = str(label.get("expected_road_type", ""))
    if record.map_info.road_type != expected_road_type:
        return _failed(
            case_id,
            f"random road_type {record.map_info.road_type!r} != expected {expected_road_type!r}",
            {"selected_map_id": record.map_id, "selected_road_type": record.map_info.road_type},
        )
    detailed = _load_detailed(case_dir)
    query = _load_query(case_dir)
    if detailed is None or query is None:
        return _failed(case_id, "semantic artifacts are missing")
    routes = _stable_random_routes(record.map_info.route_templates, case_id)
    retrieval = RetrievalResult(
        map_info=record.map_info,
        score=_zero_score(),
        route_candidates=routes,
        conflict_points=_map_conflict_points(record.map_info),
        reasons=["B0 deterministic random map and routes"],
    )
    try:
        generation = generate_reusable_scene(
            request=detailed.detailed_description,
            detailed=detailed,
            query=query,
            retrieval_result=retrieval,
            output_dir=output_root / case_id,
            scenario_id=case_id,
        )
    except Exception as exc:  # noqa: BLE001 - baseline failures are measured outcomes.
        return _failed(case_id, f"random-map generation failed: {exc}")
    return BaselineCaseResult(
        case_id=case_id,
        passed=bool(generation.trajectory_path and generation.validation_passed),
        failure_reason="" if generation.validation_passed else (generation.unsupported_reason or "validation failed"),
        metrics={"selected_map_id": record.map_id, "selected_road_type": record.map_info.road_type},
        output_dir=str(output_root / case_id),
    )


def _run_direct_plan_case(
    case_id: str,
    case_dir: Path,
    label: dict[str, Any],
    database: MapDatabase,
    output_root: Path,
) -> BaselineCaseResult:
    detailed = _load_detailed(case_dir)
    query = _load_query(case_dir)
    trajectory = _read_case_json(case_dir, "trajectory.json")
    map_id = str(trajectory.get("map_id", ""))
    if detailed is None or query is None or not map_id:
        return _failed(case_id, "direct planner inputs are missing")
    try:
        record = database.get(map_id)
    except KeyError:
        return _failed(case_id, f"selected map {map_id!r} is absent from database")
    composer = _read_case_json(case_dir, "primitive_composer_report.json")
    conflict = _point(composer.get("conflict_point"))
    retrieval = RetrievalResult(
        map_info=record.map_info,
        score=_zero_score(),
        route_candidates=list(record.map_info.route_templates),
        conflict_points=[conflict] if conflict is not None else [],
        reasons=["B1 direct planner bypasses InteractionGraph and SceneFragment"],
    )
    plan, metadata = plan_primitive_composition_with_llm_or_rules(
        request=detailed.detailed_description,
        detailed=detailed,
        query=query,
        retrieval_result=retrieval,
        use_llm=False,
    )
    if not plan.supported:
        return _failed(case_id, plan.unsupported_reason or "direct planner unsupported", {"planner_source": metadata.source})
    try:
        generation = compose_primitive_scenario(
            case_id,
            output_root / case_id / "scenario",
            record.map_info,
            retrieval,
            plan,
        )
    except Exception as exc:  # noqa: BLE001
        return _failed(case_id, f"direct primitive execution failed: {exc}")
    passed = bool(generation.composer_report.get("validation_passed"))
    return BaselineCaseResult(
        case_id=case_id,
        passed=passed,
        failure_reason="" if passed else "direct-plan validation failed",
        metrics={"planner_source": metadata.source, "expected_road_type": label.get("expected_road_type")},
        output_dir=str(output_root / case_id),
    )


def _scenario_specific_case(case_id: str, case_dir: Path, source_case: dict[str, Any]) -> BaselineCaseResult:
    graph = _read_case_json(case_dir, "interaction_graph.json")
    interactions = {
        str(edge.get("interaction_type"))
        for edge in graph.get("edges", [])
        if isinstance(edge, dict) and edge.get("priority") == "dangerous"
    }
    background_only = not interactions and source_case.get("metrics", {}).get("risk", {}).get("target_ttc") == 999.0
    supported = bool(interactions & _SCENARIO_SPECIFIC_INTERACTIONS)
    passed = bool(source_case.get("passed")) and supported and not background_only
    return BaselineCaseResult(
        case_id=case_id,
        passed=passed,
        failure_reason="" if passed else "no matching scenario-specific skill",
        metrics={"interaction_types": sorted(interactions), "coverage_upper_bound": True},
        output_dir=str(case_dir),
    )


def _no_timing_case(case_id: str, case_dir: Path) -> BaselineCaseResult:
    try:
        xy_path = XYPath.model_validate(_read_case_json(case_dir, "XYPath.json"))
    except Exception as exc:  # noqa: BLE001
        return _failed(case_id, f"XYPath unavailable: {exc}")
    policy = _read_case_json(case_dir, "interaction_timing_policy.json")
    actors = [actor_path_to_timed(actor, 0.0, 0.1) for actor in xy_path.actors]
    timed = TimedTrajectory(
        scenario_id=case_id,
        scenario_type=str(policy.get("interaction_type", "")),
        map_id=xy_path.map_id,
        dt=0.1,
        actors=actors,
    )
    passed, metrics, reason = _evaluate_timed_variant(timed, xy_path, policy, require_arrival_window=True)
    return BaselineCaseResult(case_id=case_id, passed=passed, failure_reason=reason, metrics=metrics)


def _no_resource_case(case_id: str, case_dir: Path) -> BaselineCaseResult:
    try:
        timed = TimedTrajectory.model_validate(_read_case_json(case_dir, "trajectory.json"))
        xy_path = XYPath.model_validate(_read_case_json(case_dir, "XYPath.json"))
    except Exception as exc:  # noqa: BLE001
        return _failed(case_id, f"timed artifacts unavailable: {exc}")
    policy = _read_case_json(case_dir, "interaction_timing_policy.json")
    role_plan = _read_case_json(case_dir, "actor_role_plan.json")
    background_ids = {str(value) for value in role_plan.get("background_actor_ids", [])}
    replay = timed.model_copy(deep=True)
    for actor in replay.actors:
        if actor.actor_id in background_ids:
            _set_start_time(actor, 0.0)
    core_pair = {str(policy.get("reference_actor_id", "")), str(policy.get("risk_actor_id", ""))}
    unexpected = []
    for index, first in enumerate(replay.actors):
        for second in replay.actors[index + 1 :]:
            pair = {first.actor_id, second.actor_id}
            if pair == core_pair:
                continue
            distance = compute_min_distance(first, second, replay.dt)
            if distance is not None and distance < 1.0:
                unexpected.append({"actors": sorted(pair), "min_distance": round(distance, 6)})
    core_pass, metrics, reason = _evaluate_timed_variant(replay, xy_path, policy, require_arrival_window=False)
    metrics["unexpected_collisions"] = unexpected
    passed = core_pass and not unexpected
    if unexpected:
        reason = "background replay created unexpected collision"
    return BaselineCaseResult(case_id=case_id, passed=passed, failure_reason=reason, metrics=metrics)


def _evaluate_timed_variant(
    timed: TimedTrajectory,
    xy_path: XYPath,
    policy: dict[str, Any],
    *,
    require_arrival_window: bool,
) -> tuple[bool, dict[str, Any], str]:
    reference_id = str(policy.get("reference_actor_id", ""))
    risk_id = str(policy.get("risk_actor_id", ""))
    reference = next((actor for actor in timed.actors if actor.actor_id == reference_id), None)
    risk = next((actor for actor in timed.actors if actor.actor_id == risk_id), None)
    if reference is None or risk is None:
        return False, {}, "core actors are missing"
    min_distance = compute_min_distance(reference, risk, timed.dt)
    collision = min_distance is not None and min_distance < 1.0
    collision_expected = bool(policy.get("collision_expected", False))
    interaction_type = str(policy.get("interaction_type", ""))
    target_distance = float(policy.get("target_min_distance", 1.2) or 1.2)
    if interaction_type == "background_flow":
        risk_passed = not _has_any_collision(timed)
    elif collision_expected:
        risk_passed = collision
    else:
        risk_passed = min_distance is not None and not collision and min_distance <= target_distance + 1.5
    reference_path = next(actor for actor in xy_path.actors if actor.actor_id == reference_id)
    risk_path = next(actor for actor in xy_path.actors if actor.actor_id == risk_id)
    reference_arrival = distance_to_xy_point(reference_path, xy_path.interaction_point) / max(reference_path.target_speed, 0.1)
    risk_arrival = distance_to_xy_point(risk_path, xy_path.interaction_point) / max(risk_path.target_speed, 0.1)
    delta = risk_arrival - reference_arrival
    delta_range = [float(value) for value in policy.get("delta_t_range", [])[:2]]
    window_passed = (
        len(delta_range) == 2
        and delta_range[0] - timed.dt * 0.5 <= delta <= delta_range[1] + timed.dt * 0.5
        and _arrival_order_passed(
            str(policy.get("arrival_order", "near_simultaneous")),
            delta,
            delta_range,
            tolerance=timed.dt * 0.5,
        )
    )
    passed = risk_passed and (window_passed or not require_arrival_window)
    metrics = {
        "min_distance": round(min_distance, 6) if min_distance is not None else None,
        "collision": collision,
        "collision_expected": collision_expected,
        "actual_delta_t": round(delta, 6),
        "arrival_window_passed": window_passed,
        "risk_passed": risk_passed,
    }
    reason = "" if passed else ("arrival timing failed" if risk_passed else "risk semantics failed")
    return passed, metrics, reason


def _has_any_collision(timed: TimedTrajectory) -> bool:
    for index, first in enumerate(timed.actors):
        for second in timed.actors[index + 1 :]:
            distance = compute_min_distance(first, second, timed.dt)
            if distance is not None and distance < 1.0:
                return True
    return False


def _set_start_time(actor, start_time: float) -> None:
    delta = start_time - actor.start_time
    actor.start_time = start_time
    for point in actor.trajectory:
        point.t = round(point.t + delta, 6)


def _load_detailed(case_dir: Path) -> DetailedScenarioDescription | None:
    payload = _read_json(case_dir / "map_aware_detailed_scenario_description.json") or _read_json(
        case_dir / "detailed_scenario_description.json"
    )
    try:
        return DetailedScenarioDescription.model_validate(payload)
    except Exception:  # noqa: BLE001
        return None


def _load_query(case_dir: Path) -> ScenarioQuery | None:
    payload = _read_json(case_dir / "map_retrieval_report.json").get("query", {})
    try:
        return ScenarioQuery.model_validate(payload)
    except Exception:  # noqa: BLE001
        return None


def _stable_random_routes(routes, case_id: str):
    return sorted(
        routes,
        key=lambda route: hashlib.sha256(f"{case_id}:{route.name}".encode("utf-8")).hexdigest(),
    )[: max(1, min(4, len(routes)))]


def _map_conflict_points(map_info) -> list[tuple[float, float]]:
    points = []
    for candidate in map_info.conflict_candidates:
        point = _point(candidate.get("point") or candidate.get("xy") or candidate.get("position"))
        if point is not None:
            points.append(point)
    return points[:3]


def _zero_score() -> RetrievalScore:
    return RetrievalScore(total=0.0, topology=0.0, tags=0.0, semantic=0.0, route_feasibility=0.0, map_quality=0.0)


def _case_dir(case: dict[str, Any], benchmark_root: Path) -> Path:
    return Path(str(case.get("output_dir"))) if case.get("output_dir") else benchmark_root / "cases" / str(case.get("case_id", ""))


def _read_case_json(case_dir: Path, file_name: str) -> dict[str, Any]:
    direct = case_dir / file_name
    return _read_json(direct if direct.exists() else case_dir / "scenario" / file_name)


def _read_json(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {}
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}
    return value if isinstance(value, dict) else {}


def _point(value: Any) -> tuple[float, float] | None:
    if isinstance(value, (list, tuple)) and len(value) >= 2:
        return float(value[0]), float(value[1])
    if isinstance(value, dict) and "x" in value and "y" in value:
        return float(value["x"]), float(value["y"])
    return None


def _failed(case_id: str, reason: str, metrics: dict[str, Any] | None = None) -> BaselineCaseResult:
    return BaselineCaseResult(case_id=case_id, passed=False, failure_reason=reason, metrics=metrics or {})


def _ratio(value: int, total: int) -> float:
    return round(value / total, 6) if total else 0.0


def _summary(report: BaselineComparisonReport) -> str:
    lines = [
        "# B0-B4 Baseline Comparison",
        "",
        "| Variant | Execution mode | Passed | Pass rate |",
        "| --- | --- | ---: | ---: |",
    ]
    for item in report.variants:
        lines.append(
            f"| {item.variant_id} | {item.execution_mode} | {item.passed_cases}/{item.total_cases} | {item.passed_rate:.2%} |"
        )
    lines.extend(
        [
            "",
            "B2 is reported as a coverage-constrained upper bound because the deprecated scenario-specific implementation was intentionally removed.",
            "All other baselines rerun generation or replay the corresponding downstream computation.",
            "",
        ]
    )
    return "\n".join(lines)
