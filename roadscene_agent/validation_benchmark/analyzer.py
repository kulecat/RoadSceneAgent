"""Analyze one pipeline run against a benchmark case."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field

from roadscene_agent.pipeline.report import PipelineResult
from roadscene_agent.road_rag.map_constraints import MapGenerationConstraints, evaluate_map_generation_constraints
from roadscene_agent.road_rag.schemas import MapInfo
from roadscene_agent.validation_benchmark.cases import BenchmarkCase


class CaseReport(BaseModel):
    case_id: str
    terrain: str
    scenario_name: str
    status: str
    passed: bool
    failure_reasons: list[str] = Field(default_factory=list)
    metrics: dict[str, Any] = Field(default_factory=dict)
    output_dir: str = ""


def analyze_case_result(case: BenchmarkCase, result: PipelineResult) -> CaseReport:
    reasons: list[str] = []
    metrics: dict[str, Any] = {
        "pipeline_status": result.status,
        "expected_road_type": case.expected_road_type,
        "selected_road_type": result.selected_map.get("road_type"),
    }

    if result.status == "map_retrieval_failed":
        return _report(case, result, "failed_map_retrieval", [*result.errors, "map retrieval failed"], metrics)
    if result.status != "ok":
        status = "failed_skill_selection" if result.status == "unsupported_scenario" else "failed_primitive_composition"
        return _report(case, result, status, [*result.errors, result.unsupported_reason or result.status], metrics)

    selected_road_type = result.selected_map.get("road_type")
    if selected_road_type != case.expected_road_type:
        reasons.append(f"selected road_type {selected_road_type!r} != expected {case.expected_road_type!r}")

    constraint_reasons, constraint_metrics = _analyze_map_constraints(case, result)
    reasons.extend(constraint_reasons)
    metrics.update(constraint_metrics)

    validation_path = _path_from_generation(result, "validation_report_path")
    validation_payload = _read_json(validation_path)
    validation_passed = bool(validation_payload.get("passed", False)) if validation_payload else False
    metrics["validation_passed"] = validation_passed
    if not validation_path or not validation_path.exists():
        return _report(case, result, "failed_validation", ["validation_report.json missing"], metrics)
    if not validation_passed:
        reasons.append("validation_report.passed is not true")

    trajectory_path = _path_from_generation(result, "trajectory_path")
    if not trajectory_path or not trajectory_path.exists():
        reasons.append("trajectory.json missing")

    visualization_ok = _file_nonempty(_path_from_generation(result, "visualization_path"))
    temporal_ok = _file_nonempty(_path_from_generation(result, "temporal_visualization_path"))
    metrics["visualization_ok"] = visualization_ok
    metrics["temporal_visualization_ok"] = temporal_ok
    if not visualization_ok or not temporal_ok:
        return _report(case, result, "failed_visualization", ["visualization png missing or empty"], metrics)

    risk = validation_payload.get("risk", {}) if isinstance(validation_payload, dict) else {}
    metrics["risk"] = risk
    if case.collision_expected is not None and "collision" in risk:
        if bool(risk.get("collision")) != bool(case.collision_expected):
            reasons.append(
                f"collision {risk.get('collision')!r} != expected {case.collision_expected!r}"
            )

    background_reasons, background_metrics = _analyze_background_diversity(case, result)
    metrics.update(background_metrics)
    reasons.extend(background_reasons)

    directionality_reasons, directionality_metrics = _analyze_directionality(case, result)
    metrics.update(directionality_metrics)
    reasons.extend(directionality_reasons)

    if reasons:
        return _report(case, result, _status_for_reasons(reasons), reasons, metrics)
    return _report(case, result, "passed", [], metrics)


def _analyze_background_diversity(case: BenchmarkCase, result: PipelineResult) -> tuple[list[str], dict[str, Any]]:
    if case.min_background_actors <= 0 and case.min_background_route_behaviors <= 0:
        return [], {}
    report_path = _path_from_generation(result, "primitive_composer_report_path")
    payload = _read_json(report_path)
    route_bindings = payload.get("route_bindings", {}) if isinstance(payload, dict) else {}
    background_routes = [
        route
        for actor_id, route in route_bindings.items()
        if str(actor_id).startswith("npc_bg_") and isinstance(route, dict)
    ]
    maneuvers = _background_behavior_labels_for_case(case, background_routes)
    metrics = {
        "background_actor_count": len(background_routes),
        "background_route_behaviors": maneuvers,
    }
    reasons: list[str] = []
    if len(background_routes) < case.min_background_actors:
        reasons.append(
            f"background actor count {len(background_routes)} < required {case.min_background_actors}"
        )
    if len(maneuvers) < case.min_background_route_behaviors:
        reasons.append(
            f"background route behavior count {len(maneuvers)} < required {case.min_background_route_behaviors}"
        )
    return reasons, metrics


def _background_behavior_labels_for_case(case: BenchmarkCase, background_routes: list[dict[str, Any]]) -> list[str]:
    if case.terrain == "roundabout" or case.expected_road_type == "roundabout":
        labels = sorted(
            {
                label
                for route in background_routes
                if (label := _roundabout_behavior_label(route.get("lane_sequence", [])))
            }
        )
        return labels
    if case.expected_road_type in {"t_intersection", "four_way_intersection"} or case.terrain.startswith("y_intersection"):
        return sorted({str(route.get("maneuver", "")) for route in background_routes if route.get("maneuver")})
    return _background_behavior_labels(background_routes)


def _background_behavior_labels(background_routes: list[dict[str, Any]]) -> list[str]:
    roundabout_labels = sorted(
        {
            label
            for route in background_routes
            if (label := _roundabout_behavior_label(route.get("lane_sequence", [])))
        }
    )
    if len(roundabout_labels) > 1:
        return roundabout_labels
    maneuvers = sorted({str(route.get("maneuver", "")) for route in background_routes if route.get("maneuver")})
    if len(maneuvers) > 1:
        return maneuvers
    lane_labels = sorted(
        {
            f"{route.get('maneuver', 'route')}:{','.join(str(item) for item in route.get('lane_sequence', []))}"
            for route in background_routes
            if route.get("lane_sequence")
        }
    )
    return lane_labels or maneuvers


def _analyze_map_constraints(case: BenchmarkCase, result: PipelineResult) -> tuple[list[str], dict[str, Any]]:
    if not case.expected_map_constraints:
        return [], {}
    constraints = _constraints_from_case(case)
    map_info_path = result.selected_map.get("map_info_path")
    metrics: dict[str, Any] = {
        "expected_map_constraints": case.expected_map_constraints,
        "map_constraint_pass": False,
    }
    if not map_info_path:
        return ["map constraint evidence missing: selected_map.map_info_path"], metrics
    payload = _read_json(Path(str(map_info_path)))
    if not payload:
        return ["map constraint evidence missing: map_info.json"], metrics
    try:
        map_info = MapInfo.model_validate(payload)
    except Exception as exc:  # noqa: BLE001 - experiment report should classify malformed artifacts.
        return [f"map constraint evidence invalid: {exc}"], metrics
    constraint_reasons = evaluate_map_generation_constraints(map_info, constraints)
    metrics.update(
        {
            "map_constraint_pass": not constraint_reasons,
            "selected_map_description": map_info.description,
            "selected_map_id": map_info.map_id,
        }
    )
    return constraint_reasons, metrics


def _constraints_from_case(case: BenchmarkCase) -> MapGenerationConstraints:
    payload: dict[str, Any] = {"road_type": case.expected_road_type, **case.expected_map_constraints}
    tuple_keys = {"t_angles_deg", "four_way_bearings_deg", "roundabout_bearings_deg"}
    for key in tuple_keys:
        value = payload.get(key)
        if isinstance(value, list):
            payload[key] = tuple(float(item) for item in value)
    allowed = set(MapGenerationConstraints.__dataclass_fields__)
    return MapGenerationConstraints(**{key: value for key, value in payload.items() if key in allowed})


def _roundabout_behavior_label(lane_sequence: Any) -> str:
    if not isinstance(lane_sequence, list) or not lane_sequence:
        return ""
    lanes = [str(lane_id).lower() for lane_id in lane_sequence]
    first = lanes[0]
    last = lanes[-1]
    if first.startswith("approach_") and any(lane.startswith("ring_") for lane in lanes[1:]):
        return "roundabout_enter"
    if first.startswith("ring_") and ("to_approach" in last or last.startswith("exit_")):
        return "roundabout_exit"
    if first.startswith("ring_") and all(lane.startswith("ring_") for lane in lanes):
        return "roundabout_circulate"
    return ""


def _analyze_directionality(case: BenchmarkCase, result: PipelineResult) -> tuple[list[str], dict[str, Any]]:
    if not case.requires_directionality:
        return [], {}
    report_path = _path_from_generation(result, "primitive_composer_report_path")
    payload = _read_json(report_path)
    if not isinstance(payload, dict):
        return ["directionality evidence missing: primitive_composer_report.json"], {"directionality_valid": False}
    route_bindings = payload.get("route_bindings", {})
    if not route_bindings:
        route_bindings = _route_bindings_from_map_binding(report_path.parent / "MapBinding.json" if report_path else None)
    conflict_point = payload.get("conflict_point")
    required = payload.get("required_primitives", [])
    metrics = {
        "directionality_valid": bool(route_bindings),
        "conflict_point": conflict_point,
        "required_primitives": required,
    }
    if not route_bindings:
        return ["directionality evidence missing: route_bindings"], metrics
    if case.requires_conflict_point and not conflict_point:
        return ["directionality evidence missing: conflict_point"], metrics
    return [], metrics


def _route_bindings_from_map_binding(path: Path | None) -> dict[str, Any]:
    payload = _read_json(path)
    actor_bindings = payload.get("actor_bindings", []) if isinstance(payload, dict) else []
    if not isinstance(actor_bindings, list):
        return {}
    bindings: dict[str, Any] = {}
    for actor in actor_bindings:
        if not isinstance(actor, dict):
            continue
        actor_id = actor.get("actor_id")
        if not actor_id:
            continue
        bindings[str(actor_id)] = {
            "name": "_".join(actor.get("route_lanes", []) or actor.get("lane_ids", [])),
            "maneuver": actor.get("role", "route_follow"),
            "lane_sequence": actor.get("route_lanes", []) or actor.get("lane_ids", []),
            "actor_role": actor.get("role"),
        }
    return bindings


def _status_for_reasons(reasons: list[str]) -> str:
    joined = " ".join(reasons)
    if "map constraint" in joined:
        return "failed_map_constraint"
    if "background" in joined:
        return "failed_background_diversity"
    if "directionality" in joined:
        return "failed_directionality"
    if "validation" in joined or "collision" in joined:
        return "failed_validation"
    if "road_type" in joined:
        return "failed_map_retrieval"
    return "failed_validation"


def _report(
    case: BenchmarkCase,
    result: PipelineResult,
    status: str,
    reasons: list[str],
    metrics: dict[str, Any],
) -> CaseReport:
    return CaseReport(
        case_id=case.case_id,
        terrain=case.terrain,
        scenario_name=case.scenario_name,
        status=status,
        passed=status == "passed",
        failure_reasons=[reason for reason in reasons if reason],
        metrics=metrics,
        output_dir=result.output_dir,
    )


def _path_from_generation(result: PipelineResult, key: str) -> Path | None:
    value = result.generation.get(key)
    return Path(str(value)) if value else None


def _file_nonempty(path: Path | None) -> bool:
    return bool(path and path.exists() and path.stat().st_size > 0)


def _read_json(path: Path | None) -> dict[str, Any]:
    if path is None or not path.exists():
        return {}
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return {}
    return payload if isinstance(payload, dict) else {}
