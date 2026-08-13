"""End-to-end LLM-assisted RoadSceneAgent pipeline."""

from __future__ import annotations

import json
import hashlib
import re
import subprocess
import sys
from pathlib import Path
from typing import Any

from roadscene_agent.llm.client import LLMClient
from roadscene_agent.llm.config import load_llm_runtime_config
from roadscene_agent.llm.map_aware_expander import refine_scenario_with_map_llm_or_rules
from roadscene_agent.llm.scenario_expander import expand_scenario_with_llm_or_rules
from roadscene_agent.llm.schemas import DetailedScenarioDescription
from roadscene_agent.llm.stage_runner import LLMStageRunner
from roadscene_agent.pipeline.report import PipelineResult
from roadscene_agent.road_rag.llm_query_parser import parse_query_with_llm_or_rules
from roadscene_agent.road_rag.map_database import MapDatabase, PROJECT_ROOT
from roadscene_agent.road_rag.map_constraints import MapGenerationConstraints, extract_map_generation_constraints
from roadscene_agent.road_rag.map_retriever import MapRetriever
from roadscene_agent.road_rag.schemas import RetrievalReport, RetrievalResult, ScenarioQuery
from roadscene_agent.semantic_trajectory_generation.reuse import generate_reusable_scene


def run_llm_pipeline(
    request: str,
    output_root: str | Path = "outputs/llm_pipeline",
    scenario_id: str | None = None,
    maps_root: str | Path = "data/generated_maps",
    top_k: int = 3,
    use_llm: bool = True,
    use_langchain: bool = True,
    llm_config_path: str | Path | None = None,
    provider: str | None = None,
    model: str | None = None,
    stream_llm: bool = False,
    timeout_s: float = 120.0,
    stage_runner: LLMStageRunner | None = None,
    generate_missing_maps: bool = True,
    map_constraints_override: dict[str, Any] | MapGenerationConstraints | None = None,
    risk_requirements_override: dict[str, Any] | None = None,
    dt: float = 0.1,
) -> PipelineResult:
    scenario_id = scenario_id or _scenario_id_from_request(request)
    output_dir = Path(output_root) / scenario_id
    output_dir.mkdir(parents=True, exist_ok=True)
    errors: list[str] = []

    client = LLMClient.from_env_or_none(timeout_s=timeout_s) if use_llm else None
    trace_dir = output_dir / "llm_trace" if use_llm else None
    if use_llm and stage_runner is None:
        try:
            runtime_config = load_llm_runtime_config(
                config_path=llm_config_path,
                provider=provider,
                model=model,
                timeout_s=timeout_s,
                streaming=stream_llm,
                use_langchain=use_langchain,
            )
            stage_runner = LLMStageRunner(runtime_config, lightweight_client=client, stream_stdout=stream_llm)
        except Exception as exc:  # noqa: BLE001 - rules fallback remains available.
            errors.append(f"LLM runtime config failed: {exc}")

    detailed, expansion_meta = expand_scenario_with_llm_or_rules(
        request,
        client=client,
        use_llm=use_llm,
        stage_runner=stage_runner,
        trace_dir=trace_dir,
    )
    detailed_json_path = _write_json(output_dir / "detailed_scenario_description.json", detailed.model_dump(mode="json"))
    detailed_md_path = _write_text(output_dir / "detailed_scenario_description.md", detailed.to_markdown(request))
    planning_text = _planning_text(request, detailed.detailed_description)
    query, query_meta = parse_query_with_llm_or_rules(
        planning_text,
        client=client,
        use_llm=use_llm,
        stage_runner=stage_runner,
        trace_dir=trace_dir,
    )
    query, detailed = _apply_risk_override(query, detailed, risk_requirements_override)
    map_constraints = _map_constraints_from_override(query, map_constraints_override)

    database = MapDatabase(maps_root).load()
    retriever = MapRetriever(database)
    retrieval_report = retriever.retrieve(query, top_k=top_k, map_constraints=map_constraints)
    if not retrieval_report.results and generate_missing_maps:
        errors.extend(_generate_maps_for_query(query, maps_root, map_constraints=map_constraints))
        database = MapDatabase(maps_root).load()
        retriever = MapRetriever(database)
        retrieval_report = retriever.retrieve(query, top_k=top_k, map_constraints=map_constraints)

    _write_json(output_dir / "map_retrieval_report.json", _retrieval_report_payload(retrieval_report))

    if not retrieval_report.results:
        result = PipelineResult(
            request=request,
            scenario_id=scenario_id,
            status="map_retrieval_failed",
            output_dir=str(output_dir),
            expansion_source=expansion_meta.source,
            query_source=query_meta.source,
            query=query.model_dump(mode="json"),
            retrieval=_retrieval_report_payload(retrieval_report),
            artifacts={
                "detailed_scenario_description_json": str(detailed_json_path),
                "detailed_scenario_description_md": str(detailed_md_path),
            },
            llm_trace=_llm_trace_payload(stage_runner),
            errors=[*errors, *[error for error in [expansion_meta.error, query_meta.error] if error], "No map satisfies the scenario query."],
        )
        _write_json(output_dir / "pipeline_report.json", result.model_dump(mode="json"))
        return result

    selected = retrieval_report.results[0]
    map_path = database.get(selected.map_info.map_id).path
    map_aware_detailed, map_expansion_meta = refine_scenario_with_map_llm_or_rules(
        request=request,
        detailed=detailed,
        retrieval_result=selected,
        client=client,
        use_llm=use_llm,
        stage_runner=stage_runner,
        trace_dir=trace_dir,
    )
    query, map_aware_detailed = _apply_risk_override(query, map_aware_detailed, risk_requirements_override)
    map_aware_detailed_json_path = _write_json(
        output_dir / "map_aware_detailed_scenario_description.json",
        map_aware_detailed.model_dump(mode="json"),
    )
    map_aware_detailed_md_path = _write_text(
        output_dir / "map_aware_detailed_scenario_description.md",
        map_aware_detailed.to_markdown(request),
    )
    generation = generate_reusable_scene(
        request=request,
        detailed=map_aware_detailed,
        query=query,
        retrieval_result=selected,
        output_dir=output_dir,
        scenario_id=scenario_id,
        dt=dt,
    )
    status = "ok" if generation.trajectory_path else "unsupported_scenario"
    result = PipelineResult(
        request=request,
        scenario_id=scenario_id,
        status=status,
        output_dir=str(output_dir),
        expansion_source=expansion_meta.source,
        map_aware_expansion_source=map_expansion_meta.source,
        query_source=query_meta.source,
        maneuver_source="interaction_graph",
        primitive_composition_source="scene_fragment_composer",
        query=query.model_dump(mode="json"),
        selected_map=_selected_map_payload(selected, map_path),
        retrieval=_retrieval_report_payload(retrieval_report),
        generation=generation.model_dump(mode="json"),
        artifacts={
            "detailed_scenario_description_json": str(detailed_json_path),
            "detailed_scenario_description_md": str(detailed_md_path),
            "map_aware_detailed_scenario_description_json": str(map_aware_detailed_json_path),
            "map_aware_detailed_scenario_description_md": str(map_aware_detailed_md_path),
            "actor_role_plan_json": generation.actor_role_plan_path,
            "interaction_graph_json": generation.interaction_graph_path,
            "skill_retrieval_report_json": generation.skill_retrieval_report_path,
            "scene_fragments_json": generation.scene_fragments_path,
            "resource_allocation_report_json": generation.resource_allocation_report_path,
            "primitive_style_report_json": generation.primitive_style_report_path,
            "temporal_visualization_png": generation.temporal_visualization_path,
        },
        unsupported_reason=generation.unsupported_reason,
        llm_trace=_llm_trace_payload(stage_runner),
        errors=[*errors, *[error for error in [expansion_meta.error, query_meta.error, map_expansion_meta.error] if error]],
    )
    _write_json(output_dir / "pipeline_report.json", result.model_dump(mode="json"))
    return result


def _apply_risk_override(
    query: ScenarioQuery,
    detailed: DetailedScenarioDescription,
    override: dict[str, Any] | None,
) -> tuple[ScenarioQuery, DetailedScenarioDescription]:
    if not override:
        return query, detailed
    risk = query.risk_requirements.model_copy()
    risk_updates: dict[str, Any] = {}
    for key in ["target_ttc", "min_distance", "collision_expected"]:
        if key in override and override[key] is not None:
            risk_updates[key] = override[key]
    if risk_updates:
        risk = risk.model_copy(update=risk_updates)
        query = query.model_copy(update={"risk_requirements": risk})
    detailed_updates: dict[str, Any] = {}
    if "collision_expected" in risk_updates:
        detailed_updates["collision_expected"] = bool(risk_updates["collision_expected"])
    if detailed_updates:
        detailed = detailed.model_copy(update=detailed_updates)
    return query, detailed


def _generate_maps_for_query(
    query: ScenarioQuery,
    maps_root: str | Path,
    map_constraints: MapGenerationConstraints | None = None,
) -> list[str]:
    constraints = map_constraints or extract_map_generation_constraints(query)
    if constraints.road_type:
        road_type = constraints.road_type
    elif query.required_road_types:
        road_type = query.required_road_types[0]
    else:
        return ["No required road type was available for map generation."]
    variant_count = _next_variant_count(maps_root, road_type)
    command = [
        sys.executable,
        str(PROJECT_ROOT / "scripts" / "generate_synthetic_clean_maps.py"),
        "--maps-root",
        str(maps_root),
        "--only",
        road_type,
        "--variant-count",
        str(variant_count),
    ]
    command.extend(_map_generation_constraint_args(road_type, constraints))
    try:
        completed = subprocess.run(command, cwd=PROJECT_ROOT, text=True, capture_output=True, timeout=180, check=False)
    except Exception as exc:  # pragma: no cover - only used for missing-map recovery.
        return [f"Map generation failed: {exc}"]
    if completed.returncode != 0:
        return [f"Map generation command failed: {completed.stderr.strip() or completed.stdout.strip()}"]
    return []


def _map_constraints_from_override(
    query: ScenarioQuery,
    override: dict[str, Any] | MapGenerationConstraints | None,
) -> MapGenerationConstraints:
    base = extract_map_generation_constraints(query)
    if not override and len(query.required_road_types) == 1 and query.required_road_types[0] != base.road_type:
        return MapGenerationConstraints(
            road_type=query.required_road_types[0],
            equal_three_way_angle_deg=base.equal_three_way_angle_deg,
            t_angles_deg=base.t_angles_deg,
            four_way_bearings_deg=base.four_way_bearings_deg,
            roundabout_bearings_deg=base.roundabout_bearings_deg,
            roundabout_lanes=base.roundabout_lanes,
            lanes_per_direction=base.lanes_per_direction,
            bidirectional_total_lanes=base.bidirectional_total_lanes,
        )
    if isinstance(override, MapGenerationConstraints):
        return override
    if not override:
        return base

    road_type = override.get("road_type") or base.road_type or (query.required_road_types[0] if query.required_road_types else None)
    t_angles = _constraint_tuple(override.get("t_angles_deg")) or base.t_angles_deg
    four_way_bearings = _constraint_tuple(override.get("four_way_bearings_deg")) or base.four_way_bearings_deg
    roundabout_bearings = _constraint_tuple(override.get("roundabout_bearings_deg")) or base.roundabout_bearings_deg
    has_explicit_bearings = any(
        key in override
        for key in ("t_angles_deg", "four_way_bearings_deg", "roundabout_bearings_deg")
    )
    equal_three_way_angle = (
        _constraint_float(override.get("equal_three_way_angle_deg"))
        if "equal_three_way_angle_deg" in override
        else (None if has_explicit_bearings else base.equal_three_way_angle_deg)
    )
    return MapGenerationConstraints(
        road_type=str(road_type) if road_type else None,
        equal_three_way_angle_deg=equal_three_way_angle,
        t_angles_deg=t_angles,
        four_way_bearings_deg=four_way_bearings,
        roundabout_bearings_deg=roundabout_bearings,
        roundabout_lanes=_constraint_int(override.get("roundabout_lanes")) or base.roundabout_lanes,
        lanes_per_direction=_constraint_int(override.get("lanes_per_direction")) or base.lanes_per_direction,
        bidirectional_total_lanes=_constraint_int(override.get("bidirectional_total_lanes")) or base.bidirectional_total_lanes,
    )


def _constraint_tuple(value: Any) -> tuple[float, ...] | None:
    if value is None:
        return None
    if isinstance(value, tuple):
        return tuple(float(item) for item in value)
    if isinstance(value, list):
        return tuple(float(item) for item in value)
    return None


def _constraint_int(value: Any) -> int | None:
    if value is None:
        return None
    return int(value)


def _constraint_float(value: Any) -> float | None:
    if value is None:
        return None
    return float(value)


def _map_generation_constraint_args(road_type: str, constraints) -> list[str]:
    args: list[str] = []
    if road_type == "t_intersection":
        if constraints.t_angles_deg:
            args.extend(["--t-angles", ",".join(f"{value:g}" for value in constraints.t_angles_deg)])
            args.extend(["--naturalness", "0.0"])
        if constraints.lanes_per_direction:
            args.extend(["--three-way-lanes", str(constraints.lanes_per_direction)])
    elif road_type == "four_way_intersection":
        if getattr(constraints, "four_way_bearings_deg", None):
            args.extend(["--four-way-bearings", ",".join(f"{value:g}" for value in constraints.four_way_bearings_deg)])
            args.extend(["--naturalness", "0.0"])
        if constraints.lanes_per_direction:
            args.extend(["--four-way-lanes", str(constraints.lanes_per_direction)])
    elif road_type == "roundabout":
        if getattr(constraints, "roundabout_bearings_deg", None):
            args.extend(["--roundabout-bearings", ",".join(f"{value:g}" for value in constraints.roundabout_bearings_deg)])
            args.extend(["--naturalness", "0.0"])
        roundabout_lanes = getattr(constraints, "roundabout_lanes", None) or constraints.lanes_per_direction
        if roundabout_lanes:
            args.extend(["--roundabout-lanes", str(roundabout_lanes)])
    return args


def _next_variant_count(maps_root: str | Path, road_type: str) -> int:
    road_dir = Path(maps_root) / road_type
    if not road_dir.exists():
        return 1
    prefix = f"generated_{road_type}_"
    max_index = 0
    for child in road_dir.iterdir():
        if not child.is_dir() or not child.name.startswith(prefix):
            continue
        suffix = child.name.removeprefix(prefix)
        if suffix.isdigit():
            max_index = max(max_index, int(suffix))
    return max(1, max_index + 1)


def _retrieval_report_payload(report: RetrievalReport) -> dict[str, Any]:
    return {
        "query": report.query.model_dump(mode="json"),
        "results": [
            {
                "map_id": item.map_info.map_id,
                "road_type": item.map_info.road_type,
                "score": item.score.model_dump(mode="json"),
                "routes": [route.model_dump(mode="json") for route in item.route_candidates],
                "conflict_points": item.conflict_points,
            }
            for item in report.results
        ],
        "failures": [failure.model_dump(mode="json") for failure in report.failures[:20]],
    }


def _selected_map_payload(result: RetrievalResult, map_path: Path) -> dict[str, Any]:
    return {
        "map_id": result.map_info.map_id,
        "road_type": result.map_info.road_type,
        "map_info_path": str(map_path),
        "bev_image": result.map_info.files.bev_image,
        "tags": result.map_info.tags,
    }


def _llm_trace_payload(stage_runner: LLMStageRunner | None) -> list[dict[str, Any]]:
    if stage_runner is None:
        return []
    return [result.summary() for result in stage_runner.results]


def _scenario_id_from_request(request: str) -> str:
    normalized = re.sub(r"[^0-9A-Za-z_]+", "_", request.strip().lower()).strip("_")
    if not normalized:
        normalized = "scenario"
    digest = hashlib.sha1(request.encode("utf-8")).hexdigest()[:8]
    return f"llm_{normalized[:40]}_{digest}"


def _planning_text(request: str, detailed_description: str) -> str:
    if not detailed_description or detailed_description.strip() == request.strip():
        return request
    return f"{request}\n\nExpanded scenario description:\n{detailed_description}"


def _write_json(path: str | Path, payload: dict[str, Any]) -> Path:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    return target


def _write_text(path: str | Path, text: str) -> Path:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(text, encoding="utf-8")
    return target
