"""Candidate search and immutable master-scenario selection."""

from __future__ import annotations

import json
import shutil
from collections import Counter
from pathlib import Path

from roadscene_agent.paper_showcase.models import (
    CandidateEvaluation,
    CandidateMetrics,
    CandidateParameters,
    HardGateResult,
    MasterScenarioManifest,
    ScoreBreakdown,
    ShowcaseSearchConfig,
    canonical_hash,
)
from roadscene_agent.paper_showcase.scenario import (
    BASELINE_MAP,
    build_showcase_plan,
    generate_candidate_parameters,
    load_showcase_context,
)
from roadscene_agent.paper_showcase.scoring import (
    collect_candidate_metrics,
    estimate_composition_inputs,
    evaluate_hard_gate,
    score_candidate,
)
from roadscene_agent.road_rag.schemas import MapInfo, RetrievalResult
from roadscene_agent.semantic_trajectory_generation.composer.primitive_composer import (
    compose_primitive_scenario,
)


def execute_candidate(
    parameters: CandidateParameters,
    config: ShowcaseSearchConfig,
    map_info: MapInfo,
    retrieval: RetrievalResult,
) -> CandidateEvaluation:
    candidate_dir = config.output_dir / "candidates" / parameters.candidate_id / "scenario"
    try:
        result = compose_primitive_scenario(
            scenario_id=f"paper_showcase_{parameters.candidate_id}",
            output_dir=candidate_dir,
            map_info=map_info,
            retrieval_result=retrieval,
            plan=build_showcase_plan(parameters),
        )
        metrics = collect_candidate_metrics(
            trajectory_path=result.trajectory_path,
            xy_path_path=result.xy_path_path,
            validation_path=result.validation_report_path,
            composer_report_path=result.primitive_composer_report_path,
            map_info_path=str(BASELINE_MAP),
            requested_arrival_delta=parameters.arrival_delta,
        )
        gate = evaluate_hard_gate(metrics, config)
        overlaps, margin = estimate_composition_inputs(result.xy_path_path, str(BASELINE_MAP))
        score = score_candidate(metrics, label_overlap_count=overlaps, path_margin_px=margin)
    except Exception as exc:
        metrics = CandidateMetrics(arrival_delta_s=parameters.arrival_delta)
        gate = HardGateResult(
            passed=False,
            reasons=[f"generation_error:{type(exc).__name__}:{exc}"],
        )
        score = ScoreBreakdown()
    return CandidateEvaluation(
        parameters=parameters,
        output_dir=str(candidate_dir),
        metrics=metrics,
        gate=gate,
        score=score,
    )


def select_best_candidate(evaluations: list[CandidateEvaluation]) -> CandidateEvaluation:
    passing = [item for item in evaluations if item.gate.passed]
    if not passing:
        reason_counts = Counter(reason for item in evaluations for reason in item.gate.reasons)
        raise RuntimeError(f"No paper-showcase candidate passed hard gates: {dict(reason_counts)}")
    return max(passing, key=lambda item: item.score.total)


def refine_parameters(best: CandidateParameters, round_index: int) -> list[CandidateParameters]:
    deltas = (-0.08, -0.04, 0.04, 0.08)
    return [
        best.model_copy(
            update={
                "candidate_id": f"refine_{round_index}_{index}",
                "arrival_delta": round(min(0.5, max(0.2, best.arrival_delta + delta)), 3),
                "risk_speed": round(max(6.5, best.risk_speed - delta * 3.0), 2),
            }
        )
        for index, delta in enumerate(deltas)
    ]


def freeze_master_candidate(
    selected: CandidateEvaluation,
    config: ShowcaseSearchConfig,
    map_info: MapInfo,
) -> MasterScenarioManifest:
    source_dir = Path(selected.output_dir)
    master_dir = config.output_dir / "master"
    if master_dir.exists():
        shutil.rmtree(master_dir)
    master_dir.mkdir(parents=True)
    filenames = [
        "primitive_composition_plan.json",
        "primitive_composer_report.json",
        "primitive_style_report.json",
        "AnchorPlan.json",
        "FrenetPath.json",
        "XYPath.json",
        "interaction_timing_policy.json",
        "trajectory.json",
        "validation_report.json",
    ]
    for filename in filenames:
        shutil.copy2(source_dir / filename, master_dir / filename)
    map_path = master_dir / "map_info.json"
    map_path.write_text(map_info.model_dump_json(indent=2), encoding="utf-8")

    xy_path = json.loads((master_dir / "XYPath.json").read_text(encoding="utf-8"))
    trajectory = json.loads((master_dir / "trajectory.json").read_text(encoding="utf-8"))
    all_points = [point for lane in map_info.lanes for point in lane.centerline]
    all_points.extend(
        (point["x"], point["y"])
        for actor in xy_path["actors"]
        for point in actor["points"]
    )
    min_x = min(point[0] for point in all_points)
    max_x = max(point[0] for point in all_points)
    min_y = min(point[1] for point in all_points)
    max_y = max(point[1] for point in all_points)
    padding = 0.08 * max(max_x - min_x, max_y - min_y)
    hashed_files = [
        "map_info.json",
        "primitive_composition_plan.json",
        "AnchorPlan.json",
        "XYPath.json",
        "trajectory.json",
        "validation_report.json",
    ]
    hashes = {
        filename: canonical_hash(json.loads((master_dir / filename).read_text(encoding="utf-8")))
        for filename in hashed_files
    }
    manifest = MasterScenarioManifest(
        scenario_id=trajectory["scenario_id"],
        selected_candidate_id=selected.parameters.candidate_id,
        source_map_id=map_info.map_id,
        source_map_info_path=str(BASELINE_MAP),
        seed=config.seed,
        actor_ids=[actor["actor_id"] for actor in trajectory["actors"]],
        core_actor_ids=["ego", "npc_attack"],
        camera_bounds=(min_x - padding, min_y - padding, max_x + padding, max_y + padding),
        shared_hashes=hashes,
        selected_metrics=selected.metrics,
        selected_score=selected.score,
    )
    (config.output_dir / "master_scenario_manifest.json").write_text(
        manifest.model_dump_json(indent=2), encoding="utf-8"
    )
    return manifest


def verify_master_hashes(master_dir: Path, expected: dict[str, str]) -> list[str]:
    mismatches: list[str] = []
    for filename, expected_hash in expected.items():
        value = json.loads((master_dir / filename).read_text(encoding="utf-8"))
        if canonical_hash(value) != expected_hash:
            mismatches.append(filename)
    return mismatches


def _write_selection_report(
    config: ShowcaseSearchConfig,
    evaluations: list[CandidateEvaluation],
    selected: CandidateEvaluation | None,
) -> Path:
    report = {
        "search_config": config.model_dump(mode="json"),
        "candidate_count": len(evaluations),
        "passing_count": sum(item.gate.passed for item in evaluations),
        "selected_candidate_id": selected.parameters.candidate_id if selected else None,
        "automatic_selected_candidate_id": selected.parameters.candidate_id if selected else None,
        "manual_override": False,
        "manual_override_reason": "",
        "rejection_summary": dict(
            Counter(reason for item in evaluations for reason in item.gate.reasons)
        ),
        "evaluations": [item.model_dump(mode="json") for item in evaluations],
    }
    target = config.output_dir / "showcase_selection_report.json"
    target.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    return target


def search_showcase_master(
    config: ShowcaseSearchConfig,
) -> tuple[MasterScenarioManifest, list[CandidateEvaluation]]:
    map_info, retrieval = load_showcase_context()
    config.output_dir.mkdir(parents=True, exist_ok=True)
    evaluations = [
        execute_candidate(parameters, config, map_info, retrieval)
        for parameters in generate_candidate_parameters(config)
    ]
    _write_selection_report(config, evaluations, selected=None)
    best = select_best_candidate(evaluations)
    for round_index in range(config.max_refinement_rounds):
        refined = [
            execute_candidate(parameters, config, map_info, retrieval)
            for parameters in refine_parameters(best.parameters, round_index)
        ]
        evaluations.extend(refined)
        passing = [item for item in refined if item.gate.passed]
        if not passing:
            continue
        challenger = max(passing, key=lambda item: item.score.total)
        if challenger.score.total >= best.score.total + 0.5:
            best = challenger
    manifest = freeze_master_candidate(best, config, map_info)
    _write_selection_report(config, evaluations, selected=best)
    return manifest, evaluations
