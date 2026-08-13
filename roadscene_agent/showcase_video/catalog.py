"""Frozen showcase case catalog and artifact loading."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from roadscene_agent.road_rag.schemas import MapInfo
from roadscene_agent.semantic_trajectory_generation.schemas import (
    AnchorPlan,
    TimedTrajectory,
    ValidationReport,
    XYPath,
)

from .models import ShowcaseCaseSpec, validate_unique_cases


REPO_ROOT = Path(__file__).resolve().parents[2]


@dataclass(frozen=True)
class ShowcaseCaseBundle:
    spec: ShowcaseCaseSpec
    source_dir: Path
    map_info: MapInfo
    xy_path: XYPath
    timed: TimedTrajectory
    anchor_plan: AnchorPlan
    validation: ValidationReport
    case_report: dict[str, Any]
    pipeline_report: dict[str, Any]
    interaction_graph: dict[str, Any]
    actor_role_plan: dict[str, Any]


def default_showcase_cases() -> list[ShowcaseCaseSpec]:
    specs = [
        ShowcaseCaseSpec(
            case_id="smoke_multi_lane_straight_lane_change",
            terrain="multi_lane_straight",
            interaction_label="Lane-change overtake near-miss",
        ),
        ShowcaseCaseSpec(
            case_id="smoke_freeway_cut_in",
            terrain="freeway_mainline",
            interaction_label="Highway cut-in",
        ),
        ShowcaseCaseSpec(
            case_id="smoke_ramp_merge",
            terrain="freeway_ramp",
            interaction_label="Ramp merge conflict",
        ),
        ShowcaseCaseSpec(
            case_id="smoke_four_way_left_turn",
            terrain="four_way_intersection",
            interaction_label="Left-turn near-miss",
        ),
        ShowcaseCaseSpec(
            case_id="smoke_t_intersection_turn_collision",
            terrain="t_intersection",
            interaction_label="Turn versus cross traffic",
        ),
        ShowcaseCaseSpec(
            case_id="smoke_curve_opposite_intrusion",
            terrain="curve_road",
            interaction_label="Opposite-direction intrusion",
        ),
        ShowcaseCaseSpec(
            case_id="full_roundabout_background",
            terrain="roundabout",
            interaction_label="Roundabout entry merge",
        ),
        ShowcaseCaseSpec(
            case_id="smoke_y_120_turn_crossing",
            terrain="y_intersection_120",
            interaction_label="120-degree branch crossing",
        ),
        ShowcaseCaseSpec(
            case_id="smoke_y_asymmetric_turn_collision",
            terrain="y_intersection_asymmetric",
            interaction_label="Asymmetric-Y oblique interaction",
        ),
    ]
    validate_unique_cases(specs)
    return specs


def _json(path: Path) -> dict[str, Any]:
    if not path.exists():
        raise FileNotFoundError(f"required showcase artifact not found: {path}")
    return json.loads(path.read_text(encoding="utf-8"))


def _model(path: Path, model_type):
    if not path.exists():
        raise FileNotFoundError(f"required showcase artifact not found: {path}")
    return model_type.model_validate_json(path.read_text(encoding="utf-8"))


def load_case_bundle(spec: ShowcaseCaseSpec) -> ShowcaseCaseBundle:
    source_root = Path(spec.source_root)
    if not source_root.is_absolute():
        source_root = REPO_ROOT / source_root
    source_dir = source_root / spec.case_id
    pipeline_report = _json(source_dir / "pipeline_report.json")
    map_info_path = Path(pipeline_report["selected_map"]["map_info_path"])
    if not map_info_path.is_absolute():
        map_info_path = REPO_ROOT / map_info_path

    return ShowcaseCaseBundle(
        spec=spec,
        source_dir=source_dir,
        map_info=_model(map_info_path, MapInfo),
        xy_path=_model(source_dir / "scenario" / "XYPath.json", XYPath),
        timed=_model(source_dir / "scenario" / "trajectory.json", TimedTrajectory),
        anchor_plan=_model(source_dir / "scenario" / "AnchorPlan.json", AnchorPlan),
        validation=_model(source_dir / "scenario" / "validation_report.json", ValidationReport),
        case_report=_json(source_dir / "case_report.json"),
        pipeline_report=pipeline_report,
        interaction_graph=_json(source_dir / "interaction_graph.json"),
        actor_role_plan=_json(source_dir / "actor_role_plan.json"),
    )
