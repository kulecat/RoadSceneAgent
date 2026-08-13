"""Typed data exchanged by the publication showcase workflow."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, Field


def canonical_json(value: Any) -> str:
    if isinstance(value, BaseModel):
        value = value.model_dump(mode="json")
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def canonical_hash(value: Any) -> str:
    return hashlib.sha256(canonical_json(value).encode("utf-8")).hexdigest()


class ShowcaseSearchConfig(BaseModel):
    candidate_count: int = Field(default=48, ge=4, le=200)
    seed: int = 20260704
    max_refinement_rounds: int = Field(default=5, ge=0, le=5)
    min_distance_range_m: tuple[float, float] = (0.8, 1.5)
    display_ttc_range_s: tuple[float, float] = (0.8, 1.2)
    arrival_delta_range_s: tuple[float, float] = (0.2, 0.5)
    output_dir: Path = Path("outputs/paper_showcase/four_way_near_miss")


class CandidateParameters(BaseModel):
    candidate_id: str
    ego_speed: float
    risk_speed: float
    arrival_delta: float
    target_min_distance: float
    background_speeds: list[float]
    background_route_rotation: int = Field(default=0, ge=0, le=2)


class CandidateMetrics(BaseModel):
    validation_passed: bool = False
    collision: bool = False
    min_distance_m: float = 999.0
    display_ttc_s: float = 999.0
    closest_time_s: float = 0.0
    arrival_delta_s: float = 0.0
    lane_departure: bool = False
    max_curvature: float = 0.0
    max_lateral_acc: float = 0.0
    core_routes_forward: bool = False
    all_routes_forward: bool = False
    distinct_core_approaches: bool = False
    closest_to_anchor_m: float = 999.0
    max_speed_jump_mps: float = 0.0
    max_position_jump_m: float = 0.0
    background_collision_count: int = 0
    background_maneuver_count: int = 0


class HardGateResult(BaseModel):
    passed: bool
    reasons: list[str] = Field(default_factory=list)


class ScoreBreakdown(BaseModel):
    interaction_quality: float = 0.0
    composition_quality: float = 0.0
    semantic_clarity: float = 0.0
    background_quality: float = 0.0
    total: float = 0.0


class CandidateEvaluation(BaseModel):
    parameters: CandidateParameters
    output_dir: str
    metrics: CandidateMetrics
    gate: HardGateResult
    score: ScoreBreakdown


class MasterScenarioManifest(BaseModel):
    scenario_id: str
    selected_candidate_id: str
    source_map_id: str
    source_map_info_path: str
    seed: int
    actor_ids: list[str]
    core_actor_ids: list[str]
    camera_bounds: tuple[float, float, float, float]
    shared_hashes: dict[str, str]
    selected_metrics: CandidateMetrics
    selected_score: ScoreBreakdown


class ShowcaseLayerConfig(BaseModel):
    panel_id: Literal["a", "b", "c", "d"]
    show_roles: bool = True
    show_interaction_graph: bool = False
    show_scene_fragments: bool = False
    show_spatial_paths: bool = False
    show_anchors: bool = False
    show_timing: bool = False
    show_risk_metrics: bool = False
    show_validation: bool = False


class RenderedPanel(BaseModel):
    panel_id: Literal["a", "b", "c", "d"]
    image_path: Path
    camera_hash: str
    master_hash: str
    visible_layers: list[str]


class ShowcaseArtifacts(BaseModel):
    output_dir: str
    manifest_path: str
    selection_report_path: str
    panel_paths: dict[str, str]
    figure_svg_path: str
    figure_png_path: str
    caption_path: str
