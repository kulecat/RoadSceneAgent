"""Typed configuration and output models for showcase videos."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

from roadscene_agent.semantic_trajectory_generation.schemas import TimedTrajectory


class ShowcaseCaseSpec(BaseModel):
    case_id: str
    terrain: str
    interaction_label: str
    duration_s: float = 10.0
    fps: int = 24
    canvas_size: tuple[int, int] = (1920, 1080)
    source_root: str = "outputs/experiments/full_mock_v15/cases"


class RenderVariant(BaseModel):
    variant_id: str
    zoom: float = 1.0
    time_padding_s: float = 0.6
    trail_s: float = 2.0
    annotation_density: str = "compact"


class VideoArtifact(BaseModel):
    case_id: str
    terrain: str
    source_case: str
    status: str
    video_path: str
    poster_path: str
    duration_s: float
    fps: int
    measured_metrics: dict[str, object] = Field(default_factory=dict)
    tuning_parameters: dict[str, object] = Field(default_factory=dict)
    validation_summary: dict[str, object] = Field(default_factory=dict)


class OutcomeVariant(BaseModel):
    outcome: Literal["collision", "near_miss"]
    timed: TimedTrajectory
    event_time: float
    center_distance_m: float
    obb_clearance_m: float
    first_contact: bool
    tuning_parameters: dict[str, object] = Field(default_factory=dict)


def validate_unique_cases(specs: list[ShowcaseCaseSpec]) -> None:
    case_ids: set[str] = set()
    terrains: set[str] = set()
    for spec in specs:
        if spec.case_id in case_ids:
            raise ValueError(f"duplicate case_id: {spec.case_id}")
        if spec.terrain in terrains:
            raise ValueError(f"duplicate terrain: {spec.terrain}")
        case_ids.add(spec.case_id)
        terrains.add(spec.terrain)
