"""Pipeline report schemas."""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field


class PipelineResult(BaseModel):
    request: str
    scenario_id: str
    status: str
    output_dir: str
    expansion_source: str | None = None
    map_aware_expansion_source: str | None = None
    query_source: str
    maneuver_source: str | None = None
    primitive_composition_source: str | None = None
    query: dict[str, Any] = Field(default_factory=dict)
    selected_map: dict[str, Any] = Field(default_factory=dict)
    retrieval: dict[str, Any] = Field(default_factory=dict)
    generation: dict[str, Any] = Field(default_factory=dict)
    artifacts: dict[str, Any] = Field(default_factory=dict)
    llm_trace: list[dict[str, Any]] = Field(default_factory=list)
    unsupported_reason: str | None = None
    errors: list[str] = Field(default_factory=list)
