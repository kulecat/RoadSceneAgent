"""Deprecated compatibility entry for the old module-2 demo generator."""

from __future__ import annotations

from pathlib import Path

from roadscene_agent.pipeline.orchestrator import run_llm_pipeline
from roadscene_agent.pipeline.report import PipelineResult


class ScenarioGenerationError(RuntimeError):
    pass


def generate_scenario(
    request: str,
    output_dir: str | Path,
    scenario_id: str | None = None,
    top_k: int = 3,
    dt: float = 0.1,
) -> PipelineResult:
    """Route legacy callers through the new InteractionGraph pipeline."""

    target = Path(output_dir)
    try:
        return run_llm_pipeline(
            request=request,
            output_root=target.parent if target.name else target,
            scenario_id=scenario_id or target.name,
            top_k=top_k,
            use_llm=False,
            generate_missing_maps=False,
            dt=dt,
        )
    except Exception as exc:  # pragma: no cover - compatibility wrapper.
        raise ScenarioGenerationError(str(exc)) from exc
