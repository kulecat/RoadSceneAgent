"""Compatibility wrappers for semantic trajectory generation.

New code should use ``roadscene_agent.semantic_trajectory_generation.reuse`` or
``roadscene_agent.pipeline.orchestrator.run_llm_pipeline``. The old
scenario-level skill generator has been removed.
"""

from __future__ import annotations

from pathlib import Path

from roadscene_agent.pipeline.orchestrator import run_llm_pipeline
from roadscene_agent.pipeline.report import PipelineResult


def generate_lane_change_overtake_risk(
    request: str,
    output_dir: str | Path,
    scenario_id: str = "lane_change_overtake_risk_demo",
    map_info_path: str | Path | None = None,
    dt: float = 0.1,
    **_unused,
) -> PipelineResult:
    """Deprecated compatibility wrapper.

    The implementation no longer calls a dedicated lane-change skill. It routes
    through the InteractionGraph + SceneFragment pipeline.
    """

    target = Path(output_dir)
    return run_llm_pipeline(
        request=request,
        output_root=target.parent if target.name else target,
        scenario_id=scenario_id or target.name,
        use_llm=False,
        generate_missing_maps=False,
        dt=dt,
    )
