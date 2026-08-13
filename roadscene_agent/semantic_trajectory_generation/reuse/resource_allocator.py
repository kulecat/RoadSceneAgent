"""Preliminary resource allocation for scene fragments."""

from __future__ import annotations

from roadscene_agent.road_rag.schemas import RetrievalResult
from roadscene_agent.semantic_trajectory_generation.reuse.schemas import (
    OccupiedRegion,
    ResourceAllocationReport,
    SceneFragment,
)


def allocate_resources(
    scenario_id: str,
    retrieval_result: RetrievalResult,
    fragments: list[SceneFragment],
) -> tuple[list[SceneFragment], ResourceAllocationReport]:
    reserved: list[OccupiedRegion] = []
    conflicts: list[dict[str, object]] = []
    core = next((fragment for fragment in fragments if fragment.fragment_type == "dangerous"), None)
    if core is not None:
        lanes = sorted({lane_id for route in retrieval_result.route_candidates for lane_id in route.lane_sequence})
        core.occupied_region.lanes = lanes
        core.occupied_region.conflict_points = retrieval_result.conflict_points[:1]
        core.occupied_region.time_range = core.occupied_region.time_range or (3.0, 7.0)
        reserved.append(core.occupied_region)

    background_index = 0
    for fragment in fragments:
        if fragment.fragment_type != "background":
            continue
        background_index += 1
        start = 8.0 + background_index * 1.5
        fragment.occupied_region.time_range = (start, start + 8.0)
        if core and _overlaps(fragment.occupied_region.time_range, core.occupied_region.time_range):
            conflicts.append(
                {
                    "fragment_id": fragment.fragment_id,
                    "reason": "background time range overlaps core interaction window",
                }
            )
        reserved.append(fragment.occupied_region)

    return fragments, ResourceAllocationReport(
        scenario_id=scenario_id,
        reserved_regions=reserved,
        background_assignments={
            actor_id: fragment.fragment_id
            for fragment in fragments
            if fragment.fragment_type == "background"
            for actor_id in fragment.actors
        },
        conflicts=conflicts,
        passed=not conflicts,
        notes=["core dangerous fragment receives the first interaction window; background starts after core window"],
    )


def _overlaps(first: tuple[float, float] | None, second: tuple[float, float] | None) -> bool:
    if first is None or second is None:
        return False
    return max(first[0], second[0]) < min(first[1], second[1])
