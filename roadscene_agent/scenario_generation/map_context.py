"""Build compact map context for Agent/Skill consumption."""

from __future__ import annotations

from pydantic import BaseModel, Field

from roadscene_agent.road_rag.schemas import Lane, MapInfo
from roadscene_agent.scenario_generation.geometry import directions_dot, mean_polyline_distance, polyline_length


class LaneSummary(BaseModel):
    lane_id: str
    lane_type: str
    length: float
    direction_group: str
    tags: list[str] = Field(default_factory=list)


class MapContext(BaseModel):
    map_id: str
    road_type: str
    tags: list[str]
    lane_summary: list[LaneSummary]
    candidate_pairs: list[dict[str, object]] = Field(default_factory=list)


def build_map_context(map_info: MapInfo) -> MapContext:
    lane_summary = [
        LaneSummary(
            lane_id=lane.lane_id,
            lane_type=lane.lane_type,
            length=round(polyline_length(lane.centerline), 3),
            direction_group=infer_direction_group(lane),
            tags=lane.tags,
        )
        for lane in map_info.lanes
    ]
    return MapContext(
        map_id=map_info.map_id,
        road_type=map_info.road_type,
        tags=map_info.tags,
        lane_summary=lane_summary,
        candidate_pairs=opposing_lane_pairs(map_info),
    )


def infer_direction_group(lane: Lane) -> str:
    lower = lane.lane_id.lower()
    if any(token in lower for token in ["forward", "eastbound", "_out"]):
        return "forward"
    if any(token in lower for token in ["backward", "westbound", "_in"]):
        return "backward"
    return "unknown"


def opposing_lane_pairs(map_info: MapInfo) -> list[dict[str, object]]:
    pairs: list[dict[str, object]] = []
    lanes = map_info.lanes
    for first_index, first in enumerate(lanes):
        for second in lanes[first_index + 1 :]:
            dot = directions_dot(first.centerline, second.centerline)
            if dot > -0.5:
                continue
            pairs.append(
                {
                    "lane_a": first.lane_id,
                    "lane_b": second.lane_id,
                    "mean_distance": round(mean_polyline_distance(first.centerline, second.centerline), 3),
                    "direction_dot": round(dot, 3),
                }
            )
    return sorted(pairs, key=lambda item: float(item["mean_distance"]))
