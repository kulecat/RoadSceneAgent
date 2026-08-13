"""Bind abstract maneuver roles to concrete lanes in MapInfo."""

from __future__ import annotations

from dataclasses import dataclass

from roadscene_agent.road_rag.schemas import Lane, MapInfo
from roadscene_agent.semantic_trajectory_generation.geometry.frenet import signed_lane_offset_at_s
from roadscene_agent.semantic_trajectory_generation.geometry.polyline import (
    compute_polyline_length,
    direction_vector,
)
from roadscene_agent.semantic_trajectory_generation.schemas import ActorBinding, ManeuverSpec, MapBinding


class MapBindingError(ValueError):
    pass


@dataclass(frozen=True)
class NeighborCandidate:
    ego_lane: Lane
    target_lane: Lane
    signed_offset: float
    route_length: float


def bind_lane_change_overtake_map(
    map_info: MapInfo,
    maneuver_spec: ManeuverSpec,
    min_lane_length: float = 90.0,
) -> MapBinding:
    if map_info.road_type != "multi_lane_straight":
        raise MapBindingError(f"lane_change_overtake_risk requires multi_lane_straight, got {map_info.road_type!r}.")
    if "same_direction" not in set(map_info.tags):
        raise MapBindingError("lane_change_overtake_risk requires a same-direction multi-lane map.")

    lanes = [lane for lane in map_info.lanes if compute_polyline_length(lane.centerline) >= min_lane_length]
    if len(lanes) < 2:
        raise MapBindingError(f"Need at least two lanes longer than {min_lane_length}m.")

    candidates = same_direction_left_neighbor_candidates(lanes)
    if not candidates:
        raise MapBindingError("No same-direction adjacent lane pair found.")

    candidate = choose_preferred_candidate(candidates)
    lane_width = abs(candidate.signed_offset)
    if not 2.6 <= lane_width <= 4.5:
        raise MapBindingError(f"Adjacent lane width looks invalid: {lane_width:.2f}m.")

    actor_bindings = [
        ActorBinding(
            actor_id="ego",
            role="lane_change_overtaking_vehicle",
            lane_ids=[candidate.ego_lane.lane_id, candidate.target_lane.lane_id],
            route_lanes=[candidate.ego_lane.lane_id, candidate.target_lane.lane_id],
        ),
        ActorBinding(
            actor_id="npc_front",
            role="slow_leading_vehicle",
            lane_ids=[candidate.ego_lane.lane_id],
            route_lanes=[candidate.ego_lane.lane_id],
        ),
        ActorBinding(
            actor_id="npc_attack",
            role="fast_approaching_vehicle",
            lane_ids=[candidate.target_lane.lane_id],
            route_lanes=[candidate.target_lane.lane_id],
        ),
    ]
    return MapBinding(
        scenario_id=maneuver_spec.scenario_id,
        map_id=map_info.map_id,
        road_type=map_info.road_type,
        lane_roles={
            "ego_start_lane": candidate.ego_lane.lane_id,
            "ego_target_lane": candidate.target_lane.lane_id,
            "front_vehicle_lane": candidate.ego_lane.lane_id,
            "attack_vehicle_lane": candidate.target_lane.lane_id,
        },
        actor_bindings=actor_bindings,
        lane_width=round(lane_width, 3),
        route_length=round(candidate.route_length, 3),
        binding_notes=[
            "selected same-direction left-neighbor pair",
            f"signed_target_offset={candidate.signed_offset:.3f}",
        ],
    )


def same_direction_left_neighbor_candidates(lanes: list[Lane]) -> list[NeighborCandidate]:
    candidates: list[NeighborCandidate] = []
    for ego in lanes:
        ego_direction = direction_vector(ego.centerline)
        ego_length = compute_polyline_length(ego.centerline)
        mid_s = ego_length * 0.5
        for target in lanes:
            if target.lane_id == ego.lane_id:
                continue
            target_direction = direction_vector(target.centerline)
            direction_dot = ego_direction[0] * target_direction[0] + ego_direction[1] * target_direction[1]
            if direction_dot < 0.92:
                continue
            target_length = compute_polyline_length(target.centerline)
            route_length = min(ego_length, target_length)
            signed_offset = signed_lane_offset_at_s(ego.centerline, target.centerline, min(mid_s, route_length))
            if signed_offset <= 0.0:
                continue
            if not 2.6 <= signed_offset <= 4.5:
                continue
            candidates.append(NeighborCandidate(ego, target, signed_offset, route_length))
    return candidates


def choose_preferred_candidate(candidates: list[NeighborCandidate]) -> NeighborCandidate:
    # Prefer an ego lane with one lane on the left and enough room ahead.
    return sorted(
        candidates,
        key=lambda item: (
            -item.route_length,
            abs(item.signed_offset - 3.2),
            item.ego_lane.lane_id,
        ),
    )[0]
