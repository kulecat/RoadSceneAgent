"""Plan safe background traffic fragments."""

from __future__ import annotations

from roadscene_agent.semantic_trajectory_generation.reuse.schemas import ActorRolePlan, SceneFragment, OccupiedRegion


def plan_background_fragments(
    scenario_id: str,
    background_actor_ids: list[str],
    start_index: int = 1,
    road_type: str | None = None,
) -> list[SceneFragment]:
    fragments: list[SceneFragment] = []
    groups = _pack_background_groups(background_actor_ids)
    for index, group in enumerate(groups, start=start_index):
        skill_name = _skill_for_group_size(len(group))
        fragments.append(
            SceneFragment(
                fragment_id=f"frag_bg_{index}",
                skill_name=skill_name,
                fragment_type="background",
                actors=group,
                route_sources={
                    actor_id: _route_source_for_background(index, actor_offset, road_type)
                    for actor_offset, actor_id in enumerate(group)
                },
                occupied_region=OccupiedRegion(
                    owner=f"frag_bg_{index}",
                    priority="background",
                    time_range=(8.0 + index * 1.5, 16.0 + index * 1.5),
                ),
                primitive_plan={
                    "behavior": "route_follow",
                    "safe_background": True,
                    "group_size": len(group),
                },
                timing_plan={"avoid_core_window": True},
                status="draft",
            )
        )
    return fragments


def _pack_background_groups(actor_ids: list[str]) -> list[list[str]]:
    groups: list[list[str]] = []
    remaining = list(actor_ids)
    while remaining:
        if len(remaining) >= 5:
            groups.append(remaining[:3])
            remaining = remaining[3:]
        elif len(remaining) == 4:
            groups.append(remaining[:2])
            groups.append(remaining[2:4])
            remaining = []
        elif len(remaining) == 3:
            groups.append(remaining[:3])
            remaining = []
        elif len(remaining) == 2:
            groups.append(remaining[:2])
            remaining = []
        else:
            groups.append(remaining[:1])
            remaining = []
    return groups


def _skill_for_group_size(size: int) -> str:
    if size >= 3:
        return "platoon_background"
    if size == 2:
        return "safe_following_pair"
    return "route_follow_single"


def _route_source_for_background(fragment_index: int, actor_offset: int, road_type: str | None) -> str:
    if road_type == "roundabout":
        route_cycle = [
            "unused_roundabout_enter_route",
            "unused_roundabout_circulate_route",
            "unused_roundabout_exit_route",
        ]
    elif road_type in {"t_intersection", "four_way_intersection"}:
        route_cycle = [
            "unused_straight_route",
            "retrieved_left_turn_route",
            "retrieved_right_turn_route",
        ]
    elif road_type == "freeway_ramp":
        route_cycle = [
            "unused_straight_route",
            "unused_merge_route",
            "unused_straight_route",
        ]
    elif road_type in {"multi_lane_straight", "freeway_mainline", "curve_road"}:
        route_cycle = [
            "unused_straight_route",
        ]
    else:
        route_cycle = [
            "unused_straight_route",
            "unused_turn_route",
            "unused_straight_route",
            "unused_turn_route",
        ]
    return route_cycle[(fragment_index + actor_offset - 1) % len(route_cycle)]
