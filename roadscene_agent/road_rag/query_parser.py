"""Rule-based natural-language query parser for generated clean maps."""

from __future__ import annotations

import re

from roadscene_agent.road_rag.schemas import ActorRequirement, RiskRequirements, ScenarioQuery


def _contains_any(text: str, needles: list[str]) -> bool:
    return any(needle.lower() in text for needle in needles)


def _looks_like_background_flow(text: str) -> bool:
    return _contains_any(
        text,
        [
            "background flow",
            "\u80cc\u666f\u6d41",
            "\u80cc\u666f\u8f66\u6d41",
        ],
    )


def _background_flow_map_requirements(text: str) -> tuple[str, list[str], dict[str, object]]:
    if _contains_any(text, ["roundabout", "\u73af\u5c9b"]):
        return "roundabout", ["roundabout", "intersection"], {}
    if _contains_any(text, ["ramp", "merge", "\u531d\u9053", "\u5323\u9053", "\u6c47\u5165"]):
        return "freeway_ramp", ["freeway", "ramp", "merge"], {"has_ramp": True}
    if _contains_any(text, ["freeway mainline", "mainline", "highway mainline", "\u9ad8\u901f\u4e3b\u7ebf"]):
        return "freeway_mainline", ["freeway", "mainline", "multi_lane"], {}
    if _contains_any(text, ["curve", "curved", "\u5f2f\u9053", "\u5f2f\u8def"]):
        return "curve_road", ["curve"], {}
    if _contains_any(text, ["four-way", "four way", "\u56db\u5c94", "\u56db\u53c9"]):
        return "four_way_intersection", ["intersection", "four_way"], {"intersection_type": "four_way"}
    if _contains_any(text, ["t-intersection", "three-way", "y-intersection", "\u4e09\u5c94", "\u4e09\u53c9", "y \u5b57", "t \u5b57"]):
        return "t_intersection", ["intersection", "t_intersection", "three_way"], {"intersection_type": "t_intersection"}
    if _contains_any(text, ["multi lane", "multi-lane", "straight", "\u591a\u8f66\u9053", "\u76f4\u8def"]):
        return "multi_lane_straight", ["multi_lane", "straight"], {}
    return "", ["synthetic", "clean"], {}


def _looks_like_rear_end(text: str) -> bool:
    return _contains_any(
        text,
        [
            "rear-end",
            "rear end",
            "rearended",
            "rear-ended",
            "sudden brake",
            "suddenly brakes",
            "\u8ffd\u5c3e",
            "\u8ffd\u8fd1",
            "\u524d\u8f66\u51cf\u901f",
            "\u524d\u8f66\u7a81\u7136\u51cf\u901f",
        ],
    )


def _rear_end_map_requirements(text: str) -> tuple[str, list[str], dict[str, object], bool]:
    if _contains_any(text, ["freeway mainline", "mainline", "highway", "\u9ad8\u901f\u4e3b\u7ebf"]):
        return "freeway_mainline", ["freeway", "mainline", "multi_lane", "same_direction"], {}, True
    if _contains_any(text, ["curve", "curved", "\u5f2f\u9053", "\u5f2f\u8def"]):
        return "curve_road", ["curve", "same_direction"], {}, False
    return "multi_lane_straight", ["multi_lane", "straight", "same_direction"], {}, True


def _looks_like_roundabout_entry_merge(text: str) -> bool:
    has_roundabout = _contains_any(text, ["roundabout", "\u73af\u5c9b", "\u5165\u73af", "\u73af\u5185"])
    has_entry_or_merge = _contains_any(text, ["entry", "enter", "merge", "\u5165\u53e3", "\u6c47\u5165", "\u8fdb\u5165"])
    return has_roundabout and has_entry_or_merge


def _looks_like_four_way_crossing_conflict(text: str) -> bool:
    has_four_way = _contains_any(text, ["four-way", "four way", "\u56db\u5c94", "\u56db\u53c9", "鍥涘矓"])
    has_crossing = _contains_any(
        text,
        [
            "cross traffic",
            "cross-traffic",
            "crossing",
            "\u6a2a\u5411",
            "\u51b2\u7a81\u70b9",
            "\u4e2d\u5fc3\u51b2\u7a81\u70b9",
            "\u4ea4\u53c9",
            "妯悜",
            "啿绐佺偣",
        ],
    )
    return has_four_way and has_crossing


def _looks_like_y_close_conflict(text: str) -> bool:
    has_y = _contains_any(
        text,
        [
            "y-intersection",
            "y intersection",
            "y \u5b57",
            "y\u5b57",
            "\u4e09\u5c94",
            "\u4e09\u53c9",
            "Y 瀛",
            "涓夊矓",
        ],
    )
    has_close_conflict = _contains_any(
        text,
        [
            "\u6c47\u5408",
            "\u6c47\u5165",
            "\u659c\u5411",
            "\u4ea4\u53c9",
            "\u8fd1\u8ddd\u79bb",
            "\u8fd1\u5931\u8bef",
            "merge-like",
            "close crossing",
            "near miss",
            "姹囧悎",
            "杩戣窛",
            "浜ゅ弶",
        ],
    )
    return has_y and has_close_conflict


def _parse_ttc(text: str) -> float | None:
    patterns = [
        r"ttc\s*[=:]?\s*(\d+(?:\.\d+)?)",
        r"target_ttc\s*[=:]?\s*(\d+(?:\.\d+)?)",
        r"(\d+(?:\.\d+)?)\s*s\s*ttc",
        r"ttc\s*(\d+(?:\.\d+)?)\s*秒",
    ]
    for pattern in patterns:
        match = re.search(pattern, text, re.IGNORECASE)
        if match:
            return float(match.group(1))
    return None


def _collision_expectation(text: str) -> bool | None:
    if _contains_any(
        text,
        [
            "non-collision",
            "non collision",
            "without collision",
            "no collision",
            "avoid collision",
            "near miss",
            "near-miss",
            "不碰撞",
            "无碰撞",
            "避免碰撞",
            "近失误",
        ],
    ):
        return False
    if _contains_any(text, ["collision", "crash", "碰撞", "撞车", "相撞"]):
        return True
    return None


def parse_scenario_query(text: str) -> ScenarioQuery:
    """Parse a user request into a structured map retrieval query.

    The MVP intentionally uses deterministic rules instead of online LLM calls.
    The parser targets the clean synthetic map library under data/generated_maps.
    """

    normalized = text.lower().strip()
    ttc = _parse_ttc(normalized)
    collision_expected = _collision_expectation(normalized)

    risk = RiskRequirements(target_ttc=ttc, collision_expected=collision_expected)

    if _looks_like_background_flow(normalized):
        road_type, tags, topology = _background_flow_map_requirements(normalized)
        return ScenarioQuery(
            raw_text=text,
            scenario_type="background_flow",
            required_road_types=[road_type] if road_type else [],
            required_tags=tags,
            required_topology=topology,
            actor_requirements=[],
            risk_requirements=RiskRequirements(collision_expected=False),
            requires_conflict_point=False,
            semantic_text=f"{road_type or 'generic'} safe background traffic flow",
        )

    if _contains_any(normalized, ["右转", "右拐", "right turn"]) and _contains_any(
        normalized, ["追尾", "rear-end", "rear end", "rearended", "rear-ended"]
    ):
        return ScenarioQuery(
            raw_text=text,
            scenario_type="right_turn_rear_end",
            required_road_types=["four_way_intersection"],
            required_tags=["intersection", "four_way", "right_turn", "straight"],
            required_topology={"intersection_type": "four_way"},
            actor_requirements=[
                ActorRequirement(role="ego", maneuver="right_turn"),
                ActorRequirement(role="npc", maneuver="straight", relation="same_destination"),
            ],
            risk_requirements=RiskRequirements(
                target_ttc=ttc or 0.3,
                min_distance=0.3,
                collision_expected=True if collision_expected is None else collision_expected,
            ),
            semantic_text="right turn rear-end after intersection crossing vehicle from left to right",
        )

    if _looks_like_rear_end(normalized):
        road_type, tags, topology, default_collision = _rear_end_map_requirements(normalized)
        expected_collision = default_collision if collision_expected is None else collision_expected
        return ScenarioQuery(
            raw_text=text,
            scenario_type="rear_end_risk",
            required_road_types=[road_type],
            required_tags=tags,
            required_topology=topology,
            actor_requirements=[
                ActorRequirement(role="ego", maneuver="straight", relation="leading_vehicle"),
                ActorRequirement(role="npc", maneuver="straight", relation="same_lane_rear_vehicle"),
            ],
            risk_requirements=RiskRequirements(
                target_ttc=ttc or 0.5,
                min_distance=0.6 if expected_collision else 2.0,
                collision_expected=expected_collision,
            ),
            requires_conflict_point=False,
            semantic_text=f"{road_type} rear-end same-lane following risk",
        )

    if _looks_like_roundabout_entry_merge(normalized):
        return ScenarioQuery(
            raw_text=text,
            scenario_type="cut_in",
            required_road_types=["roundabout"],
            required_tags=["roundabout", "multi_lane", "cut_in", "same_direction", "adjacent_lane", "merge"],
            required_topology={"has_adjacent_lane": True},
            actor_requirements=[
                ActorRequirement(role="ego", maneuver="straight"),
                ActorRequirement(role="npc", maneuver="straight", relation="adjacent_lane"),
            ],
            risk_requirements=RiskRequirements(
                target_ttc=ttc or 1.2,
                min_distance=1.0,
                collision_expected=False if collision_expected is None else collision_expected,
            ),
            requires_conflict_point=False,
            semantic_text="roundabout entry merge modeled as executable adjacent-lane close interaction",
        )

    if _looks_like_four_way_crossing_conflict(normalized):
        return ScenarioQuery(
            raw_text=text,
            scenario_type="turn_conflict",
            required_road_types=["four_way_intersection"],
            required_tags=["intersection", "four_way", "left_turn", "straight"],
            required_topology={"intersection_type": "four_way"},
            actor_requirements=[
                ActorRequirement(role="ego", maneuver="left_turn"),
                ActorRequirement(role="npc", maneuver="straight", relation="cross_traffic"),
            ],
            risk_requirements=RiskRequirements(
                target_ttc=ttc or 0.8,
                min_distance=0.6,
                collision_expected=True if collision_expected is None else collision_expected,
            ),
            requires_conflict_point=True,
            semantic_text="four-way intersection crossing traffic conflict at center conflict point",
        )

    if _looks_like_y_close_conflict(normalized):
        return ScenarioQuery(
            raw_text=text,
            scenario_type="turn_conflict",
            required_road_types=["t_intersection"],
            required_tags=["intersection", "t_intersection", "three_way"],
            required_topology={"intersection_type": "t_intersection"},
            actor_requirements=[
                ActorRequirement(role="ego", maneuver="left_turn"),
                ActorRequirement(role="npc", maneuver="straight", relation="cross_traffic"),
            ],
            risk_requirements=RiskRequirements(
                target_ttc=ttc or 1.2,
                min_distance=1.2,
                collision_expected=False if collision_expected is None else collision_expected,
            ),
            requires_conflict_point=True,
            semantic_text="three-way y-intersection close crossing or merge-like conflict",
        )

    if _contains_any(normalized, ["环岛", "环形交叉口", "roundabout"]):
        if _contains_any(normalized, ["cut-in", "cut in", "切入", "插入", "出口", "驶出", "exit"]):
            return ScenarioQuery(
                raw_text=text,
                scenario_type="cut_in",
                required_road_types=["roundabout"],
                required_tags=[
                    "roundabout",
                    "multi_lane",
                    "cut_in",
                    "lane_change",
                    "same_direction",
                    "adjacent_lane",
                    "exit",
                ],
                required_topology={"has_adjacent_lane": True},
                actor_requirements=[
                    ActorRequirement(role="ego", maneuver="straight"),
                    ActorRequirement(role="npc", maneuver="straight", relation="adjacent_lane"),
                ],
                risk_requirements=RiskRequirements(
                    target_ttc=ttc or 1.2,
                    min_distance=1.0,
                    collision_expected=False if collision_expected is None else collision_expected,
                ),
                semantic_text="roundabout exit cut-in adjacent lane same direction",
            )
        return ScenarioQuery(
            raw_text=text,
            scenario_type="roundabout_merge_conflict",
            required_road_types=["roundabout"],
            required_tags=["roundabout", "merge", "yield", "intersection"],
            required_topology={"has_merge_area": True},
            actor_requirements=[
                ActorRequirement(role="ego", maneuver="straight"),
                ActorRequirement(role="npc", maneuver="right_turn", relation="merge"),
            ],
            risk_requirements=risk,
            semantic_text="roundabout yield merge conflict circular intersection",
        )

    if _contains_any(normalized, ["无保护左转", "左转冲突", "左转与对向", "left turn", "unprotected left"]):
        return ScenarioQuery(
            raw_text=text,
            scenario_type="left_turn_conflict",
            required_road_types=["four_way_intersection", "t_intersection"],
            required_tags=["intersection", "left_turn", "opposite_straight"],
            required_topology={
                "has_left_turn_lane": True,
                "has_opposite_straight_lane": True,
            },
            actor_requirements=[
                ActorRequirement(role="ego", maneuver="left_turn"),
                ActorRequirement(role="npc", maneuver="straight", relation="opposite_direction"),
            ],
            risk_requirements=risk,
            requires_conflict_point=True,
            semantic_text="unprotected left turn conflict opposite straight intersection",
        )

    if _contains_any(normalized, ["匝道", "汇入", "并入", "merge", "ramp", "on-ramp", "off-ramp"]):
        return ScenarioQuery(
            raw_text=text,
            scenario_type="merge_conflict",
            required_road_types=["freeway_ramp"],
            required_tags=["ramp", "merge"],
            required_topology={"has_merge_area": True, "has_ramp": True},
            actor_requirements=[
                ActorRequirement(role="ego", maneuver="straight"),
                ActorRequirement(role="npc", maneuver="merge", relation="same_direction"),
            ],
            risk_requirements=risk,
            semantic_text="freeway ramp merge conflict same direction mainline",
        )

    if _contains_any(normalized, ["对向", "逆向", "双向", "会车", "越线", "侵入", "opposite", "oncoming"]):
        required_tags = ["bidirectional", "opposite_direction"]
        required_road_types = ["multi_lane_straight", "curve_road"]
        semantic_parts = ["bidirectional opposite direction oncoming conflict"]

        if _contains_any(normalized, ["弯道", "弯路", "曲线", "curve", "curved"]):
            required_tags.append("curve")
            required_road_types = ["curve_road"]
            semantic_parts.append("curve road")
        wants_undivided = _contains_any(normalized, ["无隔离", "无中央隔离", "无隔离带", "undivided"])
        wants_divided = _contains_any(normalized, ["中央隔离", "隔离带", "median", "divided"]) and not wants_undivided
        if wants_undivided:
            required_tags.append("undivided")
            semantic_parts.append("undivided road")
        if wants_divided:
            required_tags.extend(["divided", "median"])
            semantic_parts.append("divided median")

        return ScenarioQuery(
            raw_text=text,
            scenario_type="opposite_direction_conflict",
            required_road_types=required_road_types,
            required_tags=required_tags,
            actor_requirements=[
                ActorRequirement(role="ego", maneuver="straight"),
                ActorRequirement(role="npc", maneuver="straight", relation="opposite_direction"),
            ],
            risk_requirements=risk,
            semantic_text=" ".join(semantic_parts),
        )

    if _contains_any(normalized, ["cut-in", "cut in", "cuts in", "cuts into", "加塞", "插入", "强行并线"]):
        is_highway = _contains_any(normalized, ["高速", "freeway", "highway", "mainline"])
        return ScenarioQuery(
            raw_text=text,
            scenario_type="cut_in",
            required_road_types=["freeway_mainline"] if is_highway else ["multi_lane_straight", "freeway_mainline"],
            required_tags=(
                ["freeway", "lane_change", "adjacent_lane"]
                if is_highway
                else ["cut_in", "lane_change", "adjacent_lane"]
            ),
            required_topology={"has_adjacent_lane": True},
            actor_requirements=[
                ActorRequirement(role="ego", maneuver="straight"),
                ActorRequirement(role="npc", maneuver="straight", relation="adjacent_lane"),
            ],
            risk_requirements=risk,
            semantic_text="cut in lane change adjacent lane same direction",
        )

    if _contains_any(normalized, ["变道", "并线", "lane change", "change lane"]):
        return ScenarioQuery(
            raw_text=text,
            scenario_type="lane_change",
            required_road_types=["multi_lane_straight", "freeway_mainline", "curve_road"],
            required_tags=["lane_change", "adjacent_lane"],
            required_topology={"has_adjacent_lane": True},
            actor_requirements=[
                ActorRequirement(role="ego", maneuver="straight"),
                ActorRequirement(role="npc", maneuver="straight", relation="adjacent_lane"),
            ],
            risk_requirements=risk,
            semantic_text="lane change adjacent lane same direction",
        )

    if _contains_any(normalized, ["高速主路", "高速主干", "freeway mainline", "mainline"]):
        return ScenarioQuery(
            raw_text=text,
            scenario_type="freeway_mainline",
            required_road_types=["freeway_mainline"],
            required_tags=["freeway", "mainline", "multi_lane"],
            risk_requirements=risk,
            semantic_text="freeway mainline multi lane road",
        )

    return ScenarioQuery(
        raw_text=text,
        scenario_type="generic",
        required_tags=["synthetic", "clean"],
        risk_requirements=risk,
        semantic_text=normalized,
    )
