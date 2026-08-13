"""LLM-first scenario query parsing with deterministic fallback."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any

from roadscene_agent.llm.client import LLMClient, LLMClientError
from roadscene_agent.llm.json_utils import extract_json_object
from roadscene_agent.llm.prompts import scenario_intent_prompt
from roadscene_agent.llm.schemas import LLMMapQueryPlan, LLMScenarioIntent
from roadscene_agent.llm.stage_runner import LLMStageRunner
from roadscene_agent.road_rag.map_constraints import extract_map_generation_constraints
from roadscene_agent.road_rag.query_parser import parse_scenario_query
from roadscene_agent.road_rag.schemas import ActorRequirement, RiskRequirements, ScenarioQuery


@dataclass
class QueryParseMetadata:
    source: str
    reasoning_summary: str = ""
    error: str | None = None
    llm_payload: dict[str, Any] = field(default_factory=dict)


def parse_query_with_llm_or_rules(
    request: str,
    client: LLMClient | None = None,
    use_llm: bool = True,
    stage_runner: LLMStageRunner | None = None,
    trace_dir=None,
) -> tuple[ScenarioQuery, QueryParseMetadata]:
    if use_llm:
        prompt = scenario_intent_prompt(request)
        if stage_runner is not None:
            result = stage_runner.run_json_stage("scenario_query", prompt, max_tokens=4096, trace_dir=trace_dir)
            if result.parsed_json is not None:
                try:
                    plan = LLMMapQueryPlan.model_validate(result.parsed_json)
                    query = _normalize_llm_query(plan.intent.to_query(request))
                    return (
                        query,
                        QueryParseMetadata(
                            source=result.source,
                            reasoning_summary=plan.reasoning_summary or plan.intent.reasoning_summary,
                            llm_payload=result.parsed_json,
                        ),
                    )
                except ValueError as exc:
                    query = _parse_with_rules_and_heuristics(request)
                    return query, QueryParseMetadata(source="rules_fallback", error=str(exc))
            query = _parse_with_rules_and_heuristics(request)
            return query, QueryParseMetadata(source="rules_fallback", error=result.error or result.fallback_reason)

        client = client or LLMClient.from_env_or_none()
        if client is not None:
            try:
                payload = extract_json_object(client.messages(prompt, max_tokens=4096))
                plan = LLMMapQueryPlan.model_validate(payload)
                query = _normalize_llm_query(plan.intent.to_query(request))
                return (
                    query,
                    QueryParseMetadata(
                        source="llm",
                        reasoning_summary=plan.reasoning_summary or plan.intent.reasoning_summary,
                        llm_payload=payload,
                    ),
                )
            except (LLMClientError, ValueError) as exc:
                query = _parse_with_rules_and_heuristics(request)
                return query, QueryParseMetadata(source="rules_fallback", error=str(exc))

    query = _parse_with_rules_and_heuristics(request)
    return query, QueryParseMetadata(source="rules", reasoning_summary="LLM disabled or unavailable.")


def _parse_with_rules_and_heuristics(request: str) -> ScenarioQuery:
    heuristic = _heuristic_query(request)
    if heuristic is not None:
        _relax_equal_three_way_turn_query(heuristic)
        return heuristic
    query = parse_scenario_query(request)
    _relax_equal_three_way_turn_query(query)
    return query


def _normalize_llm_query(query: ScenarioQuery) -> ScenarioQuery:
    """Clamp LLM output to route-template maneuvers known by MapRetriever."""

    original_text = query.raw_text.split("Expanded scenario description:", 1)[0].lower()
    if _looks_like_lane_change_overtake(original_text):
        query.scenario_type = "lane_change_overtake_risk"
        query.actor_requirements = [
            ActorRequirement(role="ego", maneuver="straight"),
            ActorRequirement(role="npc", maneuver="straight", relation="adjacent_lane"),
        ]
        query.risk_requirements = RiskRequirements(
            target_ttc=1.5,
            min_distance=1.2,
            collision_expected=False,
        )
        query.requires_conflict_point = False

    lane_change_like = {"lane_change", "lane_change_left", "lane_change_right", "overtake", "overtaking"}
    cut_in_like = {"cut_in", "cut-in", "cut in", "cuts in", "cuts into"}
    text = " ".join(
        [
            query.raw_text,
            query.scenario_type,
            " ".join(query.required_tags),
            query.semantic_text,
        ]
    ).lower()
    if ("roundabout" in query.required_road_types or "roundabout" in query.required_tags) and any(
        token in text for token in cut_in_like
    ):
        _apply_roundabout_cut_in_requirements(query)
    elif (
        "roundabout" in query.required_road_types
        or "roundabout" in query.required_tags
        or "roundabout" in query.scenario_type
    ) and (
        query.scenario_type == "roundabout_merge_conflict"
        or "merge_conflict" in query.required_tags
        or "merge conflict" in text
    ):
        _apply_roundabout_merge_requirements(query)
    if query.scenario_type in {"lane_change_overtake_risk", "lane_change", "cut_in"}:
        for actor in query.actor_requirements:
            if actor.maneuver in lane_change_like | cut_in_like:
                actor.maneuver = "straight"
        if query.scenario_type == "lane_change_overtake_risk":
            _apply_lane_change_requirements(query)

    if _looks_like_curve_opposite_intrusion_query(query, text):
        _apply_curve_opposite_intrusion_requirements(query)
    if _looks_like_freeway_ramp_merge_query(query, text):
        _apply_freeway_ramp_merge_requirements(query)
    elif _looks_like_freeway_cut_in_query(query, text):
        _apply_freeway_cut_in_requirements(query)

    _normalize_intersection_turn_query(query)
    _relax_equal_three_way_turn_query(query)
    return query


def _normalize_intersection_turn_query(query: ScenarioQuery) -> None:
    text = query.raw_text.lower()
    explicit_t_only = query.required_road_types == ["t_intersection"]
    wants_t = explicit_t_only or _mentions_three_way_intersection(text)
    mentions_intersection = wants_t or "intersection" in query.required_tags or any(
        token in text for token in ["路口", "交叉口", "intersection"]
    )
    has_turn_actor = False
    turn_maneuver = "left_turn"
    for actor in query.actor_requirements:
        if actor.maneuver in {"turn_left", "left-turn", "left turn", "left_turn"}:
            actor.maneuver = "left_turn"
        if actor.maneuver in {"turn_right", "right-turn", "right turn", "right_turn"}:
            actor.maneuver = "right_turn"
        if actor.maneuver in {"left_turn", "right_turn"}:
            has_turn_actor = True
            turn_maneuver = actor.maneuver
        if actor.relation in {"oncoming", "opposing", "opposite"}:
            actor.relation = "opposite_direction"

    if not mentions_intersection or not has_turn_actor:
        return

    _apply_intersection_turn_requirements(query, wants_t=wants_t, turn_maneuver=turn_maneuver)


def _heuristic_query(request: str) -> ScenarioQuery | None:
    text = request.lower()
    if _looks_like_intersection_turn(text):
        turn_maneuver = _turn_maneuver(text)
        wants_t = _mentions_three_way_intersection(text)
        wants_collision = _contains_any(text, ["撞", "碰撞", "撞击", "追尾", "collision", "crash", "hit", "impact"])
        intent = LLMScenarioIntent(
            scenario_type="left_turn_conflict" if turn_maneuver == "left_turn" else "turn_conflict",
            required_road_types=["t_intersection"] if wants_t else ["four_way_intersection", "t_intersection"],
            required_tags=_intersection_tags(wants_t=wants_t, turn_maneuver=turn_maneuver),
            required_topology={"intersection_type": "t_intersection"} if wants_t else {},
            actor_requirements=[
                ActorRequirement(role="ego", maneuver=turn_maneuver),
                ActorRequirement(role="npc", maneuver="straight", relation="opposite_direction"),
            ],
            risk_requirements=RiskRequirements(target_ttc=0.8, min_distance=0.6, collision_expected=wants_collision),
            requires_conflict_point=True,
            semantic_text="intersection turning vehicle versus straight conflict collision",
            reasoning_summary="heuristic recognized intersection turn conflict",
        )
        return intent.to_query(request)

    if _looks_like_lane_change_overtake(text):
        intent = LLMScenarioIntent(
            scenario_type="lane_change_overtake_risk",
            required_road_types=["multi_lane_straight"],
            required_tags=["synthetic", "clean", "multi_lane", "lane_change", "cut_in", "same_direction"],
            required_topology={"has_adjacent_lane": True},
            actor_requirements=[
                ActorRequirement(role="ego", maneuver="straight"),
                ActorRequirement(role="npc", maneuver="straight", relation="adjacent_lane"),
            ],
            risk_requirements=RiskRequirements(target_ttc=1.5, min_distance=1.2, collision_expected=False),
            requires_conflict_point=False,
            semantic_text="lane change overtake risk same direction adjacent lane fast approach",
            reasoning_summary="heuristic recognized lane-change overtaking risk",
        )
        return intent.to_query(request)

    if _looks_like_roundabout_merge(text):
        intent = LLMScenarioIntent(
            scenario_type="cut_in",
            required_road_types=["roundabout"],
            required_tags=["synthetic", "clean", "roundabout", "multi_lane", "cut_in", "same_direction", "adjacent_lane", "merge"],
            required_topology={"has_adjacent_lane": True},
            actor_requirements=[
                ActorRequirement(role="ego", maneuver="straight"),
                ActorRequirement(role="npc", maneuver="straight", relation="adjacent_lane"),
            ],
            risk_requirements=RiskRequirements(target_ttc=1.2, min_distance=1.0, collision_expected=False),
            requires_conflict_point=False,
            semantic_text="roundabout entry merge modeled as executable adjacent-lane close interaction",
            reasoning_summary="heuristic recognized roundabout entry merge and normalized it to executable cut-in",
        )
        return intent.to_query(request)

    return None


def _looks_like_intersection_turn(text: str) -> bool:
    return (
        _contains_any(text, ["路口", "交叉口", "intersection"])
        or _mentions_three_way_intersection(text)
    ) and _contains_any(
        text,
        ["转弯", "左转", "右转", "拐弯", "转向", "turn"],
    )


def _looks_like_lane_change_overtake(text: str) -> bool:
    wants_lane_change = _contains_any(text, ["变道", "并线", "换道", "超车", "lane change", "overtake"])
    has_slow_front = _contains_any(text, ["慢车", "前车", "跟随", "follow", "slow"])
    has_fast_target = _contains_any(text, ["快车", "后方", "目标车道", "fast", "target lane"])
    return wants_lane_change and (has_slow_front or has_fast_target)


def _looks_like_roundabout_merge(text: str) -> bool:
    return _contains_any(text, ["环岛", "roundabout"]) and _contains_any(text, ["汇入", "入口", "进入", "merge", "entry"])


def _looks_like_roundabout_merge(text: str) -> bool:
    has_roundabout = _contains_any(text, ["roundabout", "\u73af\u5c9b", "\u5165\u73af", "\u73af\u5185"])
    has_entry_or_merge = _contains_any(text, ["merge", "entry", "enter", "\u6c47\u5165", "\u5165\u53e3", "\u8fdb\u5165"])
    return has_roundabout and has_entry_or_merge


def _turn_maneuver(text: str) -> str:
    if _contains_any(text, ["右转", "向右", "right"]):
        return "right_turn"
    return "left_turn"


def _apply_lane_change_requirements(query: ScenarioQuery) -> None:
    query.scenario_type = "lane_change_overtake_risk"
    query.required_road_types = ["multi_lane_straight"]
    query.required_tags = ["synthetic", "clean", "multi_lane", "lane_change", "cut_in", "same_direction"]
    query.required_topology = {"has_adjacent_lane": True}
    query.requires_conflict_point = False


def _looks_like_curve_opposite_intrusion_query(query: ScenarioQuery, text: str) -> bool:
    has_curve = "curve_road" in query.required_road_types or _contains_any(
        text,
        ["curve", "curved", "弯道", "弯路"],
    )
    has_opposite_intrusion = _contains_any(
        text,
        ["opposite", "oncoming", "bidirectional", "intrud", "drift", "侵入", "对向"],
    )
    return has_curve and has_opposite_intrusion


def _apply_curve_opposite_intrusion_requirements(query: ScenarioQuery) -> None:
    query.scenario_type = "opposite_direction_conflict"
    query.required_road_types = ["curve_road"]
    query.required_tags = ["synthetic", "clean", "curve", "bidirectional", "opposite_direction"]
    query.required_topology = {
        key: value
        for key, value in query.required_topology.items()
        if key not in {"has_adjacent_lane", "has_opposite_lane"}
    }
    query.requires_conflict_point = False
    risk_updates: dict[str, Any] = {}
    if query.risk_requirements.target_ttc is None or query.risk_requirements.target_ttc < 1.2:
        risk_updates["target_ttc"] = 1.5
    if query.risk_requirements.min_distance is None or query.risk_requirements.min_distance < 1.2:
        risk_updates["min_distance"] = 1.2
    if query.risk_requirements.collision_expected:
        risk_updates["collision_expected"] = False
    if risk_updates:
        query.risk_requirements = query.risk_requirements.model_copy(update=risk_updates)
    for index, actor in enumerate(query.actor_requirements):
        actor.maneuver = "straight"
        if index > 0 or actor.relation in {"oncoming", "opposing", "opposite"}:
            actor.relation = "opposite_direction"


def _looks_like_freeway_cut_in_query(query: ScenarioQuery, text: str) -> bool:
    return (
        ("freeway_mainline" in query.required_road_types or "freeway mainline" in text or "freeway_mainline" in text)
        and (
            query.scenario_type in {"cut_in", "highway_cut_in_risk", "lane_change"}
            or _contains_any(text, ["cut-in", "cut in", "cuts in", "lane change"])
        )
    )


def _apply_freeway_cut_in_requirements(query: ScenarioQuery) -> None:
    query.scenario_type = "cut_in"
    query.required_road_types = ["freeway_mainline"]
    query.required_tags = [
        "synthetic",
        "clean",
        "freeway",
        "freeway_mainline",
        "mainline",
        "multi_lane",
        "same_direction",
        "lane_change",
        "adjacent_lane",
    ]
    query.required_topology = {"has_adjacent_lane": True}
    query.requires_conflict_point = False
    for index, actor in enumerate(query.actor_requirements):
        actor.maneuver = "straight"
        if index > 0 and actor.relation in {None, "", "cross_traffic", "opposite_direction"}:
            actor.relation = "adjacent_lane"


def _looks_like_freeway_ramp_merge_query(query: ScenarioQuery, text: str) -> bool:
    has_ramp = "freeway_ramp" in query.required_road_types or _contains_any(
        text,
        ["ramp", "on-ramp", "freeway ramp", "汇入匝道", "匝道"],
    )
    has_merge = query.scenario_type in {"merge_conflict", "merge_yield_near_miss"} or _contains_any(
        text,
        ["merge", "merges", "merging", "汇入", "并入"],
    )
    return has_ramp and has_merge


def _apply_freeway_ramp_merge_requirements(query: ScenarioQuery) -> None:
    query.scenario_type = "merge_conflict"
    query.required_road_types = ["freeway_ramp"]
    query.required_tags = [
        "synthetic",
        "clean",
        "freeway",
        "freeway_ramp",
        "ramp",
        "merge",
        "same_direction",
        "adjacent_lane",
    ]
    query.required_topology = {"has_merge_area": True, "has_ramp": True}
    query.requires_conflict_point = True


def _apply_roundabout_cut_in_requirements(query: ScenarioQuery) -> None:
    query.scenario_type = "cut_in"
    query.required_road_types = ["roundabout"]
    normalized_tags = [
        tag
        for tag in query.required_tags
        if tag not in {"merge_conflict", "entry", "merge"}
    ]
    for tag in ["synthetic", "clean", "roundabout", "multi_lane", "cut_in", "same_direction", "adjacent_lane"]:
        if tag not in normalized_tags:
            normalized_tags.append(tag)
    query.required_tags = normalized_tags
    query.required_topology = {"has_adjacent_lane": True}
    query.requires_conflict_point = False


def _apply_roundabout_merge_requirements(query: ScenarioQuery) -> None:
    query.scenario_type = "roundabout_merge_conflict"
    query.required_road_types = ["roundabout"]
    blocked_semantic_tags = {
        "merge_conflict",
        "roundabout_merge_conflict",
        "conflict",
        "risk",
        "collision",
        "near_miss",
    }
    normalized_tags = [tag for tag in query.required_tags if tag not in blocked_semantic_tags]
    for tag in ["synthetic", "clean", "roundabout", "merge", "adjacent_lane"]:
        if tag not in normalized_tags:
            normalized_tags.append(tag)
    query.required_tags = normalized_tags
    query.required_topology = {**query.required_topology, "has_adjacent_lane": True}
    query.requires_conflict_point = False


def _apply_intersection_turn_requirements(query: ScenarioQuery, wants_t: bool, turn_maneuver: str) -> None:
    query.scenario_type = "left_turn_conflict" if turn_maneuver == "left_turn" else "turn_conflict"
    query.required_road_types = ["t_intersection"] if wants_t else ["four_way_intersection", "t_intersection"]
    query.required_tags = _intersection_tags(wants_t=wants_t, turn_maneuver=turn_maneuver)
    if turn_maneuver == "left_turn":
        query.required_topology = {"has_left_turn_lane": True, "has_opposite_straight_lane": True}
    elif wants_t:
        query.required_topology = {"intersection_type": "t_intersection"}
    else:
        query.required_topology = {}
    query.requires_conflict_point = True
    for actor in query.actor_requirements[1:]:
        if actor.relation in {"cross_traffic", "opposite_direction", "opposite"} and actor.maneuver in {
            "left_turn",
            "right_turn",
        }:
            actor.maneuver = "straight"


def _intersection_tags(wants_t: bool, turn_maneuver: str) -> list[str]:
    tags = ["synthetic", "clean", "intersection", "t_intersection" if wants_t else "four_way", turn_maneuver, "straight"]
    if turn_maneuver == "left_turn":
        tags.append("opposite_straight")
    return tags


def _contains_any(text: str, tokens: list[str]) -> bool:
    return any(token in text for token in tokens)


def _mentions_three_way_intersection(text: str) -> bool:
    compact = re.sub(r"\s+", "", text.lower())
    return _contains_any(
        text,
        ["t-intersection", "t intersection", "three-way", "three way"],
    ) or _contains_any(
        compact,
        ["t字", "t型", "t路口", "三岔", "三叉", "三车路口", "y字", "y型", "y形", "y路口"],
    )


def _relax_equal_three_way_turn_query(query: ScenarioQuery) -> None:
    constraints = extract_map_generation_constraints(query)
    if (
        constraints.equal_three_way_angle_deg is None
        and constraints.t_angles_deg is None
    ) or "t_intersection" not in query.required_road_types:
        return
    query.required_road_types = ["t_intersection"]
    query.required_tags = [
        tag
        for tag in query.required_tags
        if tag not in {"straight", "opposite_straight", "four_way"}
    ]
    if "t_intersection" not in query.required_tags:
        query.required_tags.append("t_intersection")
    if "three_way" not in query.required_tags:
        query.required_tags.append("three_way")
    query.required_topology = {
        key: value
        for key, value in query.required_topology.items()
        if key not in {"has_opposite_straight_lane"}
    }
    query.required_topology["intersection_type"] = "t_intersection"
