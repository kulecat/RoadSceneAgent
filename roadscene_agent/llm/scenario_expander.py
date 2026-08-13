"""LLM-first detailed scenario expansion with deterministic fallback."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any

from roadscene_agent.llm.client import LLMClient, LLMClientError
from roadscene_agent.llm.json_utils import extract_json_object
from roadscene_agent.llm.prompts import scenario_expansion_prompt
from roadscene_agent.llm.schemas import ActorNarrative, DetailedScenarioDescription, EventTimeline
from roadscene_agent.llm.stage_runner import LLMStageRunner


@dataclass
class ScenarioExpansionMetadata:
    source: str
    reasoning_summary: str = ""
    error: str | None = None
    llm_payload: dict[str, Any] = field(default_factory=dict)


def expand_scenario_with_llm_or_rules(
    request: str,
    client: LLMClient | None = None,
    use_llm: bool = True,
    stage_runner: LLMStageRunner | None = None,
    trace_dir=None,
) -> tuple[DetailedScenarioDescription, ScenarioExpansionMetadata]:
    if use_llm:
        prompt = scenario_expansion_prompt(request)
        if stage_runner is not None:
            result = stage_runner.run_json_stage("scenario_expansion", prompt, max_tokens=4096, trace_dir=trace_dir)
            if result.parsed_json is not None:
                try:
                    description = DetailedScenarioDescription.model_validate(result.parsed_json)
                    return (
                        description,
                        ScenarioExpansionMetadata(
                            source=result.source,
                            reasoning_summary=description.reasoning_summary,
                            llm_payload=result.parsed_json,
                        ),
                    )
                except ValueError as exc:
                    fallback = _rule_expand(request)
                    return fallback, ScenarioExpansionMetadata(source="rules_fallback", error=str(exc))
            fallback = _rule_expand(request)
            return fallback, ScenarioExpansionMetadata(source="rules_fallback", error=result.error or result.fallback_reason)

        client = client or LLMClient.from_env_or_none()
        if client is not None:
            try:
                payload = extract_json_object(client.messages(prompt, max_tokens=4096))
                description = DetailedScenarioDescription.model_validate(payload)
                return (
                    description,
                    ScenarioExpansionMetadata(
                        source="llm",
                        reasoning_summary=description.reasoning_summary,
                        llm_payload=payload,
                    ),
                )
            except (LLMClientError, ValueError) as exc:
                fallback = _rule_expand(request)
                return fallback, ScenarioExpansionMetadata(source="rules_fallback", error=str(exc))

    return _rule_expand(request), ScenarioExpansionMetadata(source="rules", reasoning_summary="LLM disabled or unavailable.")


def _rule_expand(request: str) -> DetailedScenarioDescription:
    text = request.lower()
    wants_collision = _contains_any(text, ["撞", "碰撞", "撞击", "追尾", "collision", "crash", "hit", "impact"])

    if _looks_like_background_flow(text):
        vehicle_count = _parse_total_vehicle_count(text) or _parse_background_vehicle_count(text) or _parse_vehicle_count(text) or 4
        actors = [
            ActorNarrative(
                actor_id=f"npc_bg_{index}",
                role="background_vehicle",
                initial_position="available non-core route",
                intended_behavior="follows a safe route while keeping distance from other background vehicles",
                key_actions=["route follow", "keep safe spacing", "avoid unintended conflicts"],
                risk_role="background",
            )
            for index in range(1, vehicle_count + 1)
        ]
        return DetailedScenarioDescription(
            scenario_type="background_flow",
            road_type_hint=_background_flow_road_type_hint(text),
            vehicle_count=vehicle_count,
            detailed_description=(
                "This is a background-only traffic flow scene. All vehicles are non-core background actors. "
                "They should be distributed across available route templates, use varied route behaviors when "
                "the map supports them, maintain safe spacing, and avoid creating a dangerous core interaction."
            ),
            actors=actors,
            timeline=[
                EventTimeline(
                    step=1,
                    name="background distribution",
                    description="Background vehicles are assigned to different legal routes according to map topology.",
                    involved_actors=[actor.actor_id for actor in actors],
                    expected_time_relation="staggered safe starts",
                ),
                EventTimeline(
                    step=2,
                    name="safe flow",
                    description="Vehicles follow their routes with staggered timing and no expected collision.",
                    involved_actors=[actor.actor_id for actor in actors],
                    expected_time_relation="avoid close temporal overlap",
                ),
            ],
            main_risk="none; background traffic must remain safe and diverse",
            collision_expected=False,
            reasoning_summary="rule fallback expanded a background-only traffic flow",
        )

    if _looks_like_rear_end(text):
        return _rear_end_rule_description(text)

    if _looks_like_intersection_turn(text):
        vehicle_count = _parse_vehicle_count(text) or 4
        actors = [
            ActorNarrative(
                actor_id="ego",
                role="turning_vehicle",
                initial_position="incoming branch of the intersection",
                intended_behavior="turns through the intersection",
                key_actions=["approach intersection", "turn through conflict area"],
                risk_role="reference_actor",
            ),
            ActorNarrative(
                actor_id="npc_attack",
                role="straight_conflict_vehicle",
                initial_position="straight approach of the intersection",
                intended_behavior="goes straight through the conflict area",
                key_actions=["approach quickly", "enter conflict point near ego"],
                risk_role="risk_actor",
            ),
        ]
        for index in range(1, max(0, vehicle_count - len(actors)) + 1):
            actors.append(
                ActorNarrative(
                    actor_id=f"npc_bg_{index}",
                    role="background_vehicle",
                    initial_position="unused or non-critical route",
                    intended_behavior="follows a safe background route with delayed timing",
                    key_actions=["route follow", "avoid core interaction window"],
                    risk_role="background",
                )
            )
        return DetailedScenarioDescription(
            scenario_type="turn_vs_straight_collision",
            road_type_hint="t_intersection" if _contains_any(text, ["t字", "t路口", "t型", "三岔", "三叉", "t-intersection"]) else "intersection",
            vehicle_count=vehicle_count,
            detailed_description=(
                "The scenario takes place at a clean intersection. The ego vehicle approaches from one branch, "
                "turns through the intersection, and enters the central conflict area. A straight-moving conflict "
                "vehicle approaches the same conflict area from a cross or opposing approach at a higher speed. "
                "The two vehicles reach the conflict point nearly simultaneously, creating a collision or very close "
                "impact risk. Additional vehicles act as low-speed background traffic on unused routes and do not "
                "participate in the main conflict."
            ),
            actors=actors[:vehicle_count],
            timeline=[
                EventTimeline(
                    step=1,
                    name="approach",
                    description="Ego and the straight conflict vehicle approach the intersection on intersecting routes.",
                    involved_actors=["ego", "npc_attack"],
                    expected_time_relation="before conflict",
                ),
                EventTimeline(
                    step=2,
                    name="turning conflict",
                    description="Ego turns into the intersection while npc_attack enters the conflict area on a straight route.",
                    involved_actors=["ego", "npc_attack"],
                    expected_time_relation="near simultaneous",
                ),
                EventTimeline(
                    step=3,
                    name="impact risk",
                    description="The two main actors overlap or pass at very small distance near the conflict point.",
                    involved_actors=["ego", "npc_attack"],
                    expected_time_relation="same interaction window",
                ),
            ],
            main_risk="turning vehicle vs straight vehicle collision at the intersection conflict point",
            collision_expected=wants_collision,
            reasoning_summary="rule fallback expanded intersection turning conflict",
        )

    if _looks_like_cut_in(text):
        background_count = _parse_background_vehicle_count(text) or 0
        vehicle_count = _parse_total_vehicle_count(text) or max(2 + background_count, 2)
        actors = [
            ActorNarrative(
                actor_id="ego",
                role="reference_vehicle",
                initial_position="current lane or current roundabout lane",
                intended_behavior="continues along the assigned route",
                key_actions=["route follow", "approach cut-in region"],
                risk_role="reference_actor",
            ),
            ActorNarrative(
                actor_id="npc_attack",
                role="cut_in_vehicle",
                initial_position="adjacent lane or nearby same-direction route",
                intended_behavior="approaches and cuts into the ego route with a small gap",
                key_actions=["fast approach", "cut in near ego"],
                risk_role="risk_actor",
            ),
        ]
        for index in range(1, max(0, vehicle_count - len(actors)) + 1):
            actors.append(
                ActorNarrative(
                    actor_id=f"npc_bg_{index}",
                    role="background_vehicle",
                    initial_position="unused safe route",
                    intended_behavior="follows a safe non-core route",
                    key_actions=["route follow", "avoid core interaction window"],
                    risk_role="background",
                )
            )
        return DetailedScenarioDescription(
            scenario_type="cut_in",
            road_type_hint="roundabout" if _contains_any(text, ["环岛", "roundabout"]) else "",
            vehicle_count=vehicle_count,
            detailed_description=(
                "The ego vehicle follows its route while a nearby same-direction vehicle approaches from an adjacent "
                "or neighboring route and cuts into ego's path, creating a close but controlled cut-in interaction. "
                "Background vehicles use safe non-core routes and do not affect the main risk."
            ),
            actors=actors[:vehicle_count],
            timeline=[
                EventTimeline(
                    step=1,
                    name="approach",
                    description="Ego and the cut-in vehicle approach the same interaction region.",
                    involved_actors=["ego", "npc_attack"],
                    expected_time_relation="before cut-in",
                ),
                EventTimeline(
                    step=2,
                    name="cut-in",
                    description="The risk vehicle enters the ego path with a small gap.",
                    involved_actors=["ego", "npc_attack"],
                    expected_time_relation="risk actor slightly before ego",
                ),
            ],
            main_risk="same-direction cut-in close interaction",
            collision_expected=False,
            reasoning_summary="rule fallback expanded cut-in risk with optional background traffic",
        )

    if _looks_like_roundabout_entry_merge(text):
        vehicle_count = _parse_total_vehicle_count(text) or 4
        actors = [
            ActorNarrative(
                actor_id="ego",
                role="roundabout_circulating_vehicle",
                initial_position="inside the roundabout near the entry",
                intended_behavior="continues circulating through the entry conflict area",
                key_actions=["circulate", "approach entry conflict"],
                risk_role="reference_actor",
            ),
            ActorNarrative(
                actor_id="npc_attack",
                role="roundabout_entering_vehicle",
                initial_position="entry approach lane",
                intended_behavior="enters the roundabout near the circulating vehicle",
                key_actions=["enter roundabout", "merge into circulating path"],
                risk_role="risk_actor",
            ),
        ]
        for index in range(1, max(0, vehicle_count - len(actors)) + 1):
            actors.append(
                ActorNarrative(
                    actor_id=f"npc_bg_{index}",
                    role="background_vehicle",
                    initial_position="non-core roundabout route",
                    intended_behavior="uses a safe enter/circulate/exit route",
                    key_actions=["route follow", "avoid core entry window"],
                    risk_role="background",
                )
            )
        return DetailedScenarioDescription(
            scenario_type="cut_in",
            road_type_hint="roundabout",
            vehicle_count=vehicle_count,
            detailed_description=(
                "A roundabout entry merge conflict is modeled as a roundabout cut-in-like close interaction. "
                "The ego vehicle is already circulating near the entry, while npc_attack enters the roundabout "
                "from an approach and merges into the circulating path with a small gap. Background vehicles "
                "use safe roundabout enter, circulate, or exit routes."
            ),
            actors=actors[:vehicle_count],
            timeline=[
                EventTimeline(
                    step=1,
                    name="entry approach",
                    description="The circulating vehicle and entering vehicle approach the same roundabout entry region.",
                    involved_actors=["ego", "npc_attack"],
                    expected_time_relation="before merge",
                ),
                EventTimeline(
                    step=2,
                    name="entry close interaction",
                    description="The entering vehicle merges into the circulating path near ego.",
                    involved_actors=["ego", "npc_attack"],
                    expected_time_relation="risk actor slightly before or near simultaneous",
                ),
            ],
            main_risk="roundabout entering vehicle merges near circulating vehicle",
            collision_expected=False,
            reasoning_summary="rule fallback expanded roundabout entry merge as executable cut-in-like interaction",
        )

    if _looks_like_roundabout_circulate_close(text):
        vehicle_count = max(_parse_total_vehicle_count(text) or 4, 4)
        actors = [
            ActorNarrative(
                actor_id="ego",
                role="roundabout_circulating_vehicle",
                initial_position="outer or reference ring lane",
                intended_behavior="continues circulating through the close interaction area",
                key_actions=["roundabout circulate", "approach close interaction"],
                risk_role="reference_actor",
            ),
            ActorNarrative(
                actor_id="npc_attack",
                role="adjacent_roundabout_vehicle",
                initial_position="neighboring ring lane",
                intended_behavior="circulates in a nearby lane and approaches ego with a small gap",
                key_actions=["roundabout circulate", "fast approach", "maintain close lateral gap"],
                risk_role="risk_actor",
            ),
        ]
        for index in range(1, max(0, vehicle_count - len(actors)) + 1):
            actors.append(
                ActorNarrative(
                    actor_id=f"npc_bg_{index}",
                    role="background_vehicle",
                    initial_position="non-core roundabout route",
                    intended_behavior="uses a safe enter, circulate, or exit route outside the core time window",
                    key_actions=["route follow", "avoid core circulation window"],
                    risk_role="background",
                )
            )
        return DetailedScenarioDescription(
            scenario_type="roundabout_merge_conflict",
            road_type_hint="roundabout",
            vehicle_count=vehicle_count,
            detailed_description=(
                "Two core vehicles circulate in neighboring roundabout lanes and form a close interaction in the ring. "
                "The risk actor approaches the reference vehicle with a small but non-colliding gap while background "
                "vehicles use safe roundabout enter, circulate, or exit routes."
            ),
            actors=actors[:vehicle_count],
            timeline=[
                EventTimeline(
                    step=1,
                    name="circulation setup",
                    description="The two core vehicles circulate on neighboring roundabout routes.",
                    involved_actors=["ego", "npc_attack"],
                    expected_time_relation="before close interaction",
                ),
                EventTimeline(
                    step=2,
                    name="close circulation interaction",
                    description="The adjacent roundabout vehicle approaches ego in the ring with near-simultaneous timing.",
                    involved_actors=["ego", "npc_attack"],
                    expected_time_relation="near simultaneous",
                ),
            ],
            main_risk="roundabout adjacent-lane circulating vehicles form a close interaction",
            collision_expected=False,
            reasoning_summary="rule fallback expanded roundabout circulation close interaction with background traffic",
        )

    if _looks_like_merge(text):
        background_count = _parse_background_vehicle_count(text)
        vehicle_count = _parse_total_vehicle_count(text) or (2 + background_count if background_count is not None else 4)
        actors = [
            ActorNarrative(
                actor_id="ego",
                role="mainline_reference_vehicle",
                initial_position="mainline route",
                intended_behavior="continues on the mainline toward the merge area",
                key_actions=["route follow", "approach merge point"],
                risk_role="reference_actor",
            ),
            ActorNarrative(
                actor_id="npc_attack",
                role="merging_vehicle",
                initial_position="ramp or merging route",
                intended_behavior="merges into the mainline near ego",
                key_actions=["merge", "align timing with ego"],
                risk_role="risk_actor",
            ),
        ]
        for index in range(1, max(0, vehicle_count - len(actors)) + 1):
            actors.append(
                ActorNarrative(
                    actor_id=f"npc_bg_{index}",
                    role="background_vehicle",
                    initial_position="mainline or ramp background route",
                    intended_behavior="follows a safe non-core route",
                    key_actions=["route follow", "avoid merge conflict window"],
                    risk_role="background",
                )
            )
        return DetailedScenarioDescription(
            scenario_type="merge_conflict",
            road_type_hint="freeway_ramp",
            vehicle_count=vehicle_count,
            detailed_description=(
                "A mainline vehicle and a merging vehicle reach the merge area in a close time window, creating a "
                "near-miss merge conflict. Background vehicles remain on safe mainline or ramp routes."
            ),
            actors=actors[:vehicle_count],
            timeline=[
                EventTimeline(
                    step=1,
                    name="mainline and ramp approach",
                    description="The mainline vehicle and merging vehicle approach the merge region.",
                    involved_actors=["ego", "npc_attack"],
                    expected_time_relation="before merge",
                ),
                EventTimeline(
                    step=2,
                    name="merge conflict",
                    description="The merge vehicle enters the mainline near ego.",
                    involved_actors=["ego", "npc_attack"],
                    expected_time_relation="near simultaneous",
                ),
            ],
            main_risk="freeway ramp merge near miss",
            collision_expected=False,
            reasoning_summary="rule fallback expanded merge conflict with optional background traffic",
        )

    if _looks_like_rear_end(text):
        vehicle_count = _parse_total_vehicle_count(text) or 3
        actors = [
            ActorNarrative(
                actor_id="ego",
                role="leading_decelerating_vehicle",
                initial_position="ahead on the same route",
                intended_behavior="slows or brakes before the rear vehicle arrives",
                key_actions=["route follow", "decelerate"],
                risk_role="reference_actor",
            ),
            ActorNarrative(
                actor_id="npc_attack",
                role="rear_following_vehicle",
                initial_position="behind the leading vehicle on the same route",
                intended_behavior="approaches the decelerating front vehicle with insufficient gap",
                key_actions=["follow", "fast approach", "late braking"],
                risk_role="risk_actor",
            ),
        ]
        for index in range(1, max(0, vehicle_count - len(actors)) + 1):
            actors.append(
                ActorNarrative(
                    actor_id=f"npc_bg_{index}",
                    role="background_vehicle",
                    initial_position="unused safe route",
                    intended_behavior="follows a safe non-core route",
                    key_actions=["route follow", "avoid rear-end interaction window"],
                    risk_role="background",
                )
            )
        return DetailedScenarioDescription(
            scenario_type="rear_end_risk",
            road_type_hint=_rear_end_road_type_hint(text),
            vehicle_count=vehicle_count,
            detailed_description=(
                "A leading vehicle travels on a legal route and then slows down or brakes. A following vehicle "
                "approaches from behind on the same route with a smaller gap and higher speed, creating a rear-end "
                "risk after the leading vehicle decelerates. Any additional vehicles are safe background traffic."
            ),
            actors=actors[:vehicle_count],
            timeline=[
                EventTimeline(
                    step=1,
                    name="same-lane following",
                    description="The rear vehicle follows the leading vehicle on the same route.",
                    involved_actors=["ego", "npc_attack"],
                    expected_time_relation="before braking",
                ),
                EventTimeline(
                    step=2,
                    name="front vehicle slows",
                    description="The leading vehicle slows or brakes while the rear vehicle continues closing the gap.",
                    involved_actors=["ego", "npc_attack"],
                    expected_time_relation="front actor first, rear actor after",
                ),
            ],
            main_risk="rear vehicle reaches the decelerating leading vehicle with insufficient gap",
            collision_expected=_rear_end_collision_expected(text),
            reasoning_summary="rule fallback expanded rear-end risk",
        )

    if _looks_like_lane_change_overtake(text):
        return DetailedScenarioDescription(
            scenario_type="lane_change_overtake_risk",
            road_type_hint="multi_lane_straight",
            vehicle_count=3,
            detailed_description=(
                "The ego vehicle follows a slower leading vehicle in its current lane. To overtake, ego prepares "
                "a lane change into an adjacent target lane. A faster vehicle is approaching from behind in the "
                "target lane, so the risk occurs during the middle phase of ego's lane change."
            ),
            actors=[
                ActorNarrative(
                    actor_id="ego",
                    role="lane_change_overtaking_vehicle",
                    initial_position="behind a slow vehicle in the initial lane",
                    intended_behavior="follow then change lane to overtake",
                    key_actions=["follow slow front vehicle", "prepare lane change", "execute lane change"],
                    risk_role="reference_actor",
                ),
                ActorNarrative(
                    actor_id="npc_front",
                    role="slow_leading_vehicle",
                    initial_position="ahead of ego in the initial lane",
                    intended_behavior="drive slowly and motivate ego to overtake",
                    key_actions=["slow lane keeping"],
                    risk_role="support_actor",
                ),
                ActorNarrative(
                    actor_id="npc_attack",
                    role="fast_approaching_vehicle",
                    initial_position="behind or near ego in the target lane",
                    intended_behavior="approach the lane-change interaction region quickly",
                    key_actions=["fast approach"],
                    risk_role="risk_actor",
                ),
            ],
            timeline=[
                EventTimeline(
                    step=1,
                    name="follow",
                    description="Ego follows the slower front vehicle.",
                    involved_actors=["ego", "npc_front"],
                    expected_time_relation="before conflict",
                ),
                EventTimeline(
                    step=2,
                    name="lane change risk",
                    description="Ego enters the target lane while npc_attack approaches the same region.",
                    involved_actors=["ego", "npc_attack"],
                    expected_time_relation="risk actor slightly before or near simultaneous",
                ),
            ],
            main_risk="fast target-lane vehicle approaches ego during lane-change overtaking",
            collision_expected=False,
            reasoning_summary="rule fallback expanded lane-change overtaking risk",
        )

    return DetailedScenarioDescription(
        scenario_type="generic",
        road_type_hint="",
        vehicle_count=_parse_vehicle_count(text) or 0,
        detailed_description=request,
        actors=[],
        timeline=[],
        main_risk="",
        collision_expected=wants_collision,
        reasoning_summary="rule fallback preserved the original request",
    )


def _looks_like_intersection_turn(text: str) -> bool:
    return _contains_any(text, ["路口", "交叉口", "intersection", "t字", "t路口", "t型", "三岔", "三叉", "t-intersection"]) and _contains_any(
        text,
        ["转弯", "左转", "右转", "拐弯", "转向", "turn"],
    )


def _looks_like_lane_change_overtake(text: str) -> bool:
    wants_lane_change = _contains_any(text, ["变道", "并线", "换道", "超车", "lane change", "overtake"])
    has_slow_front = _contains_any(text, ["慢车", "前车", "跟随", "follow", "slow"])
    has_fast_target = _contains_any(text, ["快车", "后方", "目标车道", "fast", "target lane"])
    return wants_lane_change and (has_slow_front or has_fast_target)


def _looks_like_cut_in(text: str) -> bool:
    return _contains_any(text, ["cut-in", "cut in", "cuts in", "cuts into", "切入", "插入", "强行并线"])


def _looks_like_merge(text: str) -> bool:
    return _contains_any(text, ["匝道", "汇入", "并入", "merge", "ramp", "on-ramp"])


def _looks_like_roundabout_entry_merge(text: str) -> bool:
    has_roundabout = _contains_any(text, ["roundabout", "\u73af\u5c9b", "\u5165\u73af", "\u73af\u5185"])
    has_entry_or_merge = _contains_any(text, ["entry", "enter", "merge", "\u5165\u53e3", "\u6c47\u5165", "\u8fdb\u5165"])
    return has_roundabout and has_entry_or_merge


def _looks_like_roundabout_circulate_close(text: str) -> bool:
    has_roundabout = _contains_any(text, ["roundabout", "\u73af\u5c9b", "\u73af\u5185", "鐜矝"])
    has_circulation = _contains_any(text, ["circulate", "circulating", "\u73af\u884c", "\u73af\u5185", "鐜琛", "鐜"])
    has_close_or_adjacent = _contains_any(
        text,
        [
            "close interaction",
            "near miss",
            "adjacent",
            "\u76f8\u90bb",
            "\u8fd1\u8ddd\u79bb",
            "\u8fd1\u5931\u8bef",
            "相邻",
            "杩戣窛",
            "閭昏溅閬",
        ],
    )
    return has_roundabout and has_circulation and has_close_or_adjacent


def _looks_like_rear_end(text: str) -> bool:
    return _contains_any(
        text,
        [
            "rear-end",
            "rear end",
            "rearended",
            "rear-ended",
            "suddenly brakes",
            "sudden brake",
            "front vehicle slows",
            "\u8ffd\u5c3e",
            "\u8ffd\u8fd1",
            "\u524d\u8f66\u51cf\u901f",
            "\u524d\u8f66\u7a81\u7136\u51cf\u901f",
        ],
    )


def _rear_end_rule_description(text: str) -> DetailedScenarioDescription:
    vehicle_count = _parse_total_vehicle_count(text) or 3
    actors = [
        ActorNarrative(
            actor_id="ego",
            role="leading_decelerating_vehicle",
            initial_position="ahead on the same route",
            intended_behavior="slows or brakes before the rear vehicle arrives",
            key_actions=["route follow", "decelerate"],
            risk_role="reference_actor",
        ),
        ActorNarrative(
            actor_id="npc_attack",
            role="rear_following_vehicle",
            initial_position="behind the leading vehicle on the same route",
            intended_behavior="approaches the decelerating front vehicle with insufficient gap",
            key_actions=["follow", "fast approach", "late braking"],
            risk_role="risk_actor",
        ),
    ]
    for index in range(1, max(0, vehicle_count - len(actors)) + 1):
        actors.append(
            ActorNarrative(
                actor_id=f"npc_bg_{index}",
                role="background_vehicle",
                initial_position="unused safe route",
                intended_behavior="follows a safe non-core route",
                key_actions=["route follow", "avoid rear-end interaction window"],
                risk_role="background",
            )
        )
    return DetailedScenarioDescription(
        scenario_type="rear_end_risk",
        road_type_hint=_rear_end_road_type_hint(text),
        vehicle_count=vehicle_count,
        detailed_description=(
            "A leading vehicle travels on a legal route and then slows down or brakes. A following vehicle "
            "approaches from behind on the same route with a smaller gap and higher speed, creating a rear-end "
            "risk after the leading vehicle decelerates. Any additional vehicles are safe background traffic."
        ),
        actors=actors[:vehicle_count],
        timeline=[
            EventTimeline(
                step=1,
                name="same-lane following",
                description="The rear vehicle follows the leading vehicle on the same route.",
                involved_actors=["ego", "npc_attack"],
                expected_time_relation="before braking",
            ),
            EventTimeline(
                step=2,
                name="front vehicle slows",
                description="The leading vehicle slows or brakes while the rear vehicle continues closing the gap.",
                involved_actors=["ego", "npc_attack"],
                expected_time_relation="front actor first, rear actor after",
            ),
        ],
        main_risk="rear vehicle reaches the decelerating leading vehicle with insufficient gap",
        collision_expected=_rear_end_collision_expected(text),
        reasoning_summary="rule fallback expanded rear-end risk",
    )


def _rear_end_road_type_hint(text: str) -> str:
    if _contains_any(text, ["freeway mainline", "mainline", "highway", "\u9ad8\u901f\u4e3b\u7ebf"]):
        return "freeway_mainline"
    if _contains_any(text, ["curve", "curved", "\u5f2f\u9053", "\u5f2f\u8def"]):
        return "curve_road"
    if _contains_any(text, ["four-way", "four way", "intersection", "\u56db\u5c94", "\u56db\u53c9", "\u8def\u53e3"]):
        return "four_way_intersection"
    return "multi_lane_straight"


def _rear_end_collision_expected(text: str) -> bool:
    if _contains_any(text, ["near miss", "close", "\u8ffd\u8fd1", "\u8fd1\u5931\u8bef", "\u98ce\u9669"]):
        return False
    return _contains_any(text, ["collision", "crash", "hit", "impact", "rear-end", "rear end", "\u8ffd\u5c3e", "\u78b0\u649e"])


def _looks_like_background_flow(text: str) -> bool:
    return _contains_any(
        text,
        [
            "background flow",
            "\u80cc\u666f\u6d41",
            "\u80cc\u666f\u8f66\u6d41",
        ],
    )


def _background_flow_road_type_hint(text: str) -> str:
    if _contains_any(text, ["roundabout", "\u73af\u5c9b"]):
        return "roundabout"
    if _contains_any(text, ["ramp", "merge", "\u531d\u9053", "\u5323\u9053", "\u6c47\u5165"]):
        return "freeway_ramp"
    if _contains_any(text, ["freeway mainline", "mainline", "highway mainline", "\u9ad8\u901f\u4e3b\u7ebf"]):
        return "freeway_mainline"
    if _contains_any(text, ["curve", "curved", "\u5f2f\u9053", "\u5f2f\u8def"]):
        return "curve_road"
    if _contains_any(text, ["four-way", "four way", "\u56db\u5c94", "\u56db\u53c9"]):
        return "four_way_intersection"
    if _contains_any(text, ["t-intersection", "three-way", "y-intersection", "\u4e09\u5c94", "\u4e09\u53c9", "y \u5b57", "t \u5b57"]):
        return "t_intersection"
    if _contains_any(text, ["multi lane", "multi-lane", "straight", "\u591a\u8f66\u9053", "\u76f4\u8def"]):
        return "multi_lane_straight"
    return ""


def _contains_any(text: str, tokens: list[str]) -> bool:
    return any(token in text for token in tokens)


_ACTUAL_CHINESE_VEHICLE_NUMBERS = {
    "\u4e00": 1,
    "\u4e8c": 2,
    "\u4e24": 2,
    "\u4e09": 3,
    "\u56db": 4,
    "\u4e94": 5,
    "\u516d": 6,
    "\u4e03": 7,
    "\u516b": 8,
    "\u4e5d": 9,
    "\u5341": 10,
}


def _parse_actual_chinese_vehicle_count(
    text: str,
    *,
    background_only: bool = False,
    exclude_background: bool = False,
) -> int | None:
    count_token = r"(?P<count>\d+|[\u4e00\u4e8c\u4e24\u4e09\u56db\u4e94\u516d\u4e03\u516b\u4e5d\u5341])"
    if background_only:
        pattern = rf"{count_token}\s*(?:\u8f86|\u53f0)?\s*\u80cc\u666f(?:\u8f66\u8f86|\u8f66)"
    else:
        pattern = rf"{count_token}\s*(?:\u8f86\u8f66|\u8f86|\u53f0\u8f66|\u53f0|\u8f66)"
    for match in re.finditer(pattern, text):
        if exclude_background and "\u80cc\u666f" in text[match.end() : match.end() + 4]:
            continue
        token = match.group("count")
        value = int(token) if token.isdigit() else _ACTUAL_CHINESE_VEHICLE_NUMBERS[token]
        if 1 <= value <= 30:
            return value
    return None


def _parse_total_vehicle_count(text: str) -> int | None:
    actual_count = _parse_actual_chinese_vehicle_count(text, exclude_background=True)
    if actual_count is not None:
        return actual_count
    english_match = re.search(r"(\d+)\s*(?:vehicles?|cars?|actors?)", text, re.IGNORECASE)
    if english_match and "background" not in text[english_match.start() : english_match.end() + 14].lower():
        value = int(english_match.group(1))
        if 1 <= value <= 30:
            return value
    english_numbers = {
        "one": 1,
        "two": 2,
        "three": 3,
        "four": 4,
        "five": 5,
        "six": 6,
        "seven": 7,
        "eight": 8,
        "nine": 9,
        "ten": 10,
    }
    for token, value in english_numbers.items():
        pattern = rf"\b{token}\s+(?:vehicles?|cars?|actors?)\b"
        match = re.search(pattern, text, re.IGNORECASE)
        if match and "background" not in text[match.start() : match.end() + 14].lower():
            return value
    match = re.search(r"(\d+)\s*(?:辆车|辆|车)", text)
    if match and "背景" not in text[match.start() : match.end() + 3]:
        value = int(match.group(1))
        if 1 <= value <= 30:
            return value
    chinese_numbers = _chinese_vehicle_numbers()
    for token, value in chinese_numbers.items():
        for suffix in ["辆车", "辆", "车", "台车"]:
            needle = f"{token}{suffix}"
            position = text.find(needle)
            if position >= 0 and "背景" not in text[position : position + len(needle) + 3]:
                return value
    return None


def _parse_background_vehicle_count(text: str) -> int | None:
    actual_count = _parse_actual_chinese_vehicle_count(text, background_only=True)
    if actual_count is not None:
        return actual_count
    english_match = re.search(r"(\d+)\s*background\s*(?:vehicles?|cars?|actors?)", text, re.IGNORECASE)
    if english_match:
        value = int(english_match.group(1))
        if 1 <= value <= 30:
            return value
    english_numbers = {
        "one": 1,
        "two": 2,
        "three": 3,
        "four": 4,
        "five": 5,
        "six": 6,
        "seven": 7,
        "eight": 8,
        "nine": 9,
        "ten": 10,
    }
    for token, value in english_numbers.items():
        if re.search(rf"\b{token}\s+background\s+(?:vehicles?|cars?|actors?)\b", text, re.IGNORECASE):
            return value
    match = re.search(r"(\d+)\s*(?:辆|台)?背景车", text)
    if match:
        value = int(match.group(1))
        if 1 <= value <= 30:
            return value
    for token, value in _chinese_vehicle_numbers().items():
        if f"{token}辆背景车" in text or f"{token}台背景车" in text or f"{token}背景车" in text:
            return value
    return None


def _parse_vehicle_count(text: str) -> int | None:
    actual_count = _parse_actual_chinese_vehicle_count(text)
    if actual_count is not None:
        return actual_count
    english_match = re.search(r"(\d+)\s*(?:vehicles?|cars?|actors?)", text, re.IGNORECASE)
    if english_match:
        value = int(english_match.group(1))
        if 1 <= value <= 30:
            return value
    english_numbers = {
        "one": 1,
        "two": 2,
        "three": 3,
        "four": 4,
        "five": 5,
        "six": 6,
        "seven": 7,
        "eight": 8,
        "nine": 9,
        "ten": 10,
    }
    for token, value in english_numbers.items():
        if re.search(rf"\b{token}\s+(?:vehicles?|cars?|actors?)\b", text, re.IGNORECASE):
            return value
    match = re.search(r"(\d+)\s*(?:辆车|辆|车)", text)
    if match:
        value = int(match.group(1))
        if 1 <= value <= 30:
            return value
    for token, value in _chinese_vehicle_numbers().items():
        if (
            f"{token}辆车" in text
            or f"{token}辆" in text
            or f"{token}车" in text
            or f"{token}台车" in text
        ):
            return value
    return None


def _chinese_vehicle_numbers() -> dict[str, int]:
    return {
        "一": 1,
        "二": 2,
        "两": 2,
        "三": 3,
        "四": 4,
        "五": 5,
        "六": 6,
        "七": 7,
        "八": 8,
        "九": 9,
        "十": 10,
    }
