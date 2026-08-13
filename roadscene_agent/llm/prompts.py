"""Prompts for module-1 and module-2 LLM planning."""

from __future__ import annotations

import json
from typing import Any

from roadscene_agent.road_rag.schemas import MapInfo, RetrievalResult

SUPPORTED_ROAD_TYPES = [
    "multi_lane_straight",
    "freeway_mainline",
    "freeway_ramp",
    "four_way_intersection",
    "t_intersection",
    "curve_road",
    "roundabout",
]

SUPPORTED_SCENARIO_TYPES = [
    "lane_change_overtake_risk",
    "lane_change",
    "cut_in",
    "merge_conflict",
    "left_turn_conflict",
    "turn_conflict",
    "turn_vs_straight_collision",
    "right_turn_rear_end",
    "opposite_direction_conflict",
    "roundabout_merge_conflict",
    "generic",
]

PRIMITIVE_REGISTRY = [
    "route_follow",
    "lane_keep",
    "follow",
    "fast_approach",
    "accelerate",
    "decelerate",
    "stop_or_yield",
    "lane_change",
    "cut_in",
    "intrusion",
    "recover_to_lane_center",
    "merge",
    "turn_left",
    "turn_right",
    "roundabout_enter",
    "roundabout_circulate",
    "roundabout_exit",
]


def scenario_expansion_prompt(request: str) -> str:
    return f"""
You expand a brief autonomous-driving scenario request into a detailed, internally consistent scene description.
Return JSON only. Do not include markdown.

Schema:
{{
  "scenario_type": "left_turn_conflict",
  "road_type_hint": "t_intersection",
  "vehicle_count": 4,
  "detailed_description": "A detailed paragraph describing all actors, their routes, the lead-up, the key risk event, and background traffic.",
  "actors": [
    {{
      "actor_id": "ego",
      "role": "turning_vehicle",
      "vehicle_type": "vehicle",
      "initial_position": "left approach of the T-intersection",
      "intended_behavior": "turns through the intersection",
      "key_actions": ["approach intersection", "turn", "enter conflict area"],
      "risk_role": "reference_actor"
    }},
    {{
      "actor_id": "npc_attack",
      "role": "straight_conflict_vehicle",
      "vehicle_type": "vehicle",
      "initial_position": "opposing or cross traffic approach",
      "intended_behavior": "goes straight through the intersection",
      "key_actions": ["approach quickly", "enter conflict area"],
      "risk_role": "risk_actor"
    }}
  ],
  "timeline": [
    {{"step": 1, "name": "setup", "description": "Actors approach the intersection.", "involved_actors": ["ego", "npc_attack"], "expected_time_relation": "before conflict"}},
    {{"step": 2, "name": "conflict", "description": "The turning vehicle and straight vehicle reach the conflict point nearly simultaneously.", "involved_actors": ["ego", "npc_attack"], "expected_time_relation": "near simultaneous"}}
  ],
  "main_risk": "turning vehicle vs straight vehicle collision at T-intersection conflict point",
  "collision_expected": true,
  "reasoning_summary": "short explanation"
}}

Guidance:
- If the user only gives a small amount of detail, infer a plausible traffic story with clear roles.
- If the user asks for four vehicles, include ego, npc_attack, and two background vehicles.
- Use actor ids exactly: "ego", "npc_attack", "npc_bg_1", "npc_bg_2" when applicable.
- When the request describes a T/Y/three-way intersection, preserve or infer geometric details in the description:
  road shape, arm angles, total lane count, lanes per direction, and which approach each core actor enters from.
- For a Y-shaped three-way intersection with no explicit angles, describe it as three arms spaced about 120 degrees apart.
- For turn-vs-straight/crossing conflicts, place the risk actor on a different incoming approach from the ego unless the user explicitly asks for rear-end or same-lane behavior.
- Do not invent coordinates. Use natural-language route descriptions only.
- Keep the detailed description focused on route intent, interaction timing, and risk cause.

User request:
{request}
""".strip()


def map_aware_scenario_refinement_prompt(
    request: str,
    detailed_description: str,
    map_info: MapInfo,
    retrieval_result: RetrievalResult,
) -> str:
    summary: dict[str, Any] = {
        "map_id": map_info.map_id,
        "road_type": map_info.road_type,
        "description": map_info.description,
        "tags": map_info.tags,
        "topology": map_info.topology,
        "lane_count": len(map_info.lanes),
        "route_candidates": [route.model_dump(mode="json") for route in retrieval_result.route_candidates],
        "conflict_points": retrieval_result.conflict_points[:12],
        "available_route_templates": [route.model_dump(mode="json") for route in map_info.route_templates[:24]],
        "retrieval_features": map_info.retrieval_features.model_dump(mode="json"),
    }
    return f"""
You refine a driving scenario after RoadSceneAgent has selected a concrete map.
Return JSON only. Do not include markdown.

Your job:
- Expand the scenario so it uses the selected map's actual road type, route templates, and conflict points.
- Make the scene richer than the user's short request, but keep the same core risk.
- Separate the core dangerous actors from background traffic.
- If the map has enough routes, add 1-3 background vehicles that do not destroy the core interaction.
- Prefer diverse background behavior when routes exist: mix straight passing, left/right turns, slower following, and delayed non-conflict crossing instead of making every background vehicle go straight.
- For T/Y/three-way maps, explicitly mention the selected map's arm geometry, lane count, and incoming approach choice when the map description contains that information.
- For turn-vs-straight/crossing conflicts, the ego and risk actor must use different incoming approaches; do not describe both core actors as starting from the same arm.
- Do not invent coordinates, lane IDs, or route names as final bindings. Mention route intent in natural language only.
- Keep actor ids stable: "ego", "npc_attack", optional "npc_front", "npc_bg_1", "npc_bg_2", "npc_bg_3".

Schema:
{{
  "scenario_type": "turn_vs_straight_collision",
  "road_type_hint": "t_intersection",
  "vehicle_count": 4,
  "detailed_description": "A detailed map-aware paragraph describing route intent, setup, dangerous interaction, background traffic, and why this map supports the scenario.",
  "actors": [
    {{
      "actor_id": "ego",
      "role": "turning_vehicle",
      "vehicle_type": "vehicle",
      "initial_position": "approach that supports a turning route",
      "intended_behavior": "turns through the selected map's conflict area",
      "key_actions": ["approach", "turn", "enter conflict area"],
      "risk_role": "reference_actor"
    }},
    {{
      "actor_id": "npc_attack",
      "role": "straight_conflict_vehicle",
      "vehicle_type": "vehicle",
      "initial_position": "straight route that intersects the ego turn",
      "intended_behavior": "approaches the conflict point quickly",
      "key_actions": ["fast approach", "enter conflict area"],
      "risk_role": "risk_actor"
    }}
  ],
  "timeline": [
    {{"step": 1, "name": "setup", "description": "Actors approach their routes.", "involved_actors": ["ego", "npc_attack"], "expected_time_relation": "before conflict"}},
    {{"step": 2, "name": "core interaction", "description": "The core actors arrive near the same conflict area.", "involved_actors": ["ego", "npc_attack"], "expected_time_relation": "near simultaneous"}}
  ],
  "main_risk": "short risk description",
  "collision_expected": true,
  "reasoning_summary": "why this map supports the expanded scene"
}}

Original user request:
{request}

Initial expanded description:
{detailed_description}

Selected map summary:
{json.dumps(summary, ensure_ascii=False)}
""".strip()


def scenario_intent_prompt(request: str) -> str:
    return f"""
You convert autonomous-driving scenario requests into RoadSceneAgent map retrieval JSON.
Return JSON only. Do not include markdown.

Supported road types: {SUPPORTED_ROAD_TYPES}
Supported scenario types: {SUPPORTED_SCENARIO_TYPES}

Schema:
{{
  "intent": {{
    "scenario_type": "lane_change_overtake_risk",
    "required_road_types": ["multi_lane_straight"],
    "required_tags": ["synthetic", "clean", "multi_lane", "lane_change", "cut_in", "same_direction"],
    "required_topology": {{"has_adjacent_lane": true}},
    "actor_requirements": [
      {{"role": "ego", "maneuver": "straight", "relation": null}},
      {{"role": "npc", "maneuver": "straight", "relation": "adjacent_lane"}}
    ],
    "risk_requirements": {{"target_ttc": 1.5, "min_distance": 1.2, "collision_expected": false}},
    "requires_conflict_point": false,
    "semantic_text": "lane change overtake risk same direction adjacent lane fast approach",
    "reasoning_summary": "short explanation"
  }},
  "map_generation_hint": {{"road_type": "multi_lane_straight", "variant_count": 1}},
  "reasoning_summary": "short explanation"
}}

Guidance:
- If the user describes ego following a slow vehicle, changing lane/overtaking, and a fast vehicle in the target lane, use scenario_type "lane_change_overtake_risk".
- For lane_change_overtake_risk use required_road_types ["multi_lane_straight"] and tags ["synthetic","clean","multi_lane","lane_change","cut_in","same_direction"].
- required_tags are hard map filters. Only include physical map/route tags that can exist in map_info tags, such as "synthetic", "clean", "roundabout", "merge", "adjacent_lane", "multi_lane", "lane_change", "same_direction", "intersection", "left_turn", "right_turn", "straight". Do not put semantic event labels such as "merge_conflict", "rear_end_risk", "collision", or "near_miss" in required_tags; put them in scenario_type or semantic_text instead.
- For roundabout merge/entry/circulation close interactions, use scenario_type "roundabout_merge_conflict", required_road_types ["roundabout"], and map tags ["synthetic","clean","roundabout","merge","adjacent_lane"]. If the request specifies a three-arm roundabout, arm angles, or lane count, preserve those details in semantic_text.
- Use relation "adjacent_lane" for the target-lane risk vehicle.
- For map retrieval actor_requirements, use maneuver "straight" for ego and npc in lane-change/overtake/cut-in scenarios. Do not output "lane_change_left" as a map retrieval maneuver.
- If the user describes a T-intersection where ego turns and a straight/oncoming/crossing vehicle hits or conflicts with it, use scenario_type "turn_conflict" or "left_turn_conflict", required_road_types ["t_intersection"], tags ["synthetic","clean","intersection","t_intersection","left_turn","straight"] or ["synthetic","clean","intersection","t_intersection","right_turn","straight"], requires_conflict_point=true.
- For T-intersection turn conflicts, actor_requirements should include ego maneuver "left_turn" or "right_turn" and npc maneuver "straight" with relation "opposite_direction" or "cross_traffic".
- If the request says Y-shaped/Y-type/Y字/Y形 and no explicit angles are given, include "Y-shaped three-way intersection with 120-degree arm spacing" in semantic_text.
- If the request says four-lane/four lanes/四车道 for a three-way/T/Y intersection, include that phrase in semantic_text so map generation can create two lanes per direction.
- If the user expects impact/collision, set collision_expected=true.
- Keep all field names exactly as shown.

User request:
{request}
""".strip()


def maneuver_plan_prompt(request: str, map_info: MapInfo, retrieval_result: RetrievalResult) -> str:
    summary: dict[str, Any] = {
        "map_id": map_info.map_id,
        "road_type": map_info.road_type,
        "tags": map_info.tags,
        "topology": map_info.topology,
        "lane_count": len(map_info.lanes),
        "route_candidates": [route.model_dump(mode="json") for route in retrieval_result.route_candidates],
    }
    return f"""
You convert a user request and selected map summary into RoadSceneAgent module-2 JSON.
Return JSON only. Do not include markdown.

The only fully supported module-2 skill in this version is "lane_change_overtake_risk".
If the request is not this scenario, return supported=false and explain unsupported_reason.

For supported=true, return this schema:
{{
  "supported": true,
  "scenario_type": "lane_change_overtake_risk",
  "behavior_tree": {{
    "scenario_id": "will_be_overwritten",
    "scenario_type": "lane_change_overtake_risk",
    "actors": {{
      "ego": [
        {{"actor_id": "ego", "phase": "follow_front_vehicle", "purpose": "create overtaking motivation", "risk": null, "params": {{}}}},
        {{"actor_id": "ego", "phase": "execute_lane_change", "purpose": "overtake slow front vehicle", "risk": "target lane fast vehicle approaches", "params": {{}}}}
      ],
      "npc_front": [
        {{"actor_id": "npc_front", "phase": "slow_drive", "purpose": "trigger ego overtaking", "risk": null, "params": {{}}}}
      ],
      "npc_attack": [
        {{"actor_id": "npc_attack", "phase": "fast_approach", "purpose": "create close interaction", "risk": null, "params": {{}}}}
      ]
    }}
  }},
  "maneuver_spec": {{
    "scenario_id": "will_be_overwritten",
    "scenario_type": "lane_change_overtake_risk",
    "road_type": "multi_lane_straight",
    "actors": [
      {{"actor_id": "ego", "role": "lane_change_overtaking_vehicle", "primitive_sequence": ["follow","lane_change","lane_keep"], "lane_relation": "ego_initial_lane_to_left_neighbor", "relative_position": null, "interaction_role": "risk_subject", "speed_policy": "moderate_speed", "parameters": {{}}}},
      {{"actor_id": "npc_front", "role": "slow_leading_vehicle", "primitive_sequence": ["lane_keep"], "lane_relation": "same_as_ego_initial_lane", "relative_position": "ahead_of_ego", "interaction_role": "overtake_trigger", "speed_policy": "slow", "parameters": {{}}}},
      {{"actor_id": "npc_attack", "role": "fast_approaching_vehicle", "primitive_sequence": ["fast_approach"], "lane_relation": "ego_target_lane", "relative_position": "rear_to_interaction_point", "interaction_role": "risk_vehicle", "speed_policy": "fast", "parameters": {{}}}}
    ],
    "risk_target": {{"type": "lane_change_close_interaction", "target_ttc": 1.5, "target_min_distance": 1.2, "collision_expected": false, "request": ""}},
    "default_parameters": {{"front_vehicle_distance": 25.0, "ego_speed": 8.0, "front_speed": 5.0, "attack_speed": 11.0, "lane_change_duration": 4.0, "aggressiveness": 0.5}}
  }},
  "unsupported_reason": "",
  "reasoning_summary": "short explanation"
}}

User request:
{request}

Selected map summary:
{json.dumps(summary, ensure_ascii=False)}
""".strip()


def primitive_composition_prompt(
    request: str,
    detailed_description: str,
    map_info: MapInfo,
    retrieval_result: RetrievalResult,
) -> str:
    summary: dict[str, Any] = {
        "map_id": map_info.map_id,
        "road_type": map_info.road_type,
        "tags": map_info.tags,
        "topology": map_info.topology,
        "route_candidates": [route.model_dump(mode="json") for route in retrieval_result.route_candidates],
        "conflict_points": retrieval_result.conflict_points,
        "available_route_templates": [route.model_dump(mode="json") for route in map_info.route_templates[:24]],
        "primitive_registry": PRIMITIVE_REGISTRY,
    }
    return f"""
You create a RoadSceneAgent PrimitiveCompositionPlan.
Return JSON only. Do not include markdown.

The plan is for code execution. You may only use primitives from this registry:
{PRIMITIVE_REGISTRY}

Do not output XY coordinates. Select routes by route_source labels and let code bind them.

Schema:
{{
  "supported": true,
  "scenario_type": "turn_vs_straight_collision",
  "road_type": "t_intersection",
  "actors": [
    {{
      "actor_id": "ego",
      "role": "turning_vehicle",
      "route_source": "retrieved_turn_route",
      "target_speed": 5.5,
      "primitive_sequence": [
        {{"primitive": "turn_right", "phase": "turn_through_intersection", "route_source": "retrieved_turn_route", "target": "interaction_point", "parameters": {{}}}}
      ],
      "is_background": false,
      "notes": "ego uses the selected turning route"
    }},
    {{
      "actor_id": "npc_attack",
      "role": "straight_conflict_vehicle",
      "route_source": "retrieved_straight_route",
      "target_speed": 9.0,
      "primitive_sequence": [
        {{"primitive": "fast_approach", "phase": "straight_conflict_approach", "route_source": "retrieved_straight_route", "target": "interaction_point", "parameters": {{}}}}
      ],
      "is_background": false,
      "notes": "risk actor reaches the conflict point near the ego"
    }}
  ],
  "interactions": [
    {{
      "interaction_id": "interaction_1",
      "interaction_type": "turn_vs_straight_collision",
      "reference_actor_id": "ego",
      "risk_actor_id": "npc_attack",
      "conflict_point_source": "retrieval_conflict_point_0",
      "arrival_order": "near_simultaneous",
      "delta_t": 0.0,
      "target_ttc": 0.8,
      "target_min_distance": 0.6,
      "collision_expected": true
    }}
  ],
  "background_actors": [
    {{"actor_id": "npc_bg_1", "route_source": "unused_straight_route", "behavior": "route_follow", "target_speed": 4.5}},
    {{"actor_id": "npc_bg_2", "route_source": "unused_turn_route", "behavior": "route_follow", "target_speed": 4.0}}
  ],
  "required_primitives": ["turn_right", "fast_approach", "route_follow"],
  "unsupported_reason": "",
  "reasoning_summary": "short explanation"
}}

Route source labels supported by the code:
- retrieved_turn_route: first selected left_turn/right_turn route from retrieval candidates.
- retrieved_left_turn_route: first selected left_turn route.
- retrieved_right_turn_route: first selected right_turn route.
- retrieved_straight_route: first selected straight route.
- unused_straight_route: an unused straight route from the selected map.
- unused_turn_route: an unused left_turn/right_turn route from the selected map.

If the selected map has no usable turn route and straight route, return supported=false.
For turn-vs-straight/crossing conflicts, choose route sources so the core actors enter from different approaches.
Use background actors for extra traffic, but keep them away from the core conflict timing window.

Original user request:
{request}

Expanded scenario description:
{detailed_description}

Selected map summary:
{json.dumps(summary, ensure_ascii=False)}
""".strip()
