"""Anchor solver for lane-change overtake risk."""

from __future__ import annotations

from roadscene_agent.semantic_trajectory_generation.schemas import Anchor, AnchorPlan, InteractionPlan, ManeuverSpec, MapBinding


def clamp(value: float, lower: float, upper: float) -> float:
    return max(lower, min(upper, value))


def solve_lane_change_overtake_anchors(binding: MapBinding, maneuver_spec: ManeuverSpec) -> AnchorPlan:
    params = maneuver_spec.default_parameters
    ego_speed = float(params.get("ego_speed", 8.0))
    front_speed = float(params.get("front_speed", 5.0))
    attack_speed = float(params.get("attack_speed", 11.0))
    front_distance = float(params.get("front_vehicle_distance", 25.0))
    lane_change_duration = float(params.get("lane_change_duration", 4.0))
    lane_change_length = clamp(ego_speed * lane_change_duration, 25.0, 45.0)
    route_length = binding.route_length

    s_start = clamp(0.08 * route_length, 8.0, 16.0)
    s_lc_start = clamp(0.32 * route_length, s_start + 22.0, route_length - lane_change_length - 35.0)
    s_lc_end = s_lc_start + lane_change_length
    s_interaction = s_lc_start + 0.5 * lane_change_length
    s_end = min(route_length - 8.0, s_lc_end + 32.0)

    front_s_start = min(route_length - 20.0, s_start + front_distance)
    front_s_end = min(route_length - 8.0, front_s_start + 65.0)
    attack_s_start = max(5.0, s_interaction - 52.0)
    attack_s_end = min(route_length - 8.0, s_interaction + 45.0)

    ego_lane = binding.lane_roles["ego_start_lane"]
    target_lane = binding.lane_roles["ego_target_lane"]
    lane_width = binding.lane_width
    interaction_l = lane_width * 0.5

    anchors = {
        "ego": [
            Anchor(actor_id="ego", name="start", lane_id=ego_lane, s=s_start, l=0.0, phase="lane_keep_before_event"),
            Anchor(actor_id="ego", name="follow_point", lane_id=ego_lane, s=s_lc_start - 8.0, l=0.0, phase="follow_front_vehicle"),
            Anchor(actor_id="ego", name="lane_change_start", lane_id=ego_lane, s=s_lc_start, l=0.0, phase="lane_change_start"),
            Anchor(actor_id="ego", name="interaction", lane_id=ego_lane, s=s_interaction, l=interaction_l, phase="lane_change_middle"),
            Anchor(actor_id="ego", name="lane_change_end", lane_id=target_lane, s=s_lc_end, l=0.0, phase="lane_change_end"),
            Anchor(actor_id="ego", name="end", lane_id=target_lane, s=s_end, l=0.0, phase="post_lane_change_overtake"),
        ],
        "npc_front": [
            Anchor(actor_id="npc_front", name="start", lane_id=ego_lane, s=front_s_start, l=0.0, phase="slow_drive"),
            Anchor(actor_id="npc_front", name="end", lane_id=ego_lane, s=front_s_end, l=0.0, phase="slow_drive"),
        ],
        "npc_attack": [
            Anchor(actor_id="npc_attack", name="start", lane_id=target_lane, s=attack_s_start, l=0.0, phase="fast_approach"),
            Anchor(actor_id="npc_attack", name="interaction", lane_id=target_lane, s=s_interaction, l=0.0, phase="risk_interaction"),
            Anchor(actor_id="npc_attack", name="end", lane_id=target_lane, s=attack_s_end, l=0.0, phase="continue_after_event"),
        ],
    }

    return AnchorPlan(
        scenario_id=maneuver_spec.scenario_id,
        map_id=binding.map_id,
        anchors=anchors,
        interaction=InteractionPlan(
            id="interaction_1",
            type="lane_change_close_interaction",
            ego_actor_id="ego",
            target_actor_id="npc_attack",
            ego_lane_id=ego_lane,
            target_lane_id=target_lane,
            s=round(s_interaction, 3),
            l=round(interaction_l, 3),
            target_ttc=float(maneuver_spec.risk_target.get("target_ttc", 1.5)),
            target_min_distance=float(maneuver_spec.risk_target.get("target_min_distance", 1.2)),
            collision_expected=bool(maneuver_spec.risk_target.get("collision_expected", False)),
        ),
        derived_parameters={
            "ego_speed": ego_speed,
            "front_speed": front_speed,
            "attack_speed": attack_speed,
            "lane_width": round(lane_width, 3),
            "front_vehicle_distance": front_distance,
            "lane_change_duration": lane_change_duration,
            "lane_change_length": round(lane_change_length, 3),
            "s_start": round(s_start, 3),
            "s_lane_change_start": round(s_lc_start, 3),
            "s_interaction": round(s_interaction, 3),
            "s_lane_change_end": round(s_lc_end, 3),
            "s_end": round(s_end, 3),
        },
    )
