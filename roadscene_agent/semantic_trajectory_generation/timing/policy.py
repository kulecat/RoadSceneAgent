"""Semantic timing policies for interaction anchors."""

from __future__ import annotations

from roadscene_agent.semantic_trajectory_generation.schemas import AnchorPlan, InteractionTimingPolicy, ManeuverSpec

PolicyDefaults = dict[str, tuple[str, float, tuple[float, float], tuple[float, float], str]]


POLICY_DEFAULTS: PolicyDefaults = {
    "cut_in": ("risk_before_reference", -0.5, (-0.8, -0.2), (-1.0, 1.0), "intruder should enter before ego reaches the gap"),
    "lane_change_close_interaction": (
        "risk_slightly_before_or_parallel",
        -0.2,
        (-0.3, 0.2),
        (-1.0, 1.0),
        "target-lane vehicle should be near the lane-change midpoint",
    ),
    "rear_end": ("risk_after_reference", 0.4, (0.2, 1.0), (-0.5, 1.5), "rear actor arrives after the leading actor"),
    "left_turn_conflict": ("near_simultaneous", 0.0, (-0.2, 0.2), (-0.8, 0.8), "actors should overlap at the conflict point"),
    "merge_conflict": ("near_simultaneous", 0.0, (-0.4, 0.4), (-1.0, 1.0), "merge and mainline actors overlap near merge point"),
    "pedestrian_crossing": ("risk_after_reference", 0.6, (0.2, 1.2), (-0.5, 1.5), "vehicle reaches conflict area after pedestrian enters"),
}


def build_interaction_timing_policy(anchor_plan: AnchorPlan, maneuver_spec: ManeuverSpec) -> InteractionTimingPolicy:
    interaction_type = anchor_plan.interaction.type
    arrival_order, default_delta, delta_range, risk_window, note = POLICY_DEFAULTS.get(
        interaction_type,
        ("near_simultaneous", 0.0, (-0.5, 0.5), (-1.0, 1.0), "default near-simultaneous interaction policy"),
    )
    risk_target = maneuver_spec.risk_target
    delta_t = float(risk_target.get("delta_t", maneuver_spec.default_parameters.get("arrival_delta", default_delta)))
    delta_t = max(delta_range[0], min(delta_range[1], delta_t))
    return InteractionTimingPolicy(
        interaction_id=anchor_plan.interaction.id,
        interaction_type=interaction_type,
        reference_actor_id=anchor_plan.interaction.ego_actor_id,
        risk_actor_id=anchor_plan.interaction.target_actor_id,
        arrival_order=arrival_order,
        delta_t=round(delta_t, 3),
        delta_t_range=delta_range,
        risk_window=risk_window,
        target_ttc=anchor_plan.interaction.target_ttc,
        target_min_distance=anchor_plan.interaction.target_min_distance,
        collision_expected=anchor_plan.interaction.collision_expected,
        notes=[note],
    )
