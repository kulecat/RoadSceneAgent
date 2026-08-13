from __future__ import annotations

import math

from roadscene_agent.showcase_video.catalog import default_showcase_cases, load_case_bundle
from roadscene_agent.showcase_video.derivation import derive_outcome
from roadscene_agent.showcase_video.geometry import closest_clearance, first_contact, sample_core_contact


def _bundle(terrain: str):
    spec = next(item for item in default_showcase_cases() if item.terrain == terrain)
    return load_case_bundle(spec)


def test_four_way_derives_collision_and_near_miss_without_mutating_source() -> None:
    bundle = _bundle("four_way_intersection")
    source_json = bundle.timed.model_dump_json()

    collision = derive_outcome(bundle, "collision")
    near_miss = derive_outcome(bundle, "near_miss")

    collision_samples = sample_core_contact(collision.timed)
    near_miss_samples = sample_core_contact(near_miss.timed)
    near_event = closest_clearance(near_miss_samples)

    assert first_contact(collision_samples) is not None
    assert collision.first_contact is True
    assert first_contact(near_miss_samples) is None
    assert near_event is not None
    assert 0.2 <= near_event.clearance_m <= 1.2
    assert near_miss.first_contact is False
    assert "actual_min_ttc" not in collision.timed.risk_metrics
    assert "actual_min_ttc" not in near_miss.timed.risk_metrics
    assert bundle.timed.model_dump_json() == source_json


def test_non_roundabout_catalog_can_derive_both_outcomes() -> None:
    for terrain in {
        "multi_lane_straight",
        "freeway_mainline",
        "freeway_ramp",
        "four_way_intersection",
        "t_intersection",
        "curve_road",
        "y_intersection_120",
        "y_intersection_asymmetric",
    }:
        bundle = _bundle(terrain)
        assert derive_outcome(bundle, "collision").first_contact is True
        assert derive_outcome(bundle, "near_miss").first_contact is False


def test_roundabout_derivatives_have_continuous_visible_approaches() -> None:
    bundle = _bundle("roundabout")

    for outcome in ("collision", "near_miss"):
        variant = derive_outcome(bundle, outcome)
        core = {actor.actor_id: actor for actor in variant.timed.actors if actor.actor_id in {"ego", "npc_attack"}}
        samples = sample_core_contact(variant.timed)

        assert set(core) == {"ego", "npc_attack"}
        assert core["ego"].trajectory[0].t == core["npc_attack"].trajectory[0].t
        assert variant.event_time - core["ego"].trajectory[0].t >= 2.0
        for actor in core.values():
            steps = [
                math.hypot(second.x - first.x, second.y - first.y)
                for first, second in zip(actor.trajectory, actor.trajectory[1:])
            ]
            median = sorted(steps)[len(steps) // 2]
            assert max(steps) <= 3.0 * median
        if outcome == "collision":
            assert first_contact(samples) is not None
        else:
            assert first_contact(samples) is None
        assert variant.timed.risk_metrics["timing_policy"]["interaction_type"] == "roundabout_enter_merge_conflict"
