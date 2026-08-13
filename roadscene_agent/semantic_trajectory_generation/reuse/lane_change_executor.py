"""Executable SceneFragment adapter for lane-change overtake risk."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field

from roadscene_agent.llm.schemas import PrimitiveCompositionPlan
from roadscene_agent.road_rag.schemas import MapInfo
from roadscene_agent.semantic_trajectory_generation.anchors.lane_change_overtake import solve_lane_change_overtake_anchors
from roadscene_agent.semantic_trajectory_generation.binding.lane_binder import bind_lane_change_overtake_map
from roadscene_agent.semantic_trajectory_generation.export.writer import write_json_data, write_json_model
from roadscene_agent.semantic_trajectory_generation.geometry.curvature import compute_curvatures
from roadscene_agent.semantic_trajectory_generation.geometry.frenet import frenet_to_cartesian
from roadscene_agent.semantic_trajectory_generation.primitives.fast_approach import fast_approach_points
from roadscene_agent.semantic_trajectory_generation.primitives.follow import follow_points
from roadscene_agent.semantic_trajectory_generation.primitives.lane_change import lane_change_points
from roadscene_agent.semantic_trajectory_generation.primitives.lane_keep import lane_keep_points
from roadscene_agent.semantic_trajectory_generation.primitives.style import style_report_entry
from roadscene_agent.semantic_trajectory_generation.refinement.interaction_refiner import refine_interaction_xy_path
from roadscene_agent.semantic_trajectory_generation.schemas import (
    FrenetActorPath,
    ManeuverActorSpec,
    ManeuverSpec,
    XYActorPath,
    XYPath,
    XYPoint,
)
from roadscene_agent.semantic_trajectory_generation.timing.optimizer import build_timed_trajectory
from roadscene_agent.semantic_trajectory_generation.timing.policy import build_interaction_timing_policy
from roadscene_agent.semantic_trajectory_generation.validation.validator import validate_lane_change_overtake
from roadscene_agent.semantic_trajectory_generation.visualization.plot import plot_semantic_scenario, plot_temporal_scenario


class LaneChangeFragmentResult(BaseModel):
    scenario_id: str
    output_dir: str
    primitive_composition_plan_path: str
    primitive_composer_report_path: str
    primitive_style_report_path: str
    map_binding_path: str
    anchor_plan_path: str
    frenet_path_path: str
    xy_path_path: str
    interaction_timing_policy_path: str
    refinement_report_path: str
    trajectory_path: str
    validation_report_path: str
    visualization_path: str
    temporal_visualization_path: str
    composer_report: dict[str, Any] = Field(default_factory=dict)


def execute_lane_change_overtake_fragment(
    scenario_id: str,
    output_dir: str | Path,
    map_info: MapInfo,
    plan: PrimitiveCompositionPlan,
    dt: float = 0.1,
) -> LaneChangeFragmentResult:
    maneuver_spec = _build_maneuver_spec_from_plan(scenario_id, plan)
    binding = bind_lane_change_overtake_map(map_info, maneuver_spec)
    anchor_plan = solve_lane_change_overtake_anchors(binding, maneuver_spec)
    frenet_paths = _generate_frenet_paths(map_info, binding, anchor_plan)
    xy_path = _convert_to_xy(scenario_id, map_info, frenet_paths, anchor_plan)
    timing_policy = build_interaction_timing_policy(anchor_plan, maneuver_spec)
    timed_initial = build_timed_trajectory(maneuver_spec.scenario_type, xy_path, anchor_plan, dt=dt, timing_policy=timing_policy)
    timed_initial, initial_validation = validate_lane_change_overtake(timed_initial, map_info, anchor_plan)
    xy_path, refinement_report = refine_interaction_xy_path(
        xy_path,
        timed_initial,
        map_info,
        anchor_plan,
        timing_policy,
        before_risk=initial_validation.risk,
        aggressiveness=float(maneuver_spec.default_parameters.get("aggressiveness", 0.5)),
    )
    timed = build_timed_trajectory(maneuver_spec.scenario_type, xy_path, anchor_plan, dt=dt, timing_policy=timing_policy)
    timed, validation_report = validate_lane_change_overtake(timed, map_info, anchor_plan)
    refinement_report.after_risk = validation_report.risk

    target_dir = Path(output_dir)
    target_dir.mkdir(parents=True, exist_ok=True)
    primitive_plan_path = write_json_model(plan, target_dir / "primitive_composition_plan.json")
    composer_report = {
        "scenario_type": "lane_change_overtake_risk",
        "skill_name": "lane_change_overtake_risk",
        "route_bindings": _route_bindings_from_binding(binding),
        "conflict_point": xy_path.interaction_point,
        "conflict_point_source": "lane_change_interaction_anchor",
        "validation_passed": validation_report.passed,
        "risk": validation_report.risk,
        "required_primitives": plan.required_primitives,
        "repair_suggestions": validation_report.repair_suggestions,
    }
    composer_report_path = write_json_data(composer_report, target_dir / "primitive_composer_report.json")
    style_report_path = write_json_data(
        _build_primitive_style_report(scenario_id, map_info.map_id, frenet_paths),
        target_dir / "primitive_style_report.json",
    )
    binding_path = write_json_model(binding, target_dir / "MapBinding.json")
    anchor_path = write_json_model(anchor_plan, target_dir / "AnchorPlan.json")
    frenet_path = write_json_data(
        {
            "scenario_id": scenario_id,
            "map_id": map_info.map_id,
            "actors": [actor.model_dump(mode="json") for actor in frenet_paths],
        },
        target_dir / "FrenetPath.json",
    )
    xy_path_file = write_json_model(xy_path, target_dir / "XYPath.json")
    timing_policy_path = write_json_model(timing_policy, target_dir / "interaction_timing_policy.json")
    refinement_path = write_json_model(refinement_report, target_dir / "refinement_report.json")
    trajectory_path = write_json_model(timed, target_dir / "trajectory.json")
    validation_path = write_json_model(validation_report, target_dir / "validation_report.json")
    visualization_path = plot_semantic_scenario(map_info, xy_path, timed, anchor_plan, target_dir / "visualization.png")
    temporal_visualization_path = plot_temporal_scenario(map_info, xy_path, timed, anchor_plan, target_dir / "temporal_visualization.png")
    return LaneChangeFragmentResult(
        scenario_id=scenario_id,
        output_dir=str(target_dir),
        primitive_composition_plan_path=str(primitive_plan_path),
        primitive_composer_report_path=str(composer_report_path),
        primitive_style_report_path=str(style_report_path),
        map_binding_path=str(binding_path),
        anchor_plan_path=str(anchor_path),
        frenet_path_path=str(frenet_path),
        xy_path_path=str(xy_path_file),
        interaction_timing_policy_path=str(timing_policy_path),
        refinement_report_path=str(refinement_path),
        trajectory_path=str(trajectory_path),
        validation_report_path=str(validation_path),
        visualization_path=str(visualization_path),
        temporal_visualization_path=str(temporal_visualization_path),
        composer_report=composer_report,
    )


def _build_maneuver_spec_from_plan(scenario_id: str, plan: PrimitiveCompositionPlan) -> ManeuverSpec:
    risk = plan.interactions[0] if plan.interactions else None
    return ManeuverSpec(
        scenario_id=scenario_id,
        scenario_type="lane_change_overtake_risk",
        actors=[
            ManeuverActorSpec(
                actor_id="ego",
                role="lane_change_overtaking_vehicle",
                primitive_sequence=["follow", "lane_change", "lane_keep"],
                lane_relation="ego_initial_lane_to_left_neighbor",
                interaction_role="risk_subject",
                speed_policy="moderate_speed",
            ),
            ManeuverActorSpec(
                actor_id="npc_front",
                role="slow_leading_vehicle",
                primitive_sequence=["lane_keep"],
                lane_relation="same_as_ego_initial_lane",
                relative_position="ahead_of_ego",
                interaction_role="overtake_trigger",
                speed_policy="slow",
            ),
            ManeuverActorSpec(
                actor_id="npc_attack",
                role="fast_approaching_vehicle",
                primitive_sequence=["fast_approach"],
                lane_relation="ego_target_lane",
                relative_position="rear_to_interaction_point",
                interaction_role="risk_vehicle",
                speed_policy="fast",
            ),
        ],
        risk_target={
            "type": "lane_change_close_interaction",
            "target_ttc": risk.target_ttc if risk else 1.5,
            "target_min_distance": risk.target_min_distance if risk else 1.2,
            "collision_expected": risk.collision_expected if risk else False,
        },
        default_parameters={
            "front_vehicle_distance": 25.0,
            "ego_speed": 8.0,
            "front_speed": 5.0,
            "attack_speed": 11.0,
            "lane_change_duration": 4.0,
            "aggressiveness": 0.5,
        },
    )


def _generate_frenet_paths(map_info: MapInfo, binding, anchor_plan) -> list[FrenetActorPath]:
    lanes = map_info.lane_by_id()
    params = anchor_plan.derived_parameters
    ego_lane = lanes[binding.lane_roles["ego_start_lane"]]
    target_lane = lanes[binding.lane_roles["ego_target_lane"]]
    ego_anchors = {anchor.name: anchor for anchor in anchor_plan.anchors["ego"]}
    front_anchors = {anchor.name: anchor for anchor in anchor_plan.anchors["npc_front"]}
    attack_anchors = {anchor.name: anchor for anchor in anchor_plan.anchors["npc_attack"]}

    ego_points = [
        *follow_points("ego", ego_lane.lane_id, ego_anchors["start"].s, ego_anchors["lane_change_start"].s, spacing=1.0),
        *lane_change_points("ego", ego_lane, target_lane, ego_anchors["lane_change_start"].s, ego_anchors["lane_change_end"].s, spacing=0.75)[1:],
        *lane_keep_points("ego", target_lane.lane_id, ego_anchors["lane_change_end"].s, ego_anchors["end"].s, phase="post_lane_change_overtake", spacing=1.0)[1:],
    ]
    return [
        FrenetActorPath(
            actor_id="ego",
            role="lane_change_overtaking_vehicle",
            route_lanes=[ego_lane.lane_id, target_lane.lane_id],
            target_speed=float(params["ego_speed"]),
            points=ego_points,
        ),
        FrenetActorPath(
            actor_id="npc_front",
            role="slow_leading_vehicle",
            route_lanes=[ego_lane.lane_id],
            target_speed=float(params["front_speed"]),
            points=lane_keep_points("npc_front", ego_lane.lane_id, front_anchors["start"].s, front_anchors["end"].s, phase="slow_drive", spacing=1.0),
        ),
        FrenetActorPath(
            actor_id="npc_attack",
            role="fast_approaching_vehicle",
            route_lanes=[target_lane.lane_id],
            target_speed=float(params["attack_speed"]),
            points=fast_approach_points("npc_attack", target_lane.lane_id, attack_anchors["start"].s, attack_anchors["end"].s, spacing=1.0),
        ),
    ]


def _build_primitive_style_report(
    scenario_id: str,
    map_id: str,
    frenet_paths: list[FrenetActorPath],
) -> dict[str, Any]:
    primitive_by_actor = {
        "ego": ("follow+lane_change+lane_keep", "normal"),
        "npc_front": ("lane_keep", None),
        "npc_attack": ("fast_approach", None),
    }
    actors = []
    for actor_path in frenet_paths:
        primitive, profile_type = primitive_by_actor.get(actor_path.actor_id, ("route_follow", None))
        actors.append(
            style_report_entry(
                actor_id=actor_path.actor_id,
                primitive=primitive,
                points=actor_path.points,
                style=None,
                profile_type=profile_type,
                lane_width=3.5,
                clamped=False,
            )
        )
    return {
        "scenario_id": scenario_id,
        "map_id": map_id,
        "actors": actors,
    }


def _route_bindings_from_binding(binding) -> dict[str, dict[str, Any]]:
    maneuver_by_actor = {
        "ego": "lane_change",
        "npc_front": "lane_keep",
        "npc_attack": "fast_approach",
    }
    return {
        actor.actor_id: {
            "name": "_".join(actor.route_lanes),
            "maneuver": maneuver_by_actor.get(actor.actor_id, "route_follow"),
            "lane_sequence": list(actor.route_lanes),
            "actor_role": actor.role,
            "relation": None,
            "tags": ["same_direction"] if actor.actor_id != "ego" else ["same_direction", "lane_change"],
        }
        for actor in binding.actor_bindings
    }


def _convert_to_xy(scenario_id: str, map_info: MapInfo, frenet_paths: list[FrenetActorPath], anchor_plan) -> XYPath:
    lanes = map_info.lane_by_id()
    actors: list[XYActorPath] = []
    for actor_path in frenet_paths:
        raw_points = []
        yaws = []
        for point in actor_path.points:
            xy, yaw = frenet_to_cartesian(lanes[point.lane_id].centerline, point.s, point.l)
            raw_points.append(xy)
            yaws.append(yaw)
        curvatures = compute_curvatures(raw_points)
        xy_points = [
            XYPoint(
                x=round(xy[0], 3),
                y=round(xy[1], 3),
                yaw=round(yaw, 6),
                curvature=round(curvature, 6),
                s=point.s,
                l=point.l,
                lane_id=point.lane_id,
                phase=point.phase,
            )
            for point, xy, yaw, curvature in zip(actor_path.points, raw_points, yaws, curvatures)
        ]
        actors.append(
            XYActorPath(
                actor_id=actor_path.actor_id,
                role=actor_path.role,
                route_lanes=actor_path.route_lanes,
                target_speed=actor_path.target_speed,
                points=xy_points,
                control_points=[(p.x, p.y) for p in xy_points[:: max(1, len(xy_points) // 5)]],
            )
        )
    interaction_xy, _yaw = frenet_to_cartesian(
        lanes[anchor_plan.interaction.ego_lane_id].centerline,
        anchor_plan.interaction.s,
        anchor_plan.interaction.l,
    )
    return XYPath(
        scenario_id=scenario_id,
        map_id=map_info.map_id,
        actors=actors,
        interaction_point=(round(interaction_xy[0], 3), round(interaction_xy[1], 3)),
    )
