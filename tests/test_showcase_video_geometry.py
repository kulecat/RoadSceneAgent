from __future__ import annotations

import math

import pytest

from roadscene_agent.semantic_trajectory_generation.schemas import (
    TimedActorTrajectory,
    TimedTrajectory,
    TrajectoryPoint,
)
from roadscene_agent.showcase_video.geometry import (
    Pose2D,
    closest_clearance,
    first_contact,
    polygon_clearance,
    polygons_intersect,
    sample_core_contact,
    vehicle_corners,
)


def _point(t: float, x: float, y: float, yaw: float = 0.0) -> TrajectoryPoint:
    return TrajectoryPoint(t=t, x=x, y=y, yaw=yaw, v=5.0, curvature=0.0)


def _timed(second_y: float) -> TimedTrajectory:
    return TimedTrajectory(
        scenario_id="geometry_case",
        scenario_type="crossing",
        map_id="map",
        dt=0.1,
        actors=[
            TimedActorTrajectory(
                actor_id="ego",
                role="ego",
                route_lanes=["a"],
                start_time=0.0,
                trajectory=[_point(0.0, -6.0, 0.0), _point(1.0, 0.0, 0.0), _point(2.0, 6.0, 0.0)],
            ),
            TimedActorTrajectory(
                actor_id="npc_attack",
                role="risk_actor",
                route_lanes=["b"],
                start_time=0.0,
                trajectory=[
                    _point(0.0, 0.0, second_y - 6.0, math.pi / 2.0),
                    _point(1.0, 0.0, second_y, math.pi / 2.0),
                    _point(2.0, 0.0, second_y + 6.0, math.pi / 2.0),
                ],
            ),
        ],
    )


def test_touching_oriented_boxes_are_contact() -> None:
    first = vehicle_corners(Pose2D(0.0, 0.0, 0.0), length=4.6, width=2.0)
    second = vehicle_corners(Pose2D(4.6, 0.0, 0.0), length=4.6, width=2.0)

    assert polygons_intersect(first, second)
    assert polygon_clearance(first, second) == pytest.approx(0.0)


def test_rotated_separated_boxes_have_positive_clearance() -> None:
    first = vehicle_corners(Pose2D(0.0, 0.0, math.pi / 4.0))
    second = vehicle_corners(Pose2D(8.0, 0.0, -math.pi / 4.0))

    assert not polygons_intersect(first, second)
    assert polygon_clearance(first, second) > 1.0


def test_sample_core_contact_detects_crossing_collision() -> None:
    samples = sample_core_contact(_timed(second_y=0.0), sample_dt=0.02)
    event = first_contact(samples)

    assert event is not None
    assert 0.0 < event.t < 1.0
    assert event.intersects is True
    assert event.clearance_m == pytest.approx(0.0)


def test_closest_clearance_reports_non_contact_gap() -> None:
    samples = sample_core_contact(_timed(second_y=8.0), sample_dt=0.02)
    event = closest_clearance(samples)

    assert first_contact(samples) is None
    assert event is not None
    assert event.intersects is False
    assert event.clearance_m > 0.0
