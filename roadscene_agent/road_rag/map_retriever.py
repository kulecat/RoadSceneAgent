"""Road structure retrieval with hard filters and lightweight semantic ranking."""

from __future__ import annotations

import math
from itertools import combinations
from pathlib import Path

from shapely.geometry import LineString, MultiPoint, Point

from roadscene_agent.road_rag.map_database import DEFAULT_MAP_ROOT, MapDatabase, MapRecord
from roadscene_agent.road_rag.map_constraints import (
    MapGenerationConstraints,
    evaluate_map_generation_constraints,
    extract_map_generation_constraints,
)
from roadscene_agent.road_rag.query_parser import parse_scenario_query
from roadscene_agent.road_rag.schemas import (
    MapFailure,
    RetrievalReport,
    RetrievalResult,
    RouteTemplate,
    ScenarioQuery,
)
from roadscene_agent.road_rag.scoring import combined_score


class MapRetrievalError(RuntimeError):
    def __init__(self, message: str, report: RetrievalReport) -> None:
        super().__init__(message)
        self.report = report


class MapRetriever:
    def __init__(self, database: MapDatabase | str | Path | None = None) -> None:
        if database is None:
            self.database = MapDatabase(DEFAULT_MAP_ROOT).load()
        elif isinstance(database, MapDatabase):
            self.database = database
            if not self.database.records:
                self.database.load()
        else:
            self.database = MapDatabase(database).load()

    def retrieve(
        self,
        request: str | ScenarioQuery,
        top_k: int = 3,
        map_constraints: MapGenerationConstraints | None = None,
    ) -> RetrievalReport:
        query = parse_scenario_query(request) if isinstance(request, str) else request
        results: list[RetrievalResult] = []
        failures: list[MapFailure] = []

        for record in self.database:
            route_candidates, conflict_points, route_feasibility, reasons = self._evaluate_record(
                record,
                query,
                map_constraints=map_constraints,
            )
            if reasons:
                failures.append(MapFailure(map_id=record.map_id, reasons=reasons))
                continue

            score = combined_score(query, record, route_feasibility)
            result = RetrievalResult(
                map_info=record.map_info,
                score=score,
                route_candidates=route_candidates,
                conflict_points=conflict_points,
                reasons=["hard filters passed"],
            )
            results.append(result)

        results.sort(key=lambda item: item.score.total, reverse=True)
        return RetrievalReport(query=query, results=results[:top_k], failures=failures)

    def retrieve_best(
        self,
        request: str | ScenarioQuery,
        map_constraints: MapGenerationConstraints | None = None,
    ) -> RetrievalResult:
        report = self.retrieve(request, top_k=1, map_constraints=map_constraints)
        if not report.results:
            raise MapRetrievalError("No map satisfies the scenario query.", report)
        return report.results[0]

    def _evaluate_record(
        self,
        record: MapRecord,
        query: ScenarioQuery,
        map_constraints: MapGenerationConstraints | None = None,
    ) -> tuple[list[RouteTemplate], list[tuple[float, float]], float, list[str]]:
        map_info = record.map_info
        reasons: list[str] = []
        hard_constraints = map_constraints or extract_map_generation_constraints(query)

        if query.required_road_types and map_info.road_type not in query.required_road_types:
            reasons.append(
                f"road_type {map_info.road_type!r} not in required types {query.required_road_types}"
            )

        missing_tags = sorted(set(query.required_tags) - set(map_info.tags))
        if missing_tags:
            reasons.append(f"missing required tags: {missing_tags}")

        for key, expected in query.required_topology.items():
            actual = map_info.topology.get(key)
            if actual != expected:
                reasons.append(f"topology mismatch: {key} expected {expected!r}, got {actual!r}")

        reasons.extend(evaluate_map_generation_constraints(map_info, hard_constraints))

        route_candidates, route_reasons = self._select_route_candidates(record, query)
        reasons.extend(route_reasons)

        if query.actor_requirements:
            route_feasibility = 1.0 if len(route_candidates) == len(query.actor_requirements) and not route_reasons else 0.0
        else:
            route_feasibility = 1.0 if route_candidates and not route_reasons else 0.0
        conflict_points: list[tuple[float, float]] = []
        if query.requires_conflict_point and not route_reasons:
            require_distinct_approaches = self._requires_distinct_core_approaches(query)
            conflict_points = self._compute_conflict_points(record, route_candidates)
            if require_distinct_approaches:
                conflict_points = self._filter_forward_conflict_points(record, route_candidates, conflict_points)
            if require_distinct_approaches and self._core_routes_share_start_approach(route_candidates):
                alternative_routes, alternative_points = self._select_conflicting_route_candidates(
                    record,
                    query,
                    require_distinct_start_approach=True,
                )
                if alternative_points:
                    route_candidates = alternative_routes
                    conflict_points = alternative_points
                else:
                    conflict_points = []
                    reasons.append("selected core route templates share the same start approach")
            if not conflict_points:
                alternative_routes, alternative_points = self._select_conflicting_route_candidates(
                    record,
                    query,
                    require_distinct_start_approach=require_distinct_approaches,
                )
                if alternative_points:
                    route_candidates = alternative_routes
                    conflict_points = alternative_points
            if not conflict_points:
                reasons.append("no conflict point found between selected route templates")

        return route_candidates, conflict_points, route_feasibility, reasons

    def _select_route_candidates(
        self,
        record: MapRecord,
        query: ScenarioQuery,
    ) -> tuple[list[RouteTemplate], list[str]]:
        map_info = record.map_info
        reasons: list[str] = []

        if not query.actor_requirements:
            candidates = list(map_info.route_templates)
            invalid = [route.name for route in candidates if not self._route_is_valid(record, route)]
            if invalid:
                reasons.append(f"invalid route templates: {invalid}")
            return candidates, reasons

        selected: list[RouteTemplate] = []
        for actor in query.actor_requirements:
            matches = [
                route
                for route in map_info.route_templates
                if self._route_matches_actor(record, route, actor)
                and (route.actor_role in (None, actor.role))
            ]
            matches = [route for route in matches if self._route_is_valid(record, route)]
            unused_matches = [route for route in matches if route.name not in {item.name for item in selected}]
            if unused_matches:
                matches = unused_matches
            if selected:
                matches.sort(
                    key=lambda route: self._relation_score(record, selected[0], route, actor.relation),
                    reverse=True,
                )
            if not matches:
                reasons.append(
                    f"no valid route template for actor role={actor.role!r}, "
                    f"maneuver={actor.maneuver!r}, relation={actor.relation!r}"
                )
                continue
            selected.append(matches[0])

        return selected, reasons

    def _select_conflicting_route_candidates(
        self,
        record: MapRecord,
        query: ScenarioQuery,
        require_distinct_start_approach: bool = False,
    ) -> tuple[list[RouteTemplate], list[tuple[float, float]]]:
        if len(query.actor_requirements) < 2:
            return [], []

        first_actor, second_actor = query.actor_requirements[:2]
        first_candidates = [
            route
            for route in record.map_info.route_templates
            if self._route_matches_actor(record, route, first_actor) and self._route_is_valid(record, route)
        ]
        second_candidates = [
            route
            for route in record.map_info.route_templates
            if self._route_matches_actor(record, route, second_actor) and self._route_is_valid(record, route)
        ]

        for first in first_candidates:
            ranked_second = sorted(
                [route for route in second_candidates if route.name != first.name],
                key=lambda route: self._relation_score(record, first, route, second_actor.relation),
                reverse=True,
            )
            for second in ranked_second:
                if require_distinct_start_approach and self._core_routes_share_start_approach([first, second]):
                    continue
                conflict_points = self._compute_conflict_points(record, [first, second])
                if require_distinct_start_approach:
                    conflict_points = self._filter_forward_conflict_points(record, [first, second], conflict_points)
                if conflict_points:
                    return [first, second], conflict_points
        return [], []

    def _requires_distinct_core_approaches(self, query: ScenarioQuery) -> bool:
        if query.scenario_type in {
            "left_turn_conflict",
            "right_turn_conflict",
            "turn_vs_straight_collision",
            "crossing_conflict",
        }:
            return True
        maneuvers = {actor.maneuver for actor in query.actor_requirements[:2]}
        return bool(
            query.requires_conflict_point
            and maneuvers & {"left_turn", "right_turn"}
            and "rear_end" not in query.scenario_type
            and "cut_in" not in query.scenario_type
            and "roundabout" not in query.scenario_type
        )

    def _core_routes_share_start_approach(self, routes: list[RouteTemplate]) -> bool:
        if len(routes) < 2:
            return False
        first, second = routes[0], routes[1]
        first_approach = self._route_start_approach(first)
        second_approach = self._route_start_approach(second)
        return bool(first_approach and second_approach and first_approach == second_approach)

    def _route_start_approach(self, route: RouteTemplate) -> str:
        if not route.lane_sequence:
            return ""
        lane_id = route.lane_sequence[0]
        parts = lane_id.split("_")
        if len(parts) >= 2 and parts[0] == "arm":
            return "_".join(parts[:2])
        return lane_id

    def _filter_forward_conflict_points(
        self,
        record: MapRecord,
        routes: list[RouteTemplate],
        points: list[tuple[float, float]],
    ) -> list[tuple[float, float]]:
        if len(routes) < 2:
            return points
        first_points = self._route_points(record, routes[0])
        second_points = self._route_points(record, routes[1])
        return [
            point
            for point in points
            if self._point_is_forward_on_route(point, first_points)
            and self._point_is_forward_on_route(point, second_points)
        ]

    def _point_is_forward_on_route(self, point: tuple[float, float], route_points: list[tuple[float, float]]) -> bool:
        route_length = self._polyline_length(route_points)
        if route_length <= 0.0:
            return False
        s = self._project_point_s(point, route_points)
        min_progress = min(2.0, max(0.2, route_length * 0.05))
        return min_progress <= s <= route_length

    def _project_point_s(self, point: tuple[float, float], route_points: list[tuple[float, float]]) -> float:
        best_s = 0.0
        best_distance = float("inf")
        travelled = 0.0
        for start, end in zip(route_points, route_points[1:]):
            dx = end[0] - start[0]
            dy = end[1] - start[1]
            length_sq = dx * dx + dy * dy
            if length_sq == 0.0:
                continue
            ratio = max(0.0, min(1.0, ((point[0] - start[0]) * dx + (point[1] - start[1]) * dy) / length_sq))
            projection = (start[0] + ratio * dx, start[1] + ratio * dy)
            distance = math.hypot(point[0] - projection[0], point[1] - projection[1])
            segment_length = math.sqrt(length_sq)
            if distance < best_distance:
                best_distance = distance
                best_s = travelled + ratio * segment_length
            travelled += segment_length
        return best_s

    def _polyline_length(self, route_points: list[tuple[float, float]]) -> float:
        return sum(
            math.hypot(end[0] - start[0], end[1] - start[1])
            for start, end in zip(route_points, route_points[1:])
        )

    def _route_matches_actor(self, record: MapRecord, route: RouteTemplate, actor) -> bool:
        if route.maneuver == actor.maneuver:
            return True
        if actor.maneuver == "straight" and self._allow_three_way_through_route(record):
            return route.maneuver in {"left_turn", "right_turn"}
        if actor.maneuver in {"cut_in", "lane_change"} and route.maneuver == "straight":
            return True
        if actor.maneuver == "merge":
            return route.maneuver == "merge" or self._route_uses_ramp(record, route)
        return False

    def _allow_three_way_through_route(self, record: MapRecord) -> bool:
        if record.map_info.road_type != "t_intersection":
            return False
        has_straight = any(route.maneuver == "straight" for route in record.map_info.route_templates)
        return not has_straight

    def _route_uses_ramp(self, record: MapRecord, route: RouteTemplate) -> bool:
        lane_ids = route.lane_sequence
        if any("ramp" in lane_id.lower() for lane_id in lane_ids):
            return True
        lanes = record.map_info.lane_by_id()
        return any("ramp" in " ".join(lanes[lane_id].tags).lower() for lane_id in lane_ids if lane_id in lanes)

    def _relation_score(
        self,
        record: MapRecord,
        reference: RouteTemplate,
        candidate: RouteTemplate,
        relation: str | None,
    ) -> float:
        if relation == "merge":
            return 1.0 if self._route_uses_ramp(record, candidate) else 0.0

        reference_direction = self._route_direction(record, reference)
        candidate_direction = self._route_direction(record, candidate)
        if reference_direction is None or candidate_direction is None:
            return 0.0

        dot = reference_direction[0] * candidate_direction[0] + reference_direction[1] * candidate_direction[1]
        if relation == "opposite_direction":
            return max(0.0, min(1.0, (-dot + 1.0) / 2.0))
        if relation in {"same_direction", "adjacent_lane"}:
            return max(0.0, min(1.0, (dot + 1.0) / 2.0))
        return 0.5

    def _route_direction(self, record: MapRecord, route: RouteTemplate) -> tuple[float, float] | None:
        points = self._route_points(record, route)
        if len(points) < 2:
            return None
        start = points[0]
        end = points[-1]
        dx = end[0] - start[0]
        dy = end[1] - start[1]
        length = math.hypot(dx, dy)
        if length == 0:
            return None
        return (dx / length, dy / length)

    def _route_is_valid(self, record: MapRecord, route: RouteTemplate) -> bool:
        map_info = record.map_info
        lanes = map_info.lane_by_id()
        if not route.lane_sequence:
            return False
        if any(lane_id not in lanes for lane_id in route.lane_sequence):
            return False

        graph_edges = set(map_info.lane_graph.edges)
        for start, end in zip(route.lane_sequence, route.lane_sequence[1:]):
            lane_successors = set(lanes[start].successors)
            if (start, end) not in graph_edges and end not in lane_successors:
                return False
        return True

    def _route_points(self, record: MapRecord, route: RouteTemplate) -> list[tuple[float, float]]:
        lanes = record.map_info.lane_by_id()
        points: list[tuple[float, float]] = []
        for lane_id in route.lane_sequence:
            for point in lanes[lane_id].centerline:
                point_tuple = (float(point[0]), float(point[1]))
                if not points or points[-1] != point_tuple:
                    points.append(point_tuple)
        return points

    def _compute_conflict_points(
        self,
        record: MapRecord,
        routes: list[RouteTemplate],
    ) -> list[tuple[float, float]]:
        points: list[tuple[float, float]] = []
        for first, second in combinations(routes, 2):
            first_points = self._route_points(record, first)
            second_points = self._route_points(record, second)
            if len(first_points) < 2 or len(second_points) < 2:
                continue

            intersection = LineString(first_points).intersection(LineString(second_points))
            for point in self._extract_points(intersection):
                rounded = (round(float(point.x), 3), round(float(point.y), 3))
                if rounded not in points:
                    points.append(rounded)
        return points

    def _extract_points(self, geometry) -> list[Point]:
        if geometry.is_empty:
            return []
        if isinstance(geometry, Point):
            return [geometry]
        if isinstance(geometry, MultiPoint):
            return list(geometry.geoms)
        if hasattr(geometry, "geoms"):
            points: list[Point] = []
            for item in geometry.geoms:
                points.extend(self._extract_points(item))
            return points
        representative = geometry.representative_point()
        return [representative]
