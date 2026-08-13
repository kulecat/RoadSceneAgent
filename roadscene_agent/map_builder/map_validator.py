"""Validation checks for generated MapInfo assets."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

from roadscene_agent.road_rag.schemas import MapInfo


@dataclass
class ValidationIssue:
    severity: str
    message: str
    field: str | None = None


@dataclass
class ValidationReport:
    map_id: str
    passed: bool
    issues: list[ValidationIssue] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {
            "map_id": self.map_id,
            "passed": self.passed,
            "issues": [
                {"severity": issue.severity, "message": issue.message, "field": issue.field}
                for issue in self.issues
            ],
        }

    def write_json(self, path: str | Path) -> Path:
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        with target.open("w", encoding="utf-8") as fh:
            json.dump(self.to_dict(), fh, ensure_ascii=False, indent=2)
        return target


def validate_map_info(map_info: MapInfo, base_dir: str | Path | None = None) -> ValidationReport:
    issues: list[ValidationIssue] = []
    lane_ids = [lane.lane_id for lane in map_info.lanes]
    lane_id_set = set(lane_ids)

    if len(lane_ids) != len(lane_id_set):
        issues.append(ValidationIssue("error", "duplicate lane_id values found", "lanes"))

    if not map_info.lanes:
        issues.append(ValidationIssue("error", "map has no lanes", "lanes"))

    for lane in map_info.lanes:
        if len(lane.centerline) < 2:
            issues.append(ValidationIssue("error", f"lane {lane.lane_id} has fewer than 2 centerline points", "lanes"))
        if not lane.boundary_left or not lane.boundary_right:
            issues.append(ValidationIssue("warning", f"lane {lane.lane_id} is missing approximated boundaries", "lanes"))
        for successor in lane.successors:
            if successor not in lane_id_set:
                issues.append(ValidationIssue("error", f"lane {lane.lane_id} has unknown successor {successor}", "lanes"))
        for predecessor in lane.predecessors:
            if predecessor not in lane_id_set:
                issues.append(ValidationIssue("error", f"lane {lane.lane_id} has unknown predecessor {predecessor}", "lanes"))

    for start, end in map_info.lane_graph.edges:
        if start not in lane_id_set or end not in lane_id_set:
            issues.append(ValidationIssue("error", f"lane graph edge references unknown lane: {start}->{end}", "lane_graph"))

    for route in map_info.route_templates:
        if not route.lane_sequence:
            issues.append(ValidationIssue("error", f"route {route.name} has empty lane_sequence", "route_templates"))
        for lane_id in route.lane_sequence:
            if lane_id not in lane_id_set:
                issues.append(ValidationIssue("error", f"route {route.name} references unknown lane {lane_id}", "route_templates"))
        for start, end in zip(route.lane_sequence, route.lane_sequence[1:]):
            lane = map_info.lane_by_id().get(start)
            graph_ok = (start, end) in set(map_info.lane_graph.edges)
            successor_ok = lane is not None and end in lane.successors
            if not graph_ok and not successor_ok:
                issues.append(ValidationIssue("error", f"route {route.name} is not connected at {start}->{end}", "route_templates"))

    if base_dir is not None:
        check_asset_exists(map_info.files.bev_image, Path(base_dir), issues, "files.bev_image", required=False)
        check_asset_exists(map_info.files.sumo_net, Path(base_dir), issues, "files.sumo_net", required=False)
        check_asset_exists(map_info.files.osm, Path(base_dir), issues, "files.osm", required=False)

    passed = not any(issue.severity == "error" for issue in issues)
    return ValidationReport(map_id=map_info.map_id, passed=passed, issues=issues)


def check_asset_exists(
    value: str | None,
    base_dir: Path,
    issues: list[ValidationIssue],
    field: str,
    required: bool,
) -> None:
    if not value:
        if required:
            issues.append(ValidationIssue("error", f"missing required asset path {field}", field))
        return

    path = Path(value)
    if not path.is_absolute():
        path = base_dir / path
    if not path.exists():
        issues.append(ValidationIssue("warning", f"asset path does not exist: {path}", field))
