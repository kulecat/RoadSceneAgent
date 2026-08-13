"""Measure whether generated risks obey their semantic timing policies."""

from __future__ import annotations

import csv
import json
import math
from bisect import bisect_right
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field


class TimingSemanticCaseResult(BaseModel):
    case_id: str
    interaction_type: str
    reference_actor_id: str
    risk_actor_id: str
    policy_arrival_order: str
    expected_delta_t_range: list[float] = Field(default_factory=list)
    reference_arrival_time: float | None = None
    risk_arrival_time: float | None = None
    actual_delta_t: float | None = None
    arrival_order_passed: bool = False
    arrival_window_passed: bool = False
    risk_event_time: float | None = None
    min_distance: float | None = None
    phase_actor_id: str = ""
    risk_phase: str = ""
    expected_risk_phases: list[str] = Field(default_factory=list)
    risk_phase_passed: bool = False
    passed: bool = False
    failure_reasons: list[str] = Field(default_factory=list)


class TimingSemanticsReport(BaseModel):
    source_report: str
    analyzed_cases: int
    arrival_order_passed_cases: int
    arrival_window_passed_cases: int
    risk_phase_passed_cases: int
    passed_cases: int
    arrival_order_accuracy: float
    arrival_window_accuracy: float
    risk_phase_accuracy: float
    overall_pass_rate: float
    cases: list[TimingSemanticCaseResult]


_PHASE_EXPECTATIONS: dict[str, tuple[str, tuple[str, ...]]] = {
    "cut_in_risk": ("risk", ("cut_in", "post_cut_in")),
    "rear_end_risk": ("risk", ("fast_approach",)),
    "merge_conflict": ("risk", ("merge",)),
    "opposite_intrusion": ("risk", ("intrusion", "recover_after_intrusion")),
    "left_turn_vs_straight_conflict": ("reference", ("turn_left",)),
    "turn_vs_straight_collision": ("reference", ("turn_left", "turn_right")),
    "lane_change_close_interaction": ("reference", ("lane_change",)),
}


def analyze_timing_semantics(benchmark_report_path: str | Path) -> TimingSemanticsReport:
    report_path = Path(benchmark_report_path)
    benchmark = _read_json(report_path)
    results: list[TimingSemanticCaseResult] = []
    for case in benchmark.get("cases", []):
        if not isinstance(case, dict) or not case.get("passed"):
            continue
        case_dir = _case_dir(case, report_path.parent)
        scenario_dir = case_dir / "scenario" if (case_dir / "scenario").exists() else case_dir
        policy = _read_json(scenario_dir / "interaction_timing_policy.json")
        interaction_type = str(policy.get("interaction_type", ""))
        if interaction_type not in _PHASE_EXPECTATIONS:
            continue
        trajectory = _read_json(scenario_dir / "trajectory.json")
        xy_path = _read_json(scenario_dir / "XYPath.json")
        composer = _read_json(scenario_dir / "primitive_composer_report.json")
        results.append(
            _analyze_case(
                case_id=str(case.get("case_id", "")),
                policy=policy,
                trajectory=trajectory,
                xy_path=xy_path,
                conflict_point=_point(composer.get("conflict_point") or composer.get("interaction_point")),
            )
        )

    total = len(results)
    order_passed = sum(item.arrival_order_passed for item in results)
    window_passed = sum(item.arrival_window_passed for item in results)
    phase_passed = sum(item.risk_phase_passed for item in results)
    passed = sum(item.passed for item in results)
    return TimingSemanticsReport(
        source_report=str(report_path),
        analyzed_cases=total,
        arrival_order_passed_cases=order_passed,
        arrival_window_passed_cases=window_passed,
        risk_phase_passed_cases=phase_passed,
        passed_cases=passed,
        arrival_order_accuracy=_ratio(order_passed, total),
        arrival_window_accuracy=_ratio(window_passed, total),
        risk_phase_accuracy=_ratio(phase_passed, total),
        overall_pass_rate=_ratio(passed, total),
        cases=results,
    )


def write_timing_semantics_outputs(output_dir: str | Path, report: TimingSemanticsReport) -> None:
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    (output / "timing_semantics_report.json").write_text(report.model_dump_json(indent=2), encoding="utf-8")
    with (output / "timing_semantics_matrix.csv").open("w", encoding="utf-8", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(
            [
                "case_id",
                "interaction_type",
                "policy_arrival_order",
                "expected_delta_t_min",
                "expected_delta_t_max",
                "actual_delta_t",
                "arrival_order_passed",
                "arrival_window_passed",
                "risk_event_time",
                "min_distance",
                "phase_actor_id",
                "risk_phase",
                "expected_risk_phases",
                "risk_phase_passed",
                "passed",
                "failure_reasons",
            ]
        )
        for item in report.cases:
            writer.writerow(
                [
                    item.case_id,
                    item.interaction_type,
                    item.policy_arrival_order,
                    item.expected_delta_t_range[0] if item.expected_delta_t_range else "",
                    item.expected_delta_t_range[-1] if item.expected_delta_t_range else "",
                    item.actual_delta_t if item.actual_delta_t is not None else "",
                    item.arrival_order_passed,
                    item.arrival_window_passed,
                    item.risk_event_time if item.risk_event_time is not None else "",
                    item.min_distance if item.min_distance is not None else "",
                    item.phase_actor_id,
                    item.risk_phase,
                    ";".join(item.expected_risk_phases),
                    item.risk_phase_passed,
                    item.passed,
                    ";".join(item.failure_reasons),
                ]
            )
    (output / "timing_semantics_summary.md").write_text(_summary(report), encoding="utf-8")


def _analyze_case(
    *,
    case_id: str,
    policy: dict[str, Any],
    trajectory: dict[str, Any],
    xy_path: dict[str, Any],
    conflict_point: tuple[float, float] | None,
) -> TimingSemanticCaseResult:
    interaction_type = str(policy.get("interaction_type", ""))
    reference_id = str(policy.get("reference_actor_id", ""))
    risk_id = str(policy.get("risk_actor_id", ""))
    actors = {
        str(actor.get("actor_id")): actor.get("trajectory", [])
        for actor in trajectory.get("actors", [])
        if isinstance(actor, dict)
    }
    reference = actors.get(reference_id, [])
    risk = actors.get(risk_id, [])
    reference_arrival = _arrival_time(reference, conflict_point)
    risk_arrival = _arrival_time(risk, conflict_point)
    actual_delta = (
        round(risk_arrival - reference_arrival, 6)
        if reference_arrival is not None and risk_arrival is not None
        else None
    )
    delta_range = [float(value) for value in policy.get("delta_t_range", [])[:2]]
    arrival_order = str(policy.get("arrival_order", "near_simultaneous"))
    quantization_tolerance = max(float(trajectory.get("dt", 0.1) or 0.1) * 0.5, 1e-6)
    order_passed = _arrival_order_passed(
        arrival_order,
        actual_delta,
        delta_range,
        tolerance=quantization_tolerance,
    )
    window_passed = bool(
        actual_delta is not None
        and len(delta_range) == 2
        and delta_range[0] - quantization_tolerance
        <= actual_delta
        <= delta_range[1] + quantization_tolerance
    )
    event_time, min_distance, role_positions = _closest_pair(reference, risk)
    phase_role, expected_phases = _PHASE_EXPECTATIONS[interaction_type]
    phase_actor_id = reference_id if phase_role == "reference" else risk_id
    phase_position = role_positions.get(phase_role)
    phase = _nearest_phase(xy_path, phase_actor_id, phase_position)
    phase_passed = _phase_matches(phase, expected_phases)
    failures: list[str] = []
    if conflict_point is None:
        failures.append("missing conflict point")
    if not order_passed:
        failures.append("actual arrival order violates semantic policy")
    if not window_passed:
        failures.append("actual delta_t is outside policy range")
    if not phase_passed:
        failures.append(f"risk occurred in phase '{phase or 'unknown'}'")
    return TimingSemanticCaseResult(
        case_id=case_id,
        interaction_type=interaction_type,
        reference_actor_id=reference_id,
        risk_actor_id=risk_id,
        policy_arrival_order=arrival_order,
        expected_delta_t_range=delta_range,
        reference_arrival_time=_rounded(reference_arrival),
        risk_arrival_time=_rounded(risk_arrival),
        actual_delta_t=actual_delta,
        arrival_order_passed=order_passed,
        arrival_window_passed=window_passed,
        risk_event_time=_rounded(event_time),
        min_distance=_rounded(min_distance),
        phase_actor_id=phase_actor_id,
        risk_phase=phase,
        expected_risk_phases=list(expected_phases),
        risk_phase_passed=phase_passed,
        passed=bool(order_passed and window_passed and phase_passed),
        failure_reasons=failures,
    )


def _arrival_time(points: list[dict[str, Any]], target: tuple[float, float] | None) -> float | None:
    if not points or target is None:
        return None
    nearest = min(points, key=lambda point: _distance_xy(point, target))
    return float(nearest.get("t", 0.0))


def _arrival_order_passed(
    order: str,
    delta: float | None,
    delta_range: list[float],
    tolerance: float = 0.0,
) -> bool:
    if delta is None:
        return False
    if order == "risk_before_reference":
        return delta <= tolerance
    if order == "risk_after_reference":
        return delta >= -tolerance
    if order == "near_simultaneous":
        limit = max(abs(value) for value in delta_range) if delta_range else 0.5
        return abs(delta) <= limit + tolerance
    return True


def _phase_matches(phase: str, expected_phases: tuple[str, ...]) -> bool:
    return any(phase == expected or phase.startswith(f"{expected}_") for expected in expected_phases)


def _closest_pair(
    reference: list[dict[str, Any]], risk: list[dict[str, Any]]
) -> tuple[float | None, float | None, dict[str, tuple[float, float]]]:
    if not reference or not risk:
        return None, None, {}
    start = max(float(reference[0].get("t", 0.0)), float(risk[0].get("t", 0.0)))
    end = min(float(reference[-1].get("t", 0.0)), float(risk[-1].get("t", 0.0)))
    if end < start:
        return None, None, {}
    best: tuple[float, float, tuple[float, float], tuple[float, float]] | None = None
    steps = max(1, int(math.ceil((end - start) / 0.05)))
    for index in range(steps + 1):
        time = min(end, start + index * 0.05)
        reference_xy = _interpolate_position(reference, time)
        risk_xy = _interpolate_position(risk, time)
        distance = math.dist(reference_xy, risk_xy)
        if best is None or distance < best[1]:
            best = (time, distance, reference_xy, risk_xy)
    if best is None:
        return None, None, {}
    return best[0], best[1], {"reference": best[2], "risk": best[3]}


def _interpolate_position(points: list[dict[str, Any]], time: float) -> tuple[float, float]:
    times = [float(point.get("t", 0.0)) for point in points]
    right = bisect_right(times, time)
    if right <= 0:
        return _point(points[0]) or (0.0, 0.0)
    if right >= len(points):
        return _point(points[-1]) or (0.0, 0.0)
    before = points[right - 1]
    after = points[right]
    t0 = float(before.get("t", 0.0))
    t1 = float(after.get("t", t0))
    ratio = 0.0 if t1 <= t0 else (time - t0) / (t1 - t0)
    return (
        float(before.get("x", 0.0)) + ratio * (float(after.get("x", 0.0)) - float(before.get("x", 0.0))),
        float(before.get("y", 0.0)) + ratio * (float(after.get("y", 0.0)) - float(before.get("y", 0.0))),
    )


def _nearest_phase(
    xy_path: dict[str, Any], actor_id: str, position: tuple[float, float] | None
) -> str:
    if position is None:
        return ""
    actor = next(
        (
            item
            for item in xy_path.get("actors", [])
            if isinstance(item, dict) and str(item.get("actor_id")) == actor_id
        ),
        None,
    )
    points = actor.get("points", []) if actor else []
    if not points:
        return ""
    nearest = min(points, key=lambda point: _distance_xy(point, position))
    return str(nearest.get("phase", ""))


def _case_dir(case: dict[str, Any], benchmark_root: Path) -> Path:
    if case.get("output_dir"):
        return Path(str(case["output_dir"]))
    return benchmark_root / "cases" / str(case.get("case_id", ""))


def _read_json(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {}
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}
    return value if isinstance(value, dict) else {}


def _point(value: Any) -> tuple[float, float] | None:
    if isinstance(value, dict) and "x" in value and "y" in value:
        return float(value["x"]), float(value["y"])
    if isinstance(value, (list, tuple)) and len(value) >= 2:
        return float(value[0]), float(value[1])
    return None


def _distance_xy(point: dict[str, Any], target: tuple[float, float]) -> float:
    return math.hypot(float(point.get("x", 0.0)) - target[0], float(point.get("y", 0.0)) - target[1])


def _rounded(value: float | None) -> float | None:
    return round(value, 6) if value is not None else None


def _ratio(value: int, total: int) -> float:
    return round(value / total, 6) if total else 0.0


def _summary(report: TimingSemanticsReport) -> str:
    lines = [
        "# Interaction Timing and Risk-Phase Semantics",
        "",
        f"- Analyzed core interactions: {report.analyzed_cases}",
        f"- Arrival-order accuracy: {report.arrival_order_accuracy:.2%}",
        f"- Delta-t window accuracy: {report.arrival_window_accuracy:.2%}",
        f"- Risk-phase accuracy: {report.risk_phase_accuracy:.2%}",
        f"- Joint pass rate: {report.overall_pass_rate:.2%}",
        "",
        "| Case | Interaction | Actual delta-t | Risk phase | Passed |",
        "| --- | --- | ---: | --- | --- |",
    ]
    for item in report.cases:
        delta = item.actual_delta_t if item.actual_delta_t is not None else "n/a"
        lines.append(
            f"| {item.case_id} | {item.interaction_type} | {delta} | "
            f"{item.risk_phase or 'n/a'} | {'yes' if item.passed else 'no'} |"
        )
    lines.append("")
    return "\n".join(lines)
