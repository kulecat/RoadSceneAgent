# Traffic-Control-Aware Supplementary Experiments Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Add optional movement-level signal control to RoadSceneAgent and execute three deterministic supplementary experiments covering red-light running, permissive left-turn risk, and protected-left risk suppression.

**Architecture:** Keep the existing PrimitiveComposer unchanged as the source of base map-bound trajectories. A new `traffic_control` package resolves route movements and stop lines, applies active stop/hold/release or violation behavior to the base `TimedTrajectory`, validates signal/right-of-way/risk semantics, and renders signal-aware images. The experiment runner generates one S1 base scenario and one shared S2/S3 master scenario, then applies different signal plans so the counterfactual pair has identical map, actors, routes, and initial trajectories.

**Tech Stack:** Python 3.11, Pydantic v2, Pillow, pytest, existing RoadSceneAgent geometry/timing/composer APIs.

**Version-control note:** `E:/RoadSceneAgent` currently has no `.git` metadata. Each task therefore ends with a verification checkpoint. If the workspace is placed under Git before execution, use the listed commit message after the checkpoint and stage only the files named by that task.

---

## File Structure

Create:

```text
roadscene_agent/semantic_trajectory_generation/traffic_control/
  __init__.py                 public traffic-control API
  schemas.py                  signal, stop-line, event, validation models
  geometry.py                 movement binding, stop-line crossing, conflict-zone occupancy
  planner.py                  build movement-level SignalControlPlan from route bindings
  controller.py               active braking, hold, release, and violation execution
  calibration.py              bounded near-miss timing calibration for S1/S2
  validator.py                signal, right-of-way, PET, risk-suppression gates
  visualization.py            stop lines, signal states, event annotations

roadscene_agent/validation_benchmark/
  traffic_signal_cases.py     frozen S1/S2/S3 definitions
  traffic_signal_experiment.py deterministic runner and CLI

tests/
  test_traffic_control.py
```

Modify:

```text
roadscene_agent/map_builder/map_info_builder.py
roadscene_agent/semantic_trajectory_generation/visualization/plot.py
tests/test_map_builder.py
tests/test_semantic_trajectory_generation.py
tests/test_validation_benchmark.py
```

Do not modify any file under `docs/paper/` while executing this plan.

---

### Task 1: Expose Signalized Junction Metadata

**Files:**
- Modify: `roadscene_agent/map_builder/map_info_builder.py:397-466`
- Modify: `tests/test_map_builder.py`

- [ ] **Step 1: Add a failing map topology test**

Add a small SUMO network fixture whose central junction has `type="traffic_light"`, then assert:

```python
def test_build_map_info_exposes_signalized_junctions(tmp_path: Path) -> None:
    net_path = write_signalized_four_way_net(tmp_path)
    network = parse_sumo_net(net_path)
    map_info = build_map_info(
        network,
        MapBuildMetadata(
            map_id="signalized_four_way",
            road_type="four_way_intersection",
            tags=["synthetic", "four_way"],
        ),
    )

    assert map_info.topology["has_traffic_signals"] is True
    assert map_info.topology["signalized_junction_ids"] == ["center"]
    assert "signalized" in map_info.tags
```

- [ ] **Step 2: Run the test and verify the missing metadata failure**

Run:

```powershell
& 'C:\Users\HP\.conda\envs\roadsceneagent\python.exe' -m pytest tests/test_map_builder.py::test_build_map_info_exposes_signalized_junctions -v
```

Expected: FAIL with missing `has_traffic_signals` or `signalized_junction_ids`.

- [ ] **Step 3: Add signal metadata to `infer_topology` and `infer_tags`**

Implement the following logic inside `infer_topology` before its return:

```python
signalized_junction_ids = sorted(
    junction.junction_id
    for junction in network.junctions.values()
    if junction.junction_type == "traffic_light"
)
```

Add these keys to the returned topology dictionary:

```python
"has_traffic_signals": bool(signalized_junction_ids),
"signalized_junction_ids": signalized_junction_ids,
```

Add this branch to `infer_tags`:

```python
if topology.get("has_traffic_signals"):
    tags.add("signalized")
```

- [ ] **Step 4: Run the focused and complete map-builder tests**

Run:

```powershell
& 'C:\Users\HP\.conda\envs\roadsceneagent\python.exe' -m pytest tests/test_map_builder.py -q
```

Expected: all tests pass.

- [ ] **Step 5: Verification checkpoint**

Record the passing test count. If Git becomes available, commit with:

```text
feat: expose signalized junction metadata
```

---

### Task 2: Define Traffic-Control Schemas

**Files:**
- Create: `roadscene_agent/semantic_trajectory_generation/traffic_control/schemas.py`
- Create: `roadscene_agent/semantic_trajectory_generation/traffic_control/__init__.py`
- Create: `tests/test_traffic_control.py`

- [ ] **Step 1: Write failing schema validation tests**

Add tests that require ordered non-overlapping signal intervals and exactly one movement per actor expectation:

```python
def test_signal_control_plan_validates_fixed_windows() -> None:
    plan = SignalControlPlan(
        scenario_id="s1",
        junction_id="center",
        horizon_s=10.0,
        stop_lines=[sample_stop_line("north_in_0")],
        movement_states=[
            SignalMovement(
                movement_id="north_in_0->south_out_0",
                incoming_lane_id="north_in_0",
                outgoing_lane_id="south_out_0",
                intervals=[SignalInterval(start_s=0.0, end_s=10.0, state="RED")],
            )
        ],
        actor_expectations=[
            ActorSignalExpectation(
                actor_id="npc_attack",
                movement_id="north_in_0->south_out_0",
                expected_compliance="violate",
                expected_violation="red_light_running",
            )
        ],
        conflict_zone=ConflictZone(center=(0.0, 0.0), radius_m=3.0),
        targets=SignalValidationTargets(
            outcome="near_miss",
            collision_expected=False,
            min_distance_range=(0.8, 1.5),
            ttc_range=(0.8, 1.2),
            max_abs_arrival_delta=0.35,
            expected_violations=["red_light_running"],
        ),
    )

    assert plan.state_at("north_in_0->south_out_0", 4.0) == "RED"
```

Also test that overlapping intervals raise `ValidationError`.

- [ ] **Step 2: Run the schema tests and verify import failure**

Run:

```powershell
& 'C:\Users\HP\.conda\envs\roadsceneagent\python.exe' -m pytest tests/test_traffic_control.py::test_signal_control_plan_validates_fixed_windows -v
```

Expected: FAIL because the traffic-control package does not exist.

- [ ] **Step 3: Implement the schema module**

Define these models and literals in `schemas.py`:

```python
from typing import Any, Literal
from pydantic import BaseModel, Field, model_validator

SignalState = Literal["RED", "YELLOW", "GREEN", "GREEN_LEFT_ARROW", "PERMISSIVE_GREEN"]
ComplianceMode = Literal["obey", "violate", "permissive_yield", "protected"]
ViolationType = Literal["none", "red_light_running", "unsafe_gap_acceptance"]
OutcomeType = Literal["near_miss", "risk_suppressed"]


class SignalInterval(BaseModel):
    start_s: float
    end_s: float
    state: SignalState


class StopLine(BaseModel):
    lane_id: str
    endpoints: tuple[tuple[float, float], tuple[float, float]]
    center: tuple[float, float]
    forward_direction: tuple[float, float]
    distance_before_junction_m: float = 2.0


class SignalMovement(BaseModel):
    movement_id: str
    incoming_lane_id: str
    outgoing_lane_id: str
    intervals: list[SignalInterval]

    @model_validator(mode="after")
    def validate_intervals(self):
        previous_end = 0.0
        for interval in self.intervals:
            if interval.start_s < previous_end or interval.end_s <= interval.start_s:
                raise ValueError("signal intervals must be ordered, non-overlapping, and positive")
            previous_end = interval.end_s
        return self


class ActorSignalExpectation(BaseModel):
    actor_id: str
    movement_id: str
    expected_compliance: ComplianceMode
    expected_violation: ViolationType = "none"
    priority_relation: str = ""


class ConflictZone(BaseModel):
    center: tuple[float, float]
    radius_m: float = 3.0


class SignalValidationTargets(BaseModel):
    outcome: OutcomeType
    collision_expected: bool
    min_distance_range: tuple[float, float] | None = None
    ttc_range: tuple[float, float] | None = None
    max_abs_arrival_delta: float | None = None
    min_pet_s: float | None = None
    expected_violations: list[ViolationType] = Field(default_factory=list)


class SignalControlPlan(BaseModel):
    scenario_id: str
    junction_id: str
    control_mode: Literal["fixed_window"] = "fixed_window"
    horizon_s: float = 10.0
    stop_lines: list[StopLine]
    movement_states: list[SignalMovement]
    actor_expectations: list[ActorSignalExpectation]
    conflict_zone: ConflictZone
    targets: SignalValidationTargets

    def state_at(self, movement_id: str, t: float) -> SignalState | None:
        movement = next((item for item in self.movement_states if item.movement_id == movement_id), None)
        if movement is None:
            return None
        for interval in movement.intervals:
            if interval.start_s <= t < interval.end_s:
                return interval.state
        return None

    @model_validator(mode="after")
    def validate_bindings_and_horizon(self):
        movement_ids = [item.movement_id for item in self.movement_states]
        actor_ids = [item.actor_id for item in self.actor_expectations]
        if len(movement_ids) != len(set(movement_ids)):
            raise ValueError("movement IDs must be unique")
        if len(actor_ids) != len(set(actor_ids)):
            raise ValueError("each actor may have only one signal expectation")
        known = set(movement_ids)
        if any(item.movement_id not in known for item in self.actor_expectations):
            raise ValueError("actor expectation references an unknown movement")
        if any(interval.end_s > self.horizon_s for movement in self.movement_states for interval in movement.intervals):
            raise ValueError("signal interval exceeds the control horizon")
        return self


class ActorSignalEvent(BaseModel):
    actor_id: str
    movement_id: str
    stop_line_arrival_time: float | None = None
    stop_line_crossing_time: float | None = None
    crossing_point: tuple[float, float] | None = None
    signal_state_at_crossing: SignalState | None = None
    minimum_speed_before_line: float | None = None
    stopped_before_line: bool = False
    stop_duration_s: float = 0.0
    released_after_green: bool = False
    violation_detected: bool = False


class SignalEventReport(BaseModel):
    scenario_id: str
    events: list[ActorSignalEvent]

    def event_by_actor(self, actor_id: str) -> ActorSignalEvent:
        return next(item for item in self.events if item.actor_id == actor_id)


class ConflictOccupancy(BaseModel):
    actor_id: str
    entry_time: float | None = None
    exit_time: float | None = None


class SignalValidationReport(BaseModel):
    scenario_id: str
    passed: bool
    geometry: dict[str, Any] = Field(default_factory=dict)
    signal_compliance: dict[str, Any] = Field(default_factory=dict)
    right_of_way: dict[str, Any] = Field(default_factory=dict)
    conflict_zone: dict[str, Any] = Field(default_factory=dict)
    risk: dict[str, Any] = Field(default_factory=dict)
    failures: list[str] = Field(default_factory=list)
```

- [ ] **Step 4: Re-export the public API**

In `traffic_control/__init__.py`, import and add every public model to `__all__`.

- [ ] **Step 5: Run all schema tests**

Run:

```powershell
& 'C:\Users\HP\.conda\envs\roadsceneagent\python.exe' -m pytest tests/test_traffic_control.py -k schema -q
```

Expected: all schema tests pass.

- [ ] **Step 6: Verification checkpoint**

If Git becomes available, commit with:

```text
feat: add traffic control schemas
```

---

### Task 3: Build Stop Lines, Movements, and Conflict Zones

**Files:**
- Create: `roadscene_agent/semantic_trajectory_generation/traffic_control/geometry.py`
- Create: `roadscene_agent/semantic_trajectory_generation/traffic_control/planner.py`
- Modify: `tests/test_traffic_control.py`

- [ ] **Step 1: Write failing geometry tests**

Test a lane directed toward a junction:

```python
def test_build_stop_line_is_two_metres_before_lane_end() -> None:
    lane = Lane(
        lane_id="west_in_0",
        centerline=[(-20.0, 0.0), (0.0, 0.0)],
        boundary_left=[(-20.0, 1.75), (0.0, 1.75)],
        boundary_right=[(-20.0, -1.75), (0.0, -1.75)],
    )

    stop_line = build_stop_line(lane, distance_before_junction_m=2.0)

    assert stop_line.center == pytest.approx((-2.0, 0.0))
    assert stop_line.endpoints[0][1] == pytest.approx(-1.75)
    assert stop_line.endpoints[1][1] == pytest.approx(1.75)
```

Add tests for:

- forward crossing detected once;
- touching without crossing ignored;
- `movement_id` uses first and last route lanes;
- route-derived conflict zone lies near the closest route intersection.

- [ ] **Step 2: Run geometry tests and verify missing functions**

Run:

```powershell
& 'C:\Users\HP\.conda\envs\roadsceneagent\python.exe' -m pytest tests/test_traffic_control.py -k 'stop_line or movement or conflict_zone' -v
```

Expected: FAIL on missing geometry/planner imports.

- [ ] **Step 3: Implement geometry helpers**

Implement these public functions:

```python
def build_stop_line(lane: Lane, distance_before_junction_m: float = 2.0) -> StopLine: ...

def movement_id(route: RouteTemplate) -> str:
    return f"{route.lane_sequence[0]}->{route.lane_sequence[-1]}"

def first_forward_stop_line_crossing(
    actor: TimedActorTrajectory,
    stop_line: StopLine,
) -> tuple[int, float] | None: ...

def derive_conflict_zone(
    map_info: MapInfo,
    reference_route: RouteTemplate,
    risk_route: RouteTemplate,
    radius_m: float = 3.0,
) -> ConflictZone: ...

def occupancy_interval(
    actor: TimedActorTrajectory,
    zone: ConflictZone,
) -> tuple[float, float] | None: ...
```

Use existing polyline sampling utilities from `geometry/polyline.py`. Derive the conflict-zone center from the minimum-distance pair between route polylines, not from a hard-coded XY coordinate.

- [ ] **Step 4: Implement movement-level plan resolution**

In `planner.py`, define:

```python
class ActorSignalDirective(BaseModel):
    actor_id: str
    intervals: list[SignalInterval]
    expected_compliance: ComplianceMode
    expected_violation: ViolationType = "none"
    priority_relation: str = ""


def build_signal_control_plan(
    scenario_id: str,
    map_info: MapInfo,
    route_bindings: dict[str, RouteTemplate],
    reference_actor_id: str,
    risk_actor_id: str,
    directives: list[ActorSignalDirective],
    targets: SignalValidationTargets,
    horizon_s: float = 10.0,
) -> SignalControlPlan: ...
```

The function must:

1. require `map_info.topology["has_traffic_signals"]`;
2. choose the first `signalized_junction_ids` entry;
3. resolve one movement per directive from route bindings;
4. build each unique incoming-lane stop line;
5. derive the conflict zone from the reference/risk routes;
6. reject actors or movements missing from the bindings.

- [ ] **Step 5: Run geometry and planner tests**

Run:

```powershell
& 'C:\Users\HP\.conda\envs\roadsceneagent\python.exe' -m pytest tests/test_traffic_control.py -k 'stop_line or movement or conflict_zone or build_signal_control_plan' -q
```

Expected: all selected tests pass.

- [ ] **Step 6: Verification checkpoint**

If Git becomes available, commit with:

```text
feat: resolve signal movements and stop lines
```

---

### Task 4: Apply Active Signal Control to Timed Trajectories

**Files:**
- Create: `roadscene_agent/semantic_trajectory_generation/traffic_control/controller.py`
- Modify: `tests/test_traffic_control.py`

- [ ] **Step 1: Write failing controller tests**

Create a straight actor trajectory that crosses a stop line at `t=2.0` and a red interval until `t=5.0`.

```python
def test_red_compliant_actor_stops_and_releases_after_green() -> None:
    timed = straight_timed_trajectory(actor_id="npc_attack", crossing_time=2.0)
    plan = red_then_green_plan(actor_id="npc_attack", red_until=5.0)

    controlled, events = apply_signal_control(timed, plan)
    event = events.event_by_actor("npc_attack")

    assert event.stopped_before_line is True
    assert event.stop_duration_s >= 2.5
    assert event.stop_line_crossing_time >= 5.0
    assert event.signal_state_at_crossing == "GREEN"
    assert event.violation_detected is False
```

Add tests that a planned red-light runner crosses during red without being stopped, and that the output has no position jump greater than the configured continuity threshold.

- [ ] **Step 2: Run tests and verify the missing controller failure**

Run:

```powershell
& 'C:\Users\HP\.conda\envs\roadsceneagent\python.exe' -m pytest tests/test_traffic_control.py -k 'compliant_actor or red_light_runner' -v
```

Expected: FAIL on missing `apply_signal_control`.

- [ ] **Step 3: Implement active control**

Expose:

```python
def apply_signal_control(
    timed: TimedTrajectory,
    plan: SignalControlPlan,
    braking_duration_s: float = 1.5,
    stop_speed_threshold: float = 0.2,
) -> tuple[TimedTrajectory, SignalEventReport]: ...
```

For `expected_compliance in {"obey", "protected"}` when arrival occurs during red:

1. locate the last point before the stop line;
2. set `brake_start_t = max(start_time, arrival_t - 1.5)`;
3. blend original positions toward the stop point with `u²(3-2u)` during braking;
4. hold the stop point with `v=0` until the first legal release time;
5. resume the original trajectory by sampling it at `t - hold_duration`;
6. recompute yaw and velocity from finite differences;
7. preserve route lanes, role, and actor identity.

For `expected_compliance="violate"`, retain the original trajectory and recover the violation from the observed stop-line crossing.

For `expected_compliance="permissive_yield"`, retain the calibrated near-miss trajectory and mark the gap-acceptance decision for validation; do not report it as a red-light violation.

- [ ] **Step 4: Add event extraction**

After control, build one `ActorSignalEvent` per expectation using the generated trajectory:

```python
ActorSignalEvent(
    actor_id=expectation.actor_id,
    movement_id=expectation.movement_id,
    stop_line_arrival_time=arrival_time,
    stop_line_crossing_time=crossing_time,
    signal_state_at_crossing=state,
    minimum_speed_before_line=min_speed,
    stopped_before_line=min_speed <= stop_speed_threshold,
    stop_duration_s=stop_duration,
    released_after_green=state in {"GREEN", "GREEN_LEFT_ARROW", "PERMISSIVE_GREEN"},
    violation_detected=state == "RED" and crossing_time is not None,
)
```

- [ ] **Step 5: Run controller tests**

Run:

```powershell
& 'C:\Users\HP\.conda\envs\roadsceneagent\python.exe' -m pytest tests/test_traffic_control.py -k 'control or stop or release or runner' -q
```

Expected: active-control and continuity tests pass.

- [ ] **Step 6: Verification checkpoint**

If Git becomes available, commit with:

```text
feat: apply active fixed-window signal control
```

---

### Task 5: Calibrate Near-Miss Timing Without Breaking Signal Semantics

**Files:**
- Create: `roadscene_agent/semantic_trajectory_generation/traffic_control/calibration.py`
- Modify: `tests/test_traffic_control.py`

- [ ] **Step 1: Write a failing bounded calibration test**

```python
def test_calibrate_near_miss_hits_distance_and_ttc_targets() -> None:
    result = calibrate_signal_near_miss(
        timed=uncalibrated_crossing_trajectory(),
        plan=red_run_near_miss_plan(),
        reference_actor_id="ego",
        risk_actor_id="npc_attack",
        offsets=[round(-0.8 + 0.05 * i, 2) for i in range(33)],
    )

    assert 0.8 <= result.min_distance <= 1.5
    assert 0.8 <= result.ttc <= 1.2
    assert result.events.event_by_actor("npc_attack").signal_state_at_crossing == "RED"
```

- [ ] **Step 2: Verify failure before implementation**

Run:

```powershell
& 'C:\Users\HP\.conda\envs\roadsceneagent\python.exe' -m pytest tests/test_traffic_control.py::test_calibrate_near_miss_hits_distance_and_ttc_targets -v
```

Expected: FAIL on missing calibration function.

- [ ] **Step 3: Implement deterministic candidate scoring**

Implement:

```python
class SignalCalibrationResult(BaseModel):
    timed: TimedTrajectory
    events: SignalEventReport
    chosen_offset_s: float
    min_distance: float
    ttc: float | None
    arrival_delta_s: float | None
    score: tuple[float, ...]


def calibrate_signal_near_miss(
    timed: TimedTrajectory,
    plan: SignalControlPlan,
    reference_actor_id: str,
    risk_actor_id: str,
    offsets: list[float],
) -> SignalCalibrationResult: ...
```

For each candidate, shift only the risk actor start time, apply signal control, calculate minimum distance, TTC, arrival delta, collision mismatch, signal mismatch, and target-range distance. Select the lexicographically lowest score:

```text
(collision mismatch,
 signal-compliance mismatch,
 min-distance range error,
 TTC range error,
 arrival-delta error,
 absolute offset)
```

Raise a descriptive error if no candidate preserves the required red/green crossing semantics.

- [ ] **Step 4: Run calibration tests**

Run:

```powershell
& 'C:\Users\HP\.conda\envs\roadsceneagent\python.exe' -m pytest tests/test_traffic_control.py -k calibration -q
```

Expected: target-range and signal-preservation tests pass.

- [ ] **Step 5: Verification checkpoint**

If Git becomes available, commit with:

```text
feat: calibrate signal-aware near misses
```

---

### Task 6: Validate Signal Compliance, Right of Way, PET, and Risk Suppression

**Files:**
- Create: `roadscene_agent/semantic_trajectory_generation/traffic_control/validator.py`
- Modify: `tests/test_traffic_control.py`

- [ ] **Step 1: Write failing validator tests for all three outcomes**

Add these assertions:

```python
def test_s1_validator_requires_exactly_one_planned_red_violation() -> None:
    report = validate_signal_control(s1_timed(), s1_plan(), s1_events())
    assert report.passed is True
    assert report.signal_compliance["red_light_violation_count"] == 1
    assert report.signal_compliance["violating_actor_ids"] == ["npc_attack"]


def test_s2_validator_separates_gap_acceptance_from_red_violation() -> None:
    report = validate_signal_control(s2_timed(), s2_plan(), s2_events())
    assert report.passed is True
    assert report.right_of_way["unsafe_gap_acceptance"] is True
    assert report.signal_compliance["red_light_violation_count"] == 0


def test_s3_validator_passes_only_when_conflict_is_suppressed() -> None:
    report = validate_signal_control(s3_timed(), s3_plan(), s3_events())
    assert report.passed is True
    assert report.conflict_zone["overlap"] is False
    assert report.conflict_zone["pet_s"] >= 2.0
    assert report.risk["core_risk_suppressed"] is True
```

- [ ] **Step 2: Run validator tests and verify failure**

Run:

```powershell
& 'C:\Users\HP\.conda\envs\roadsceneagent\python.exe' -m pytest tests/test_traffic_control.py -k validator -v
```

Expected: FAIL on missing validator module.

- [ ] **Step 3: Implement conflict occupancy and PET**

Use `occupancy_interval` for the reference and risk actors:

```python
if first_end >= second_start and second_end >= first_start:
    overlap = True
    pet_s = None
else:
    overlap = False
    pet_s = max(second_start - first_end, first_start - second_end)
```

Record both occupancy intervals in the report.

- [ ] **Step 4: Implement generic target validation**

Expose:

```python
def validate_signal_control(
    timed: TimedTrajectory,
    plan: SignalControlPlan,
    events: SignalEventReport,
    reference_actor_id: str = "ego",
    risk_actor_id: str = "npc_attack",
) -> SignalValidationReport: ...
```

The validator must:

- calculate current minimum distance and TTC with existing validation helpers;
- compare every event with its `ActorSignalExpectation`;
- count observed red-light violations independently of planned labels;
- recognize `unsafe_gap_acceptance` only for permissive-left expectations;
- enforce near-miss ranges for S1/S2;
- enforce no overlap and minimum PET for S3;
- reject unexpected background violations;
- return section-level booleans and a final `passed` value.

- [ ] **Step 5: Add controlled-trajectory geometry validation**

Call existing `validate_geometry` with the four-way generic thresholds used by PrimitiveComposer (`lane_tolerance=1.3`, `max_curvature_threshold=0.45`, `max_lateral_acc_threshold=12.0`) and copy those values into the report. Confirm stop/hold insertion does not create reverse motion or non-monotonic time.

- [ ] **Step 6: Run all validator tests**

Run:

```powershell
& 'C:\Users\HP\.conda\envs\roadsceneagent\python.exe' -m pytest tests/test_traffic_control.py -k 'validator or pet or compliance or right_of_way' -q
```

Expected: all selected tests pass.

- [ ] **Step 7: Verification checkpoint**

If Git becomes available, commit with:

```text
feat: validate signal compliance and risk suppression
```

---

### Task 7: Add Optional Signal-Aware Visualization

**Files:**
- Create: `roadscene_agent/semantic_trajectory_generation/traffic_control/visualization.py`
- Modify: `roadscene_agent/semantic_trajectory_generation/visualization/plot.py`
- Modify: `tests/test_semantic_trajectory_generation.py`
- Modify: `tests/test_traffic_control.py`

- [ ] **Step 1: Add failing backward-compatibility and overlay tests**

Test that existing calls still work without signal arguments. Add a signal-overlay test that renders stop lines and state labels:

```python
def test_signal_visualization_draws_stop_lines_and_states(tmp_path: Path) -> None:
    output = plot_semantic_scenario(
        map_info=signalized_map(),
        xy_path=sample_xy_path(),
        timed=sample_controlled_timed(),
        anchor_plan=sample_anchor_plan(),
        output_path=tmp_path / "signal.png",
        signal_control_plan=sample_signal_plan(),
        signal_event_report=sample_signal_events(),
        signal_validation_report=sample_signal_validation(),
    )

    image = Image.open(output).convert("RGB")
    assert image.size[0] >= 1800
    assert count_red_signal_pixels(image) > 20
    assert count_stop_line_pixels(image) > 20
```

- [ ] **Step 2: Run tests and verify signature failure**

Run:

```powershell
& 'C:\Users\HP\.conda\envs\roadsceneagent\python.exe' -m pytest tests/test_traffic_control.py -k visualization -v
```

Expected: FAIL because current plot functions reject the optional arguments.

- [ ] **Step 3: Extend plot signatures with optional arguments**

Add defaulted keyword-only arguments to both plot functions:

```python
signal_control_plan: SignalControlPlan | None = None,
signal_event_report: SignalEventReport | None = None,
signal_validation_report: SignalValidationReport | None = None,
```

When all are `None`, preserve the existing rendering path and output dimensions.

- [ ] **Step 4: Implement traffic-control drawing helpers**

In `traffic_control/visualization.py`, implement:

```python
def draw_signal_overlay(draw, transform, plan, events, validation, fonts, bounds) -> None: ...
```

Draw:

- white stop lines with black outline;
- compact red/green/yellow/green-arrow movement markers;
- S1 violation marker at the observed crossing point;
- S2 `YIELD / unsafe gap` annotation;
- S3 stopped-vehicle and `protected left` annotation;
- signal metrics in the footer without repeating labels on every time marker.

- [ ] **Step 5: Run visualization regression tests**

Run:

```powershell
& 'C:\Users\HP\.conda\envs\roadsceneagent\python.exe' -m pytest tests/test_semantic_trajectory_generation.py tests/test_traffic_control.py -k 'visualization or plot' -q
```

Expected: existing and signal-aware plot tests pass.

- [ ] **Step 6: Verification checkpoint**

If Git becomes available, commit with:

```text
feat: render signal control evidence
```

---

### Task 8: Define Frozen S1, S2, and S3 Cases

**Files:**
- Create: `roadscene_agent/validation_benchmark/traffic_signal_cases.py`
- Modify: `tests/test_validation_benchmark.py`

- [ ] **Step 1: Write failing case-definition tests**

```python
def test_traffic_signal_cases_are_frozen_and_counterfactual() -> None:
    cases = traffic_signal_cases()
    assert [case.case_id for case in cases] == [
        "signal_s1_red_light_near_miss",
        "signal_s2_permissive_left_near_miss",
        "signal_s3_protected_left_negative_control",
    ]
    assert cases[1].master_scenario_id == cases[2].master_scenario_id
    assert cases[1].base_composition_plan == cases[2].base_composition_plan
    assert cases[1].signal_directives != cases[2].signal_directives
```

- [ ] **Step 2: Run the test and verify missing module failure**

Run:

```powershell
& 'C:\Users\HP\.conda\envs\roadsceneagent\python.exe' -m pytest tests/test_validation_benchmark.py::test_traffic_signal_cases_are_frozen_and_counterfactual -v
```

Expected: FAIL on missing `traffic_signal_cases`.

- [ ] **Step 3: Implement the case schema and fixed cases**

Define:

```python
class TrafficSignalExperimentCase(BaseModel):
    case_id: str
    master_scenario_id: str
    map_info_path: str
    base_composition_plan: PrimitiveCompositionPlan
    signal_directives: list[ActorSignalDirective]
    targets: SignalValidationTargets
    reference_actor_id: str = "ego"
    risk_actor_id: str = "npc_attack"
```

Use this fixed map:

```text
data/generated_maps/four_way_intersection/generated_four_way_intersection_004/map_info.json
```

Build S1 with straight-versus-crossing-straight actor plans. Build one shared left-turn-versus-opposing-straight base plan for S2 and S3. Use actor identifiers `ego`, `npc_attack`, `npc_bg_1`, and `npc_bg_2`.

Encode the exact signal windows from the approved design:

```text
S1: ego GREEN [0,10), risk RED [0,10)
S2: ego PERMISSIVE_GREEN [0,10), risk GREEN [0,10)
S3: ego GREEN_LEFT_ARROW [0,4.5), RED [4.5,10); risk RED [0,5), GREEN [5,10)
```

- [ ] **Step 4: Run case-definition tests**

Run:

```powershell
& 'C:\Users\HP\.conda\envs\roadsceneagent\python.exe' -m pytest tests/test_validation_benchmark.py -k traffic_signal_cases -q
```

Expected: frozen case and counterfactual tests pass.

- [ ] **Step 5: Verification checkpoint**

If Git becomes available, commit with:

```text
test: freeze traffic signal experiment cases
```

---

### Task 9: Implement the Deterministic Experiment Runner

**Files:**
- Create: `roadscene_agent/validation_benchmark/traffic_signal_experiment.py`
- Modify: `tests/test_validation_benchmark.py`

- [ ] **Step 1: Write a failing runner-output test**

Use injected stub functions for base composition and control so the unit test stays fast:

```python
def test_traffic_signal_runner_writes_complete_outputs(tmp_path: Path) -> None:
    report = run_traffic_signal_experiment(
        output_dir=tmp_path,
        cases=traffic_signal_cases(),
        compose_base=fake_compose_base,
        run_regression=False,
    )

    assert report.total_cases == 3
    assert report.passed_cases == 3
    assert (tmp_path / "traffic_signal_experiment_report.json").exists()
    assert (tmp_path / "traffic_signal_experiment_matrix.csv").exists()
    assert (tmp_path / "traffic_signal_experiment_summary.md").exists()
    for case in traffic_signal_cases():
        case_dir = tmp_path / "cases" / case.case_id
        assert (case_dir / "signal_control_plan.json").exists()
        assert (case_dir / "signal_event_report.json").exists()
        assert (case_dir / "signal_validation_report.json").exists()
        assert (case_dir / "trajectory.json").exists()
```

- [ ] **Step 2: Run the runner test and verify failure**

Run:

```powershell
& 'C:\Users\HP\.conda\envs\roadsceneagent\python.exe' -m pytest tests/test_validation_benchmark.py::test_traffic_signal_runner_writes_complete_outputs -v
```

Expected: FAIL on missing runner.

- [ ] **Step 3: Hydrate the fixed map and implement base scenario composition**

The checked-in map predates Task 1 metadata. Load its existing `MapInfo`, parse `files.sumo_net`, and rebuild an experiment-local `MapInfo` before composition:

```python
def load_signalized_experiment_map(path: Path) -> MapInfo:
    existing = MapInfo.model_validate_json(path.read_text(encoding="utf-8"))
    network = parse_sumo_net(existing.files.sumo_net)
    return build_map_info(
        network,
        MapBuildMetadata(
            map_id=existing.map_id,
            road_type=existing.road_type,
            description=existing.description,
            tags=existing.tags,
            source_type=existing.source.type,
            source_region=existing.source.region,
            sumo_net_path=existing.files.sumo_net,
            bev_image_path=existing.files.bev_image,
            map_info_path=existing.files.map_info,
        ),
    )
```

Assert that the hydrated object has `has_traffic_signals=true` and `signalized_junction_ids=["center"]`. Save it inside the experiment root; do not overwrite the checked-in map JSON.

Construct a `RetrievalResult` with all route templates, an empty conflict-point list, and this score:

```python
RetrievalScore(
    total=1.0,
    topology=1.0,
    tags=1.0,
    semantic=1.0,
    route_feasibility=1.0,
    map_quality=1.0,
)
```

Call `compose_primitive_scenario` once for S1 and once for the shared S2/S3 master.

Persist the unmodified master inputs under:

```text
masters/s1_crossing/
masters/s2_s3_left_turn/
```

Read route bindings from `PrimitiveComposerResult.composer_report["route_bindings"]` and reconstruct `RouteTemplate` objects.

- [ ] **Step 4: Apply and validate each signal plan**

For S1 and S2, run bounded near-miss calibration before final validation. For S3, clone the shared master trajectory, apply the protected-left plan, and validate risk suppression. Never regenerate the S3 base scenario separately.

Write the eight required per-case files and copy signal-aware images into `sample_visualizations/`.

- [ ] **Step 5: Add counterfactual hashes**

Compute SHA-256 hashes for S2/S3:

```text
map_info payload
base PrimitiveCompositionPlan
base XYPath
route_bindings payload
base TimedTrajectory before signal control
```

Store them in both case reports and fail S3 if any hash differs from S2.

- [ ] **Step 6: Add the CLI**

Support:

```powershell
& 'C:\Users\HP\.conda\envs\roadsceneagent\python.exe' -m roadscene_agent.validation_benchmark.traffic_signal_experiment `
  --output outputs/experiments/traffic_signal_v1 `
  --run-regression
```

Arguments:

```text
--output PATH
--map-info PATH
--run-regression
--keep-going
```

- [ ] **Step 7: Run unit tests for the runner**

Run:

```powershell
& 'C:\Users\HP\.conda\envs\roadsceneagent\python.exe' -m pytest tests/test_validation_benchmark.py -k traffic_signal -q
```

Expected: all traffic-signal benchmark tests pass.

- [ ] **Step 8: Verification checkpoint**

If Git becomes available, commit with:

```text
feat: add deterministic traffic signal experiment runner
```

---

### Task 10: Run the Three Supplementary Experiments

**Files:**
- Create through execution: `outputs/experiments/traffic_signal_v1/`

- [ ] **Step 1: Run the experiment without the 29-case regression**

Run:

```powershell
& 'C:\Users\HP\.conda\envs\roadsceneagent\python.exe' -m roadscene_agent.validation_benchmark.traffic_signal_experiment `
  --output outputs/experiments/traffic_signal_v1 `
  --keep-going
```

Expected summary:

```text
S1 red-light-running near-miss: PASS
S2 permissive-left near-miss: PASS
S3 protected-left negative control: PASS
Passed: 3/3
```

- [ ] **Step 2: Inspect all six generated PNG files**

Open each `visualization.png` and `temporal_visualization.png`. Verify:

- stop lines and signal states are readable;
- S1 shows one red violation and a non-collision closest pair;
- S2 shows permissive yield/unsafe-gap semantics;
- S3 shows the opposing vehicle stopped before the line;
- S2 and S3 use identical map bounds and actor colors;
- no labels overlap actor poses or risk metrics.

- [ ] **Step 3: Verify the frozen numeric gates**

Run a report audit that asserts:

```text
S1: collision=false, d_min 0.8-1.5 m, TTC* 0.8-1.2 s, |delta_t|<=0.35 s
S2: collision=false, d_min 0.8-1.8 m, TTC* 0.8-1.5 s, zero red violations
S3: collision=false, no conflict-zone overlap, PET>=2.0 s, stopped opposing actor
```

If any gate fails, retain the failed case report and adjust only bounded calibration inputs or signal-control implementation. Do not widen acceptance thresholds to make a failed result pass.

- [ ] **Step 4: Verification checkpoint**

Archive the exact command, environment, configuration, and output hashes in `traffic_signal_experiment_report.json`.

---

### Task 11: Run the Existing 29-Case Regression

**Files:**
- Create through execution: `outputs/experiments/traffic_signal_v1/regression_29/`

- [ ] **Step 1: Run the full mock benchmark unchanged**

Run:

```powershell
& 'C:\Users\HP\.conda\envs\roadsceneagent\python.exe' -m roadscene_agent.validation_benchmark.run `
  --mode full `
  --mock-llm `
  --output-dir outputs/experiments/traffic_signal_v1/regression_29 `
  --keep-going
```

Expected: 29/29 cases pass.

- [ ] **Step 2: Compare the regression with the authoritative benchmark**

Compare case IDs, statuses, selected road types, collision expectations, and output existence against `outputs/experiments/full_mock_v15/benchmark_report.json`.

Expected:

```text
case set unchanged
passed cases = 29/29
no existing scenario contains a SignalControlPlan unless explicitly requested
```

- [ ] **Step 3: Record regression evidence in the supplementary report**

Add:

```json
{
  "main_benchmark_regression": {
    "passed": 29,
    "total": 29,
    "signal_control_default_disabled": true
  }
}
```

- [ ] **Step 4: Verification checkpoint**

Do not update `outputs/experiments/EXPERIMENT_INDEX.md` until the three signal cases and regression both pass and are reviewed.

---

### Task 12: Final Test and Evidence Audit

**Files:**
- Modify after successful execution: `outputs/experiments/EXPERIMENT_INDEX.md`
- Do not modify: `docs/paper/roadsceneagent_zh_draft.md`
- Do not modify: `docs/paper/icite/RoadSceneAgent_ICITE_2026_initial_draft.docx`

- [ ] **Step 1: Run focused tests**

Run:

```powershell
& 'C:\Users\HP\.conda\envs\roadsceneagent\python.exe' -m pytest `
  tests/test_map_builder.py `
  tests/test_traffic_control.py `
  tests/test_semantic_trajectory_generation.py `
  tests/test_validation_benchmark.py -q
```

Expected: zero failures.

- [ ] **Step 2: Run the full test suite**

Run:

```powershell
& 'C:\Users\HP\.conda\envs\roadsceneagent\python.exe' -m pytest -q
```

Expected: zero failures.

- [ ] **Step 3: Audit required artifacts**

Assert all three case directories contain the eight required artifacts, all PNG files are non-empty and at least 1800 px wide, and all JSON files parse successfully.

- [ ] **Step 4: Audit scientific claims**

Verify the final supplementary summary states exactly:

```text
Main benchmark regression: 29 predefined cases
Traffic-control supplement: 3 deterministic cases
```

It must not claim that all 29 original cases used traffic signals.

- [ ] **Step 5: Register the completed experiment**

Only after all prior checks pass, add this entry to `outputs/experiments/EXPERIMENT_INDEX.md`:

```markdown
- `traffic_signal_v1/`: three deterministic traffic-control-aware supplementary cases plus a 29-case backward-compatibility regression; see the experiment report for per-case signal, right-of-way, PET, and risk outcomes.
```

- [ ] **Step 6: Verification checkpoint**

If Git becomes available, commit with:

```text
test: validate traffic control supplementary experiments
```
