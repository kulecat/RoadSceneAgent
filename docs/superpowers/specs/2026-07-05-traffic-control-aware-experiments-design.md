# Traffic-Control-Aware Supplementary Experiments Design

## 1. Goal

Add a reusable, movement-level traffic-control capability to RoadSceneAgent and use it to execute three supplementary experiments:

1. red-light-running crossing near-miss;
2. permissive left-turn small-gap conflict;
3. protected-left negative control.

The feature must actively alter vehicle motion. It is not sufficient to attach a traffic-light label to an already generated trajectory. The three cases form a separate supplementary experiment set and do not change the definitions or published statistics of the existing 29-case benchmark.

## 2. Scope

### Included

- Fixed-window traffic-signal states for the relevant experiment horizon.
- Signal states assigned to map movements, defined by incoming-to-outgoing route transitions.
- Stop-line anchors for signal-controlled incoming approaches.
- Active deceleration, stopping, holding, release, and explicit violation override.
- Signal compliance, right-of-way, conflict-zone occupancy, and risk validation.
- Signal-aware static and temporal visualization.
- A deterministic three-case supplementary benchmark.
- A regression run of the existing 29-case benchmark.

### Excluded

- Adaptive signal control.
- Optimization of cycle length, green split, or offset.
- A complete SUMO `tlLogic` runtime or simulator-coupled signal controller.
- Sensor, perception, planning, and vehicle-dynamics closed-loop simulation.
- Reclassification of the original 29 cases as signal-controlled experiments.
- Paper updates before all three experiments and the 29-case regression run are complete.

## 3. Chosen Approach

Implement reusable fixed-window signal control. A `SignalControlPlan` specifies the state of each controlled movement over the experiment horizon. Vehicles obtain a movement from their bound route rather than receiving an actor-specific color label. Actor expectations then state whether the actor should obey the signal, violate it, yield under a permissive indication, or remain protected by an exclusive phase.

This approach is preferred over two alternatives:

- Validation-only labels cannot demonstrate that traffic control changes trajectories.
- A complete dynamic signal-cycle implementation would require SUMO link-index parsing and runtime phase execution that is unnecessary for the three supplementary experiments.

## 4. Data Model

### 4.1 SignalControlPlan

The reusable plan contains:

```json
{
  "scenario_id": "signal_red_run_near_miss",
  "junction_id": "center",
  "control_mode": "fixed_window",
  "horizon_s": 10.0,
  "stop_lines": [],
  "movement_states": [],
  "actor_expectations": [],
  "conflict_zone": {}
}
```

### 4.2 SignalMovementState

A movement is identified by an incoming lane or edge and an outgoing lane or edge. Its state intervals use one of:

```text
RED
YELLOW
GREEN
GREEN_LEFT_ARROW
PERMISSIVE_GREEN
```

Each interval contains a closed-open time window `[start_s, end_s)`.

### 4.3 ActorSignalExpectation

Each controlled actor records:

```text
actor_id
movement_id
expected_compliance: obey | violate | permissive_yield | protected
expected_violation: none | red_light_running | unsafe_gap_acceptance
priority_relation
```

### 4.4 SignalEventReport

For every controlled actor, record:

```text
stop_line_arrival_time
stop_line_crossing_time
signal_state_at_crossing
minimum_speed_before_line
stopped_before_line
stop_duration
released_after_green
violation_detected
```

### 4.5 SignalValidationReport

The report contains separate sections for:

- map and movement binding;
- stop-line behavior;
- signal compliance;
- right-of-way semantics;
- conflict-zone occupancy;
- trajectory legality;
- risk or risk-suppression validity.

### 4.6 Stop-line construction

If the map already provides a stop line, use it. Otherwise, construct one perpendicular to the incoming lane centerline at 2.0 m before the lane endpoint at the controlled junction. Store both endpoints, the center point, the lane identifier, and the signed forward direction. Stop-line crossing is detected by a forward segment intersection; touching the line without moving across it is not a crossing event.

## 5. Active Motion Semantics

### 5.1 Obeying a red signal

The actor executes:

```text
route_follow
→ decelerate
→ stop_or_yield
→ hold before stop line
→ release after green
→ route_follow
```

The generated trajectory must reach near-zero speed before the stop line and remain behind it for the configured hold interval.

### 5.2 Red-light-running actor

The actor executes:

```text
route_follow
→ violation_override
→ cross stop line on RED
→ fast_approach
→ clear conflict zone
```

The violation is explicit in the plan and must be recovered from the trajectory by the validator. A trajectory is not accepted merely because the plan labels it as a violation.

### 5.3 Permissive left turn

The left-turn actor receives `PERMISSIVE_GREEN`; the opposing through vehicle receives `GREEN`. The left-turn actor is permitted to enter but must yield to opposing through traffic. The risky case uses an explicit `unsafe_gap_acceptance` decision followed by `turn_left`.

### 5.4 Protected left turn

The left-turn actor receives `GREEN_LEFT_ARROW`; the opposing through movement receives `RED`. The opposing actor decelerates and holds before the stop line until after the ego vehicle clears the conflict zone.

## 6. Experiment Cases

All cases use a clean four-way signalized intersection, legal forward route bindings, four vehicles, two core actors, and two background actors. Background actors obey their assigned signals and cannot occupy the protected core conflict window.

All cases use a 10.0 s fixed control horizon. Core movement states are frozen as follows:

| Case | Ego movement | Risk/opposing movement |
| --- | --- | --- |
| S1 | `GREEN` on `[0.0, 10.0)` | `RED` on `[0.0, 10.0)` |
| S2 | `PERMISSIVE_GREEN` on `[0.0, 10.0)` | `GREEN` on `[0.0, 10.0)` |
| S3 | `GREEN_LEFT_ARROW` on `[0.0, 4.5)`, `RED` on `[4.5, 10.0)` | `RED` on `[0.0, 5.0)`, `GREEN` on `[5.0, 10.0)` |

S3 timing must make ego exit the conflict zone before 4.5 s. The opposing vehicle may cross its stop line only at or after 5.0 s. Background movements receive deterministic non-conflicting windows recorded in the case configuration; those windows are identical in S2 and S3 unless a background movement geometrically conflicts with the protected-left phase, in which case it remains red in both cases.

### 6.1 Case S1: Red-Light-Running Crossing Near-Miss

**Core semantics**

- Ego travels straight through a green signal.
- The risk actor travels on the crossing approach under red.
- The risk actor deliberately violates the signal.
- The two actors pass through the central conflict zone without collision.

**Target metrics**

```text
collision = false
0.8 m <= d_min <= 1.5 m
0.8 s <= TTC* <= 1.2 s
abs(delta_t_arrival) <= 0.35 s
red_light_violation = true
```

**Mandatory checks**

- Ego crosses its stop line on green.
- Risk actor crosses its stop line on red.
- The detected violation actor matches the planned actor.
- Both routes use different incoming approaches and forward lane direction.
- The risk moment occurs in the central conflict zone.
- Background actors produce no violation or unintended collision.

### 6.2 Case S2: Permissive Left-Turn Small-Gap Conflict

**Core semantics**

- Ego performs a left turn under a permissive circular green.
- The opposing through risk actor has green and right of way.
- Ego accepts an insufficient gap, producing a non-collision near-miss.
- No red-light violation occurs.

**Target metrics**

```text
collision = false
0.8 m <= d_min <= 1.8 m
0.8 s <= TTC* <= 1.5 s
priority_actor = opposing_through_vehicle
yield_required_actor = ego
unsafe_gap_acceptance = true
red_light_violation = false
```

**Mandatory checks**

- Both core actors enter on a permissive or green indication.
- The opposing through movement is identified as the priority movement.
- The unsafe decision is a right-of-way/gap-acceptance event, not a signal-state violation.
- The left-turn and through routes originate from opposite incoming approaches.
- The near-miss occurs on the left-turn/through conflict geometry.

### 6.3 Case S3: Protected-Left Negative Control

S3 is a counterfactual pair with S2. It must use the same map, actor identities, initial positions, route bindings, and background layout. Only the signal plan and the resulting controlled timing may change.

**Core semantics**

- Ego receives a protected left arrow.
- The opposing through actor receives red.
- The opposing actor stops before the stop line.
- Ego clears the conflict zone before the opposing actor is released.

**Target metrics**

```text
collision = false
red_light_violation = false
opposing_vehicle_stopped = true
conflict_zone_overlap = false
PET >= 2.0 s
core_risk_suppressed = true
```

**Mandatory checks**

- S2 and S3 source hashes match for map, initial actor state, route binding, and background layout.
- The opposing actor reaches near-zero speed before the stop line.
- It does not cross on red.
- The core actors do not simultaneously occupy the conflict zone.
- The result is accepted because the intended risk is suppressed, not because a near-miss threshold is met.

## 7. Conflict-Zone and PET Definition

Define a route-derived conflict zone around the core route intersection. Each actor receives entry and exit times for this zone.

- If occupancy intervals overlap, `conflict_zone_overlap=true`.
- Otherwise, PET is the time from the first actor's exit to the second actor's entry.
- PET is used as the primary negative-control metric in S3.
- TTC remains supplementary and is only reported when the relative-motion estimate is defined.

The same conflict-zone geometry must be used for S2 and S3.

## 8. Validation Gates

Every case must pass all applicable gates:

### Map and route

- signalized four-way intersection;
- controlled junction and stop lines exist;
- each core route is bound to exactly one controlled movement;
- routes follow lane direction;
- crossing or opposing actors do not share an incoming approach.

### Signal and right of way

- signal state can be evaluated at stop-line crossing time;
- planned obedience or violation is recovered from generated motion;
- permissive left-turn priority is assigned to opposing through traffic;
- protected-left opposing traffic remains behind the stop line.

### Geometry and motion

- no lane departure or reverse motion;
- continuous heading and time;
- curvature, route-corridor distance, and lateral acceleration remain under the existing four-way generic validation thresholds, and the actual threshold values are copied into each report;
- stop and release phases do not create teleportation or speed discontinuities.

### Risk

- S1 and S2 meet their non-collision near-miss targets;
- S3 suppresses conflict-zone overlap and meets its PET target;
- background actors create no unplanned collision or signal violation.

## 9. Visualization

Both scenario images must render:

- stop lines;
- signal state for each core movement;
- ego in blue, risk actor in red, background actors in muted green/gray;
- stop-line crossing event and timestamp;
- violation marker for S1;
- priority/yield annotation for S2;
- stopped opposing vehicle and protected-left arrow for S3;
- conflict-zone entry/exit or highlighted risk moment;
- minimum-distance connector where applicable.

S2 and S3 must share camera bounds and visual styling to support direct comparison.

## 10. Outputs

Each case writes:

```text
signal_control_plan.json
signal_event_report.json
signal_validation_report.json
trajectory.json
validation_report.json
visualization.png
temporal_visualization.png
case_report.json
```

The experiment root writes:

```text
traffic_signal_experiment_report.json
traffic_signal_experiment_matrix.csv
traffic_signal_experiment_summary.md
sample_visualizations/
```

## 11. Evaluation Protocol

1. Run the three cases with fixed deterministic inputs and no live LLM dependency.
2. Require 3/3 cases to match their distinct expected outcomes; S3 passes by suppressing risk, not by generating a near-miss.
3. Confirm S2/S3 counterfactual source equality.
4. Run the existing 29-case mock benchmark unchanged as a regression suite.
5. Require the regression result to remain 29/29.
6. Freeze code version, configuration, thresholds, JSON reports, and visualizations.
7. Update the paper only after all gates pass.

The supplementary result must be reported separately from the main benchmark:

```text
Main benchmark: 29 predefined cases
Traffic-control supplement: 3 cases
```

The original 29 cases must not be described as dynamically signal-controlled.

## 12. Acceptance Criteria

1. Signal control is optional and defaults to disabled for existing scenarios.
2. Signal state actively changes compliant actors' speed and stop behavior.
3. Signal states bind to route movements, not arbitrary actor labels.
4. S1 detects exactly one planned red-light violation and produces a non-collision near-miss.
5. S2 detects unsafe permissive gap acceptance without reporting a red-light violation.
6. S3 uses the frozen S2 setup, stops opposing traffic, and suppresses conflict-zone overlap.
7. All three cases pass geometry, direction, temporal, signal, right-of-way, and background gates.
8. Signal-aware images expose stop lines, states, events, and core outcomes.
9. The existing 29-case benchmark remains 29/29 after the optional feature is added.
10. No manuscript file is modified during implementation or experiment execution.
