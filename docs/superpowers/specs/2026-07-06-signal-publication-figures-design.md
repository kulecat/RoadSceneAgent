# Signal-Control Supplementary Publication Figures Design

## Goal

Create three separate publication-ready figures for the verified S1, S2, and S3 traffic-control experiments. Each figure must use the actual map, TimedTrajectory, SignalControlPlan, signal events, and validation metrics.

## Shared Visual System

- Canvas: `3000 x 2200`, 300 DPI, compact 4:3 composition.
- Connected BEV road surface with visible lane-direction arrows and stop lines.
- Ego is blue, risk actor is red, background actors are muted green.
- Full trajectories are faint; traveled portions and highlighted poses are saturated.
- Signal state is shown beside each controlled stop line.
- No conflict-region circle is used; a small orange anchor may mark the interaction location.
- A compact top-left semantics box and top-right metrics box explain the case.

## Case-Specific Evidence

- S1: show ego green, risk red, risk crossing the stop line, one expected red-light violation, and the non-collision near-miss metrics.
- S2: show permissive-green left turn, opposing-through priority, unsafe gap acceptance, zero red violations, PET, and near-miss metrics.
- S3: show protected green-left arrow, opposing red, the risk actor stopped before the line, no conflict-zone overlap, PET, minimum distance, and `risk suppressed`.

## Acceptance Criteria

1. Three separate 300-DPI PNGs are produced from the authoritative experiment artifacts.
2. S2 and S3 source hashes remain identical as required by the counterfactual experiment.
3. Displayed metrics match each `case_report.json` and `signal_validation_report.json`.
4. Vehicle poses follow the recorded TimedTrajectory and do not imply collisions.
5. Text remains readable in a 1200-pixel-wide reduced preview.
6. No Word file is modified.

