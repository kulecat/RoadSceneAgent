# Paper Showcase Four-Panel Figure V2 Design

## Goal

Iterate the existing four-panel paper showcase figure without changing the frozen `MasterScenario`. The revised figure must make the RoadSceneAgent generation hierarchy readable at two-column paper scale while keeping every displayed trajectory and metric traceable to generated artifacts.

The four panels form one progressive narrative:

```text
Map grounding
-> Interaction planning
-> SceneFragment and primitive spatial paths
-> Timed near-miss validation
```

## Frozen MasterScenario Contract

All panels use the existing selected scenario `paper_showcase_candidate_043` and preserve:

- map: `generated_four_way_intersection_004`;
- actors: `ego`, `npc_attack`, `npc_bg_1`, `npc_bg_2`, `npc_bg_3`;
- initial positions, headings, speeds, route bindings, anchors, spatial paths, and timed trajectories;
- core semantic interaction: legal ego left turn versus risk-actor straight movement;
- selected metrics: minimum center distance `1.166 m`, displayed risk-moment TTC `1.036 s`, arrival delta `0.359 s`, and `collision=false` under the current project collision criterion;
- camera bounds and actor color identity.

Rendering may change cropping, typography, annotation placement, and visible layers. It must not regenerate, perturb, or hand-edit trajectories or timing.

## Shared Visual Design

- Use a compact horizontal four-panel layout with no decorative outer frames and minimal inter-panel gutters.
- Increase effective map scale by approximately 25% through tighter camera framing and reduced internal padding.
- Increase all text by 1.5-2 times relative to the current figure.
- Use consistent colors in every panel:
  - ego: blue;
  - risk actor: red or deep orange-red;
  - background actors: muted green or gray-green;
  - interaction anchor: orange;
  - dangerous edge and closest-distance connector: dark red or magenta-red.
- Preserve lane boundaries, centerlines, and direction arrows, but keep them visually subordinate to core actors.
- Remove the small footer explanation from the composite figure. Detailed interpretation belongs in the paper caption.
- Keep labels away from actor poses, paths, direction arrows, and the core conflict region.

## Panel Responsibilities

### (a) Map grounding

Purpose: show how the input requirement is grounded to a concrete road structure and actor placement.

Display:

- a compact prompt/constraint box: `Four-way left-turn near-miss`;
- the selected four-way map and lane directions;
- the frozen initial poses of ego, risk actor, and background actors;
- concise start and intended-exit markers for ego and risk actor without showing their full future paths;
- a faint conflict-region highlight derived from the selected map/conflict anchor.

Do not display primitive names, timing markers, or risk values.

### (b) Interaction planning

Purpose: show actor roles and the planned dangerous relation before trajectory execution.

Display:

- the same map, camera, and initial actor poses as panel (a);
- a compact InteractionGraph inset containing `ego (left turn)` and `risk actor (straight)` connected by a dangerous edge;
- background actors as neutral background nodes;
- the interaction anchor in the map view.

Only graph relations present in project artifacts may be drawn. Do not invent safe-follow or safe-turn edges merely for visual richness. SceneFragment labels are deferred to panel (c).

### (c) Primitive paths

Purpose: show how the interaction plan becomes executable spatial motion.

Display:

- the same map and frozen spatial paths;
- `Core fragment: left-turn conflict` as a compact fragment label;
- core primitive labels only:
  - ego: `turn_left`;
  - risk actor: `straight / fast_approach` using the exact registered primitive naming available in the frozen plan;
- the interaction anchor;
- background paths with minimal or no text labels.

Do not display time markers, closest-distance lines, or final validation metrics.

### (d) Timed near-miss validation

Purpose: show that temporal calibration creates the intended non-collision interaction.

Display:

- the same spatial paths, with visual emphasis on the risk moment;
- ego and risk-actor poses at the closest/risk moment;
- a prominent connector between the two core actors;
- the interaction anchor;
- a compact metric block:

```text
d_min(center) = 1.17 m
Delta t_arrival = 0.36 s
TTC* = 1.04 s
collision = false
Validation passed
```

`TTC*` is the displayed relative-motion TTC evaluated at the selected highlighted risk moment and must be defined in the caption. `Delta t_arrival` is the arrival-time relation used by the current MasterScenario and must not be labeled as PET.

## Metric Integrity Rules

- The current minimum-distance implementation measures synchronized actor-center distance. The figure must use `d_min(center)` or the caption phrase `minimum center distance`; it must not call this body clearance.
- The current collision result follows the project's existing distance-threshold criterion. The figure must not claim OBB collision checking unless that computation is separately implemented and verified.
- PET is omitted from V2 because the current showcase artifacts do not compute conflict-region occupancy intervals.
- No metric may be introduced by visual estimation or manual editing.

## Outputs

Write revised assets under:

```text
outputs/paper_showcase/four_way_near_miss_v2/
```

Required outputs:

- `showcase_panel_a.png`;
- `showcase_panel_b.png`;
- `showcase_panel_c.png`;
- `showcase_panel_d.png`;
- `showcase_figure.svg`;
- `showcase_figure.pdf`;
- `showcase_figure_300dpi.png`;
- `showcase_caption_zh_en.md`;
- `master_scenario_manifest.json` copied or referenced without content changes;
- `figure_verification.json` recording dimensions, hashes, metric sources, and frozen-scenario consistency.

The Word manuscript is out of scope.

## Verification

The revision is accepted only if:

1. all four panels resolve to the same frozen map, actor-state, path, timing, and camera hashes;
2. panel titles exactly match the four approved short titles;
3. no footer microtext or decorative panel border remains;
4. the map occupies approximately 25% more panel area than in the current figure;
5. all displayed text remains readable in a two-column-width downscaled preview;
6. the InteractionGraph inset contains only evidence-backed nodes and edges;
7. panel (c) emphasizes core primitives and suppresses background text clutter;
8. panel (d) displays the verified MasterScenario values and does not display PET;
9. SVG and PDF are vector outputs, and the PNG is exported at 300 DPI;
10. visual inspection confirms that trajectories, arrows, labels, and the risk connector do not overlap incoherently.

