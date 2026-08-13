# GitHub Showcase Dual Video Assets Design

## Goal

Produce two traceable publication-style video sets for the nine RoadSceneAgent road-map configurations. The collision set shows a visible physical contact and stops at the first oriented-bounding-box contact. The near-miss set shows a clear safety-critical interaction without contact and continues after the risk event.

The existing first-batch videos remain unchanged. These derived assets are visual showcase material and must not replace quantitative benchmark evidence.

## Scenario Coverage

Each set contains exactly one video for every configuration:

1. multi-lane straight;
2. freeway mainline;
3. freeway ramp;
4. four-way intersection;
5. T-intersection;
6. curve road;
7. roundabout;
8. equal-angle 120-degree Y-intersection;
9. asymmetric Y-intersection.

The two versions for a configuration use the same map and interaction family. Existing benchmark paths are reused where they produce continuous and directionally valid motion. Controlled presentation derivatives may adjust actor start times, speed profiles, and small corridor-constrained lateral offsets. Each derivative is recorded as `showcase_demo` and does not alter its source benchmark artifacts.

## Rendering Contract

Both sets retain the approved four-panel showcase visual language:

- complete light-gray BEV road surface and dark exterior boundaries;
- visible lane-direction arrows;
- blue ego, deep red risk actor, and muted gray-green background actors;
- oriented vehicle rectangles and short fading trails;
- compact title and metric panels located outside the core road interaction;
- 1920x1080 H.264 MP4 output with matching PNG posters.

The showcase renderer must not draw lane centerlines. It must also omit interaction-point and collision-point markers, orange stars, circles, and related point labels. Numerical values shown in a video must be recomputed from the final derived timed trajectories.

## Collision Set

Each collision video must satisfy the following presentation sequence:

1. both core actors are visible and moving before the contact event;
2. their routes form the intended interaction without wrong-way motion or teleportation;
3. the renderer detects the first intersection of the actors' full-scale oriented vehicle rectangles;
4. source time stops advancing at that first contact frame;
5. the contact pose is held for approximately 0.4 seconds, after which the video ends.

The renderer must not advance either vehicle through the other after contact. It may display the measured event time and `collision=true`, but it must not name or mark a collision point.

## Near-Miss Set

Each near-miss video must satisfy the following presentation sequence:

1. both core actors are visible and moving before the risk event;
2. the actors approach closely enough for the interaction to be visually unambiguous;
3. their full-scale oriented rectangles never intersect;
4. both actors continue along their legal routes for approximately 2-3 seconds after the closest approach, subject to route length;
5. the end state visibly resolves the interaction rather than freezing at the risk moment.

Candidate selection prioritizes a clear oriented-box gap, smooth motion, readable relative timing, and adequate post-event continuation. A center-distance value alone is insufficient to classify a near miss.

## Roundabout Correction

The current roundabout source presents the risk actor only from `t=2.603 s`, while the ego trajectory ends near `t=2.700 s`. Because the renderer hides actors before their first trajectory point, this creates an apparent mid-video spawn. This is a source-timeline and presentation-window problem, not a road-surface rendering problem.

The dual-set roundabout videos must therefore use newly composed presentation trajectories bound to existing legal roundabout enter, circulate, and exit routes. Requirements are:

- both core actors are visible at the first moving frame;
- each core actor has at least about two seconds of continuous visible motion before the interaction;
- no actor appears for the first time near the risk event;
- the collision variant stops at first contact in the entry/exit conflict region;
- the near-miss variant uses a small temporal separation and continues for at least about two seconds after closest approach;
- background vehicles do not obscure the interaction.

## Derivation and Candidate Selection

For each terrain and outcome, generate deterministic candidates in this order:

1. apply a bounded start-time shift to align or separate the core actors;
2. adjust speed profiles while preserving monotonic route progress;
3. if timing alone cannot produce the target outcome, apply a small smooth route-local lateral offset inside the drivable corridor;
4. reject any candidate with reverse motion, discontinuity, wrong-way traversal, road departure, abrupt appearance, or background interference.

Collision candidates are ranked by pre-contact visibility, contact readability, smoothness, and label clearance. Near-miss candidates are ranked by non-contact clearance, risk readability, post-event continuation, smoothness, and label clearance.

## Output Layout

Write all new assets under:

```text
outputs/github_showcase_dual/
  videos/
    collision/
    near_miss/
    candidates/<outcome>/<terrain>/
  posters/
    collision/
    near_miss/
  manifests/
    video_catalog.json
    collision_selection_report.json
    near_miss_selection_report.json
  review/
    collision_contact_sheet.png
    near_miss_contact_sheet.png
    review_index.md
```

Each manifest entry records the source case, map ID, interaction family, derived timing and lateral parameters, outcome, first-contact or closest-approach time, center distance, oriented-box clearance, output paths, and validation summary.

## Verification

Automated verification must check:

- 18 MP4 files and 18 matching posters exist and decode successfully;
- each outcome set contains all nine configurations exactly once;
- lane centerlines and interaction-point markers are disabled in the showcase renderer;
- collision videos stop source-time progression at the first OBB contact;
- near-miss videos contain no OBB intersection and include post-event movement;
- all actor trajectories are continuous and directionally monotonic;
- all core actors are visible before the highlighted event;
- roundabout core actors do not appear mid-video;
- displayed metrics match the final rendered timed trajectories;
- source benchmark artifacts and first-batch showcase videos remain unchanged.

## Acceptance Criteria

1. Nine collision and nine near-miss MP4 videos are generated.
2. Collision videos end at first physical contact without post-impact traversal.
3. Near-miss videos remain contact-free and visibly continue after the risk event.
4. No video contains lane centerlines or a collision/interaction-point marker.
5. Lane-direction arrows remain visible.
6. The roundabout interaction has continuous, visible approaches for both core actors.
7. All selected videos pass the minimum plausibility and visual-readability gates.
8. Derived showcase results are clearly separated from quantitative benchmark results.
