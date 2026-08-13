# Paper Showcase Four-Panel Figure V3 Design

## Goal

Produce a hybrid publication figure that combines the complete BEV road appearance and rollout readability of V1 with the progressive information structure and truthful metrics of V2. Continue using the frozen `paper_showcase_candidate_043` MasterScenario and a 2x2 layout.

## Frozen Data Contract

V3 preserves the V2 source data without regeneration:

- map `generated_four_way_intersection_004`;
- the same five actors, initial states, route bindings, paths, anchors, and timed trajectories;
- the same camera bounds and semantic colors;
- minimum center distance `1.166 m`, arrival delta `0.359 s`, highlighted TTC `1.036 s`, and current-project `collision=false` result.

Only map rendering, visual hierarchy, line weights, annotations, and symbolic vehicle-glyph size may change.

## Hybrid Visual Approach

### Complete road geometry

Use the existing `road_surface_render_polygons(map_info)` geometry pipeline from the production visualization module. Emit its unified road exterior, holes, SUMO junction shape, lane boundaries, centerlines, and direction arrows as native SVG elements. The intersection center must read as one continuous drivable surface rather than four detached approaches.

The conflict anchor must not be enclosed by a circular or elliptical conflict-region highlight. Where needed, use only a small orange star or point marker.

### Panel structure

Keep the approved titles:

1. `(a) Map grounding`
2. `(b) Interaction planning`
3. `(c) Primitive paths`
4. `(d) Timed near-miss validation`

Panel (a) keeps the concise prompt/map-constraint box and actor grounding. Panel (b) keeps the InteractionGraph inset. Panel (c) keeps the core SceneFragment label, core primitive labels, spatial paths, and a small anchor marker. Panel (d) keeps the risk metric box but restores the rollout-style vehicle-history presentation from V1.

### Trajectory and vehicle styling

- Reduce primitive path width by approximately 35% relative to V2.
- Reduce trajectory arrow size by approximately 40% relative to V2.
- Preserve the blue ego path, red risk path, and muted gray-green background paths.
- Use faded past/future pose glyphs in panel (d), with the risk-moment core poses emphasized.
- Draw the closest-distance connector directly between the two highlighted core poses.
- Use symbolic core pose scale `0.50`. At the frozen risk moment, this produces non-intersecting oriented rectangles with approximately `0.12 m` visual gap while preserving actor centers and headings.
- Add an automated oriented-rectangle non-intersection check for the displayed risk poses.

### Annotation style

- Use white annotation boxes with neutral gray borders by default.
- Reserve colored borders for the prompt, InteractionGraph dangerous edge, core primitive names, and final risk metrics.
- Replace `background actors (no invented edges)` with `background: independent safe fragments`.
- Keep all three background actors to preserve the MasterScenario, but suppress unnecessary per-actor labels outside panel (a).
- Remove large white margins and panel frames while keeping a readable 2x2 composition.

## Panel (d) Risk Presentation

Panel (d) should visually resemble the V1 timed rollout:

- complete connected road surface;
- complete colored paths but thinner than V1/V2;
- faded vehicle poses before/after the highlighted moment;
- emphasized ego and risk pose glyphs at the highlighted moment;
- visible closest-distance connector;
- compact risk metric box:

```text
d_min(center) = 1.17 m
Delta t_arrival = 0.36 s
TTC* (risk moment) = 1.04 s
collision = false
Validation passed
```

No conflict-region circle and no PET claim are permitted.

## Outputs

Write V3 assets only under:

```text
outputs/paper_showcase/four_way_near_miss_v3/
```

Generate native SVG, vector PDF, 300 DPI PNG, four panel PNGs, bilingual caption, copied manifest, and `figure_verification.json`. Do not modify Word files or overwrite V1/V2 assets.

## Acceptance Criteria

1. The intersection appears as one connected road surface in all four panels.
2. All four panels use identical frozen source hashes and camera bounds.
3. No conflict-region circle or ellipse is present.
4. The InteractionGraph contains only the verified ego-risk dangerous edge.
5. Background wording is `background: independent safe fragments`.
6. Primitive lines and arrows are visibly lighter and smaller than V2.
7. Panel (d) restores rollout-style faded poses and a clear closest-distance connector.
8. Highlighted ego and risk rectangles do not intersect at symbolic scale `0.50`.
9. SVG contains no embedded raster image; PDF remains vector; PNG is 300 DPI.
10. Word files are unchanged.

