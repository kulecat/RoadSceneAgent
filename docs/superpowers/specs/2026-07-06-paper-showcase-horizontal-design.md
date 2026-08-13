# Paper Showcase Horizontal Four-Panel Figure Design

## Goal

Create a publication-ready `1 x 4` version of Figure 2 from the frozen V3 MasterScenario. The new figure must reduce vertical space while preserving the progressive story, complete BEV geometry, and truthful near-miss metrics.

## Frozen Content

- Reuse `paper_showcase_candidate_043` without changing map geometry, actors, routes, paths, timing, or validation metrics.
- Preserve panel order and titles: Map grounding, Interaction planning, Primitive paths, and Timed near-miss validation.
- Preserve ego blue, risk red, background muted green, and interaction orange.
- Preserve `collision=false`, `d_min(center)=1.17 m`, `Delta t_arrival=0.36 s`, and `TTC*=1.04 s`.

## Horizontal Layout

- Use a wide `7200 x 1800` canvas at 300 DPI.
- Place four equal panels in one row with consistent camera bounds and map scale.
- Reflow annotations for the narrower panel width; do not merely scale the existing 2 x 2 SVG.
- Use compact boxes and enlarged typography suitable for full-page-width placement.
- Keep the complete connected road surface in every panel and avoid panel borders.

## Panel Responsibilities

- `(a)` shows the concise prompt/map constraint, legal route grounding, and initial actor roles.
- `(b)` shows the interaction anchor and a compact ego-risk InteractionGraph; background actors remain independent safe fragments.
- `(c)` shows the core SceneFragment, `turn_left`, `fast_approach`, and spatial paths.
- `(d)` shows rollout-style ghost poses, highlighted closest poses, the distance connector, and a compact risk metric box.

## Acceptance Criteria

1. Output is a true `1 x 4` composition using the unchanged frozen source hashes.
2. All titles and critical annotations remain readable in a 1800 px-wide reduced preview.
3. The road surface is connected and lane-direction arrows remain visible.
4. No conflict-region circle is drawn.
5. Highlighted ego and risk glyphs do not intersect.
6. The PNG is 300 DPI and the SVG contains no embedded raster image.
7. Existing V1/V2/V3 outputs and all Word files remain unchanged.

