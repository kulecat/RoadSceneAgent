# Paper Showcase Four-Panel Figure V3 Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Render a V3 four-panel paper figure that restores V1's connected BEV road surface and rollout-style temporal poses while preserving V2's progressive semantic overlays and frozen MasterScenario.

**Architecture:** Extend the native-SVG publication renderer with V3-specific road-surface, path-style, graph-caption, and timed-rollout layers. Reuse the existing frozen scene loader, transforms, metrics, Edge vector/PDF export, and verification pipeline. Add a separate V3 CLI and output directory so V1/V2 artifacts remain untouched.

**Tech Stack:** Python 3.11, native SVG, Pillow, Shapely, existing RoadSceneAgent road-surface geometry helpers, Microsoft Edge headless export, pytest.

---

## Task 1: Lock the Connected-Road and Non-Collision Contracts

**Files:**
- Create: `tests/test_paper_showcase_publication_v3.py`
- Modify: `roadscene_agent/paper_showcase/publication_figure.py`

- [ ] Write failing tests asserting that `build_v3_road_surface_svg(scene, transform)` emits at least one closed filled road polygon, that V3 panel markup contains no conflict-region circle, and that the background caption is `background: independent safe fragments`.
- [ ] Run the focused test and verify it fails because V3 helpers do not exist.
- [ ] Add `V3_RISK_POSE_SCALE = 0.50`, `v3_pose_polygons()`, and `v3_pose_clearance()` using Shapely oriented polygons at the frozen closest time.
- [ ] Add a test asserting the two core display polygons do not intersect and have positive clearance.
- [ ] Run the focused contract tests and verify they pass.

## Task 2: Restore Complete Production Road Geometry in SVG

**Files:**
- Modify: `roadscene_agent/paper_showcase/publication_figure.py`
- Modify: `tests/test_paper_showcase_publication_v3.py`

- [ ] Import `road_surface_render_polygons`, `lane_render_paths`, and `lane_direction_arrow_lanes` from the production visualization module.
- [ ] Convert each unified road exterior and its holes to one SVG path with `fill-rule="evenodd"`, a light road-surface fill, and a neutral outer stroke.
- [ ] Draw lane boundaries, centerlines, and smaller direction arrows over the connected surface.
- [ ] Add a test that V3 SVG contains the connected-road marker and does not contain the V2 detached-road marker.
- [ ] Run focused tests and verify the road-geometry assertions pass.

## Task 3: Implement V3 Panel Styling and Rollout Risk Presentation

**Files:**
- Modify: `roadscene_agent/paper_showcase/publication_figure.py`
- Modify: `tests/test_paper_showcase_publication_v3.py`

- [ ] Add V3 spatial-path drawing with core width `5.2 px`, background width `3.2 px`, and small arrow markers.
- [ ] Add the academic graph caption `background: independent safe fragments` without drawing unverified background edges.
- [ ] Build V3 panels with the same titles and frozen camera, omitting `_conflict_region()` entirely.
- [ ] Restore V1-style panel (d): draw faded poses at `t-1 s` and `t+1 s`, emphasized poses at the risk moment, the closest-distance connector, and the truthful V2 metric box.
- [ ] Add tests that the V3 markup includes ghost-pose groups, the closest connector, no PET, and no conflict-region circle.
- [ ] Run focused tests and verify all V3 panel-style tests pass.

## Task 4: Add Isolated V3 Export and Verification

**Files:**
- Modify: `roadscene_agent/paper_showcase/publication_figure.py`
- Create: `roadscene_agent/paper_showcase/publication_figure_v3.py`
- Modify: `tests/test_paper_showcase_publication_v3.py`

- [ ] Add `render_publication_figure_v3(manifest_path, output_dir)` using `_build_svg_v3()` and the existing Edge/Pillow export helpers.
- [ ] Write V3 caption and `figure_verification.json` fields for connected road surface, no conflict circle, pose scale, polygon clearance, no PET, and unchanged Word files.
- [ ] Add the CLI defaults:

```text
manifest: outputs/paper_showcase/four_way_near_miss/master_scenario_manifest.json
output: outputs/paper_showcase/four_way_near_miss_v3
```

- [ ] Add an export test asserting SVG contains no `<image>`, PDF begins with `%PDF`, PNG is `4200x2640` at 300 DPI, and all four panel PNGs exist.
- [ ] Run V3 export tests and verify they pass.

## Task 5: Render, Inspect, Iterate, and Regress

**Files:**
- Generate only: `outputs/paper_showcase/four_way_near_miss_v3/*`

- [ ] Run the V3 CLI from the frozen manifest.
- [ ] Inspect the full PNG and panel (d) at original resolution.
- [ ] If needed, adjust only road fill, line widths, arrow sizes, label positions, and glyph opacity; do not change trajectories or timing.
- [ ] Run:

```powershell
& 'C:\Users\HP\.conda\envs\roadsceneagent\python.exe' -m pytest `
  tests/test_paper_showcase_publication_v3.py `
  tests/test_paper_showcase_publication.py `
  tests/test_paper_showcase.py -q
```

- [ ] Verify source hashes match, SVG has no raster images, displayed V3 rectangles do not intersect, required artifacts are non-empty, and Word timestamps remain unchanged.

