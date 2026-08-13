# Paper Showcase Horizontal Four-Panel Figure Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Render a publication-ready horizontal `1 x 4` Figure 2 from the frozen V3 MasterScenario.

**Architecture:** Add isolated horizontal-layout helpers and a dedicated CLI while reusing the V3 scene loader, BEV renderer, trajectories, metrics, and export pipeline. Keep V3 behavior unchanged and write outputs to a new directory.

**Tech Stack:** Python 3.11, native SVG, Pillow, Shapely, Microsoft Edge headless export, pytest.

---

### Task 1: Lock the horizontal layout contract

**Files:**
- Create: `tests/test_paper_showcase_publication_horizontal.py`
- Modify: `roadscene_agent/paper_showcase/publication_figure.py`

- [ ] Add failing tests for `7200 x 1800`, four same-row panel slots, unchanged source camera, no conflict circle, and compact panel titles.
- [ ] Run the focused test and confirm failure because horizontal helpers do not exist.
- [ ] Add horizontal canvas and slot constants plus a horizontal panel transform.
- [ ] Re-run the focused tests and confirm they pass.

### Task 2: Add horizontal panel rendering

**Files:**
- Modify: `roadscene_agent/paper_showcase/publication_figure.py`
- Test: `tests/test_paper_showcase_publication_horizontal.py`

- [ ] Add failing tests for compact prompt, graph, primitive, and risk overlays.
- [ ] Implement panel-specific horizontal overlays while reusing V3 road, path, pose, and anchor layers.
- [ ] Verify all overlay tests pass and V3 tests remain green.

### Task 3: Export and visually verify

**Files:**
- Create: `roadscene_agent/paper_showcase/publication_figure_horizontal.py`
- Generate: `outputs/paper_showcase/four_way_near_miss_horizontal/*`

- [ ] Add a failing export test for SVG, PDF, 300-DPI PNG, and reduced preview.
- [ ] Implement the dedicated renderer and CLI.
- [ ] Render the figure, inspect the full image and reduced preview, and adjust only layout styling if necessary.
- [ ] Run focused and regression tests, then verify source hashes and non-intersecting risk glyphs.

