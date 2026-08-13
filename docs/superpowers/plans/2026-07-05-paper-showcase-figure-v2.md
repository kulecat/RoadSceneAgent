# Paper Showcase Four-Panel Figure V2 Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Generate a publication-ready 2x2 four-panel figure from the existing frozen MasterScenario with larger readable annotations, truthful risk metrics, and native vector SVG/PDF output.

**Architecture:** Add an isolated Matplotlib publication renderer that reads the existing `master_scenario_manifest.json` and frozen master artifacts without rerunning candidate search. One shared scene loader and one shared camera transform feed four layer-specific axes, ensuring all panels use identical map geometry, actor states, paths, and timing. Existing Pillow showcase rendering remains compatible and the Word manuscript is not touched.

**Tech Stack:** Python 3.11, Matplotlib, Pydantic v2, existing RoadSceneAgent schemas, pytest, Pillow for PNG metadata inspection.

---

## File Structure

- Create `roadscene_agent/paper_showcase/publication_figure.py`: frozen-data loading, panel drawing, vector/raster export, caption and verification report.
- Create `tests/test_paper_showcase_publication.py`: V2 titles, camera crop, metric integrity, frozen hashes, and PNG/SVG/PDF export tests.
- Modify `roadscene_agent/paper_showcase/__init__.py`: export the V2 rendering entry point.
- Generate only under `outputs/paper_showcase/four_way_near_miss_v2/`.
- Do not modify `docs/paper/*.docx`, Word build scripts, candidate trajectories, or authoritative experiment outputs.

## Task 1: Freeze the V2 Presentation Contract

**Files:**
- Create: `tests/test_paper_showcase_publication.py`
- Create: `roadscene_agent/paper_showcase/publication_figure.py`

- [ ] **Step 1: Write failing tests for titles, metric text, and camera zoom**

```python
from roadscene_agent.paper_showcase.publication_figure import (
    PANEL_TITLES_V2,
    metric_lines,
    zoom_camera_bounds,
)


def test_v2_panel_titles_match_paper_contract() -> None:
    assert PANEL_TITLES_V2 == {
        "a": "Map grounding",
        "b": "Interaction planning",
        "c": "Primitive paths",
        "d": "Timed near-miss validation",
    }


def test_metric_lines_are_truthful_and_do_not_claim_pet() -> None:
    lines = metric_lines(min_distance=1.166, arrival_delta=0.359, ttc=1.036)
    text = "\n".join(lines)
    assert "d_min(center) = 1.17 m" in text
    assert "Delta t_arrival = 0.36 s" in text
    assert "TTC* = 1.04 s" in text
    assert "PET" not in text


def test_zoom_camera_bounds_enlarges_map_without_changing_center() -> None:
    original = (0.0, 0.0, 100.0, 80.0)
    zoomed = zoom_camera_bounds(original, scale=0.80)
    assert zoomed == (10.0, 8.0, 90.0, 72.0)
```

- [ ] **Step 2: Run tests and verify RED**

Run:

```powershell
& 'C:\Users\HP\.conda\envs\roadsceneagent\python.exe' -m pytest tests/test_paper_showcase_publication.py -v
```

Expected: collection fails because `publication_figure` does not exist.

- [ ] **Step 3: Implement the minimal contract helpers**

Implement exact short titles, `metric_lines()`, and centered camera scaling in `publication_figure.py`. Use ASCII `Delta t_arrival` in the helper for stable text tests; the rendered figure may use the Unicode delta symbol through Matplotlib.

- [ ] **Step 4: Run tests and verify GREEN**

Run the same pytest command. Expected: three tests pass.

## Task 2: Load and Verify the Frozen MasterScenario

**Files:**
- Modify: `roadscene_agent/paper_showcase/publication_figure.py`
- Modify: `tests/test_paper_showcase_publication.py`

- [ ] **Step 1: Write a failing loader test**

```python
def test_load_publication_scene_preserves_manifest_hashes() -> None:
    scene = load_publication_scene(
        Path("outputs/paper_showcase/four_way_near_miss/master_scenario_manifest.json")
    )
    assert scene.manifest.selected_candidate_id == "candidate_043"
    assert scene.manifest.source_map_id == "generated_four_way_intersection_004"
    assert scene.hash_mismatches == []
    assert [actor.actor_id for actor in scene.timed.actors] == scene.manifest.actor_ids
```

- [ ] **Step 2: Run the loader test and verify RED**

Expected: failure because `load_publication_scene()` is missing.

- [ ] **Step 3: Implement `PublicationScene` and loader**

Load and validate:

```text
master_scenario_manifest.json
master/map_info.json
master/XYPath.json
master/trajectory.json
master/AnchorPlan.json
master/primitive_composer_report.json
master/primitive_composition_plan.json
```

Call `verify_master_hashes()` before returning. Raise `RuntimeError` on mismatches. Derive route bindings and interaction point only from loaded artifacts.

- [ ] **Step 4: Run the loader test and verify GREEN**

Expected: loader test passes with zero hash mismatches.

## Task 3: Implement Evidence-Bounded Panel Drawing

**Files:**
- Modify: `roadscene_agent/paper_showcase/publication_figure.py`
- Modify: `tests/test_paper_showcase_publication.py`

- [ ] **Step 1: Write failing structural tests for panel content**

```python
def test_panel_semantics_are_progressive() -> None:
    layers = publication_panel_layers()
    assert layers["a"] == {"map", "roles", "prompt", "conflict_region"}
    assert "interaction_graph" in layers["b"]
    assert "spatial_paths" not in layers["b"]
    assert "spatial_paths" in layers["c"]
    assert "timed_risk" in layers["d"]


def test_interaction_graph_contains_no_invented_background_edges() -> None:
    graph = interaction_graph_spec()
    assert graph["dangerous_edges"] == [("ego", "npc_attack")]
    assert graph["background_edges"] == []
```

- [ ] **Step 2: Run structural tests and verify RED**

Expected: failure because layer and graph helpers are missing.

- [ ] **Step 3: Implement shared drawing helpers**

Implement Matplotlib helpers for:

- lane boundaries, centerlines, and sparse direction arrows;
- actor-oriented rectangle patches using the frozen pose yaw;
- role colors: ego blue, risk actor deep orange-red, backgrounds muted green;
- a faint circular conflict region around the frozen interaction anchor;
- spatial paths and route-direction arrows;
- compact annotation boxes using 10-12 pt text at final figure size.

Use one shared `zoom_camera_bounds(..., scale=0.80)` result for all axes and preserve equal aspect ratio.

- [ ] **Step 4: Implement panel-specific layers**

- Panel (a): prompt box, initial actor poses, concise core entry/exit markers, faint conflict region.
- Panel (b): initial actors, interaction anchor, and an inset graph with only the verified ego-risk dangerous edge; background nodes remain unconnected.
- Panel (c): frozen spatial paths, interaction anchor, one `Core fragment: left-turn conflict` label, and core primitive labels only.
- Panel (d): frozen timed poses at `closest_time_s`, a prominent ego-risk connector, muted history trails, and the verified metric block with no PET.

- [ ] **Step 5: Run structural tests and verify GREEN**

Expected: all panel contract tests pass.

## Task 4: Export Native Vector and 300 DPI Artifacts

**Files:**
- Modify: `roadscene_agent/paper_showcase/publication_figure.py`
- Modify: `roadscene_agent/paper_showcase/__init__.py`
- Modify: `tests/test_paper_showcase_publication.py`

- [ ] **Step 1: Write a failing export test**

```python
def test_publication_export_is_vector_and_300dpi(tmp_path: Path) -> None:
    artifacts = render_publication_figure(
        Path("outputs/paper_showcase/four_way_near_miss/master_scenario_manifest.json"),
        tmp_path,
    )
    assert Path(artifacts["svg"]).read_text(encoding="utf-8").count("<image") == 0
    assert Path(artifacts["pdf"]).read_bytes().startswith(b"%PDF")
    with Image.open(artifacts["png"]) as image:
        assert image.info["dpi"][0] >= 299
        assert image.width >= 3600
    assert set(artifacts["panels"]) == set("abcd")
```

- [ ] **Step 2: Run the export test and verify RED**

Expected: failure because `render_publication_figure()` is missing.

- [ ] **Step 3: Implement final figure and panel exports**

Create a 2x2 full-width paper figure using `figsize=(14.0, 8.8)` with tight subplot spacing and no decorative axis frames. Save:

```text
showcase_figure.svg
showcase_figure.pdf
showcase_figure_300dpi.png
showcase_panel_a.png
showcase_panel_b.png
showcase_panel_c.png
showcase_panel_d.png
```

Set Matplotlib `svg.fonttype="none"` and draw all visual content as vector artists. Do not embed raster panel images in SVG/PDF.

- [ ] **Step 4: Write caption and verification artifacts**

Write `showcase_caption_zh_en.md` with definitions for minimum center distance, arrival delta, and `TTC*`. Write `figure_verification.json` containing:

- source manifest path and source hashes;
- output file SHA-256 values;
- panel titles and shared camera bounds;
- displayed metric values and source fields;
- PNG dimensions and DPI;
- `pet_displayed=false` and `word_files_modified=false`.

- [ ] **Step 5: Export `render_publication_figure` from package init**

Add:

```python
from roadscene_agent.paper_showcase.publication_figure import render_publication_figure
```

- [ ] **Step 6: Run export tests and verify GREEN**

Expected: SVG has no raster `<image>` elements, PDF is valid, PNG is 300 DPI, and panel PNGs exist.

## Task 5: Render the Approved V2 Figure and Perform Visual QA

**Files:**
- Generate: `outputs/paper_showcase/four_way_near_miss_v2/*`
- Do not modify Word files.

- [ ] **Step 1: Render from the frozen source manifest**

Run:

```powershell
& 'C:\Users\HP\.conda\envs\roadsceneagent\python.exe' -m roadscene_agent.paper_showcase.publication_figure `
  --manifest outputs/paper_showcase/four_way_near_miss/master_scenario_manifest.json `
  --output-dir outputs/paper_showcase/four_way_near_miss_v2
```

Expected: all required PNG/SVG/PDF/caption/verification files are generated without candidate search.

- [ ] **Step 2: Inspect the 300 DPI figure at original resolution**

Check:

- the map is visibly larger than V1;
- all four titles remain readable at a two-column-width preview;
- the prompt box and graph inset do not obscure actors;
- panel (c) contains no background-path label clutter;
- panel (d) clearly shows the risk connector and truthful metrics;
- no extra footer or panel frame remains.

- [ ] **Step 3: Iterate annotation positions if visual QA fails**

Only adjust typography, camera crop, label placement, line width, and subplot spacing. Do not alter paths, timing, or metrics.

- [ ] **Step 4: Run focused and regression tests**

Run:

```powershell
& 'C:\Users\HP\.conda\envs\roadsceneagent\python.exe' -m pytest tests/test_paper_showcase_publication.py tests/test_paper_showcase.py -v
```

Expected: all focused and existing showcase tests pass.

- [ ] **Step 5: Verify Word files were not modified**

Compare repository timestamps/status for `docs/paper/*.docx` and `docs/paper/build_word_draft.py`; record `word_files_modified=false` in `figure_verification.json`.

