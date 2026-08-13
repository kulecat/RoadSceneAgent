# GitHub Showcase Video Assets Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Generate a first review batch of nine consistent 1080p MP4 scenario videos, posters, manifests, and a contact sheet from the authoritative `full_mock_v15` cases.

**Architecture:** Add a focused `showcase_video` package that loads frozen case artifacts, interpolates timed actor poses, draws publication-style Pillow frames using the existing road-surface and lane-direction helpers, encodes H.264 with `imageio-ffmpeg`, and writes traceable review assets. The first batch changes presentation parameters only; trajectory regeneration is deferred until the user rejects a case.

**Tech Stack:** Python 3.11, Pydantic, Pillow, NumPy, imageio, imageio-ffmpeg, existing RoadSceneAgent map and trajectory schemas, pytest.

**Repository note:** The workspace contains a nonfunctional empty `.git` directory, so commit steps cannot be executed. All outputs use new paths and do not overwrite benchmark evidence.

---

### Task 1: Add video encoding dependencies and package models

**Files:**
- Modify: `environment.yml`
- Create: `roadscene_agent/showcase_video/__init__.py`
- Create: `roadscene_agent/showcase_video/models.py`
- Create: `tests/test_showcase_video.py`

- [ ] **Step 1: Write failing model tests**

Add tests that instantiate `ShowcaseCaseSpec`, `RenderVariant`, and `VideoArtifact`, require a 1920x1080 canvas, reject duplicate case IDs in a catalog, and serialize paths as strings.

```python
def test_showcase_video_models_enforce_publication_defaults():
    spec = ShowcaseCaseSpec(
        case_id="smoke_four_way_left_turn",
        terrain="four_way_intersection",
        interaction_label="Left-turn near-miss",
    )
    assert spec.canvas_size == (1920, 1080)
    assert spec.duration_s == 10.0
    assert spec.fps == 24
```

- [ ] **Step 2: Run the focused test and confirm failure**

Run:

```powershell
& 'C:\Users\HP\.conda\envs\roadsceneagent\python.exe' -m pytest tests\test_showcase_video.py -q
```

Expected: collection fails because `roadscene_agent.showcase_video` does not exist.

- [ ] **Step 3: Add dependencies**

Add these pip dependencies under `environment.yml`:

```yaml
      - imageio
      - imageio-ffmpeg
```

Install them into the active environment for this run:

```powershell
& 'C:\Users\HP\.conda\envs\roadsceneagent\python.exe' -m pip install imageio imageio-ffmpeg
```

- [ ] **Step 4: Implement typed models**

Define:

```python
class ShowcaseCaseSpec(BaseModel):
    case_id: str
    terrain: str
    interaction_label: str
    duration_s: float = 10.0
    fps: int = 24
    canvas_size: tuple[int, int] = (1920, 1080)
    source_root: str = "outputs/experiments/full_mock_v15/cases"

class RenderVariant(BaseModel):
    variant_id: str
    zoom: float = 1.0
    time_padding_s: float = 0.6
    trail_s: float = 2.0
    annotation_density: str = "compact"

class VideoArtifact(BaseModel):
    case_id: str
    terrain: str
    source_case: str
    status: str
    video_path: str
    poster_path: str
    duration_s: float
    fps: int
    measured_metrics: dict[str, object] = Field(default_factory=dict)
    tuning_parameters: dict[str, object] = Field(default_factory=dict)
    validation_summary: dict[str, object] = Field(default_factory=dict)
```

Add `validate_unique_cases(specs)` that raises `ValueError` for duplicate `case_id` or `terrain` values.

- [ ] **Step 5: Run tests**

Expected: model tests pass.

### Task 2: Implement the frozen case catalog and loader

**Files:**
- Create: `roadscene_agent/showcase_video/catalog.py`
- Modify: `tests/test_showcase_video.py`

- [ ] **Step 1: Write failing catalog tests**

Test that `default_showcase_cases()` returns exactly the nine approved cases and terrains, and that `load_case_bundle()` loads `MapInfo`, `XYPath`, `TimedTrajectory`, `AnchorPlan`, and `ValidationReport` from one authoritative case.

```python
EXPECTED_CASES = {
    "multi_lane_straight": "smoke_multi_lane_straight_lane_change",
    "freeway_mainline": "smoke_freeway_cut_in",
    "freeway_ramp": "smoke_ramp_merge",
    "four_way_intersection": "smoke_four_way_left_turn",
    "t_intersection": "smoke_t_intersection_turn_collision",
    "curve_road": "smoke_curve_opposite_intrusion",
    "roundabout": "smoke_roundabout_exit_cut_in",
    "y_intersection_120": "smoke_y_120_turn_crossing",
    "y_intersection_asymmetric": "smoke_y_asymmetric_turn_collision",
}
```

- [ ] **Step 2: Run the catalog tests and confirm failure**

Expected: import failure for `catalog.py`.

- [ ] **Step 3: Implement catalog loading**

`load_case_bundle(root, spec)` must:

1. read `pipeline_report.json` and resolve `selected_map.map_info_path` relative to the repository root;
2. load `scenario/XYPath.json`, `scenario/trajectory.json`, `scenario/AnchorPlan.json`, and `scenario/validation_report.json` through existing Pydantic schemas;
3. retain `case_report.json`, `interaction_graph.json`, and actor-role metadata as dictionaries;
4. fail with a path-specific `FileNotFoundError` if any required artifact is absent.

- [ ] **Step 4: Run catalog tests**

Expected: nine unique cases are returned and the four-way bundle loads with matching map/scenario IDs.

### Task 3: Implement publication-style frame rendering

**Files:**
- Create: `roadscene_agent/showcase_video/renderer.py`
- Modify: `tests/test_showcase_video.py`

- [ ] **Step 1: Write failing interpolation and frame tests**

Test exact-point and between-point interpolation, actor-role colors, frame dimensions, nonblank road pixels, and that title/metric bands remain outside the map plot rectangle.

```python
def test_interpolate_actor_pose_is_continuous():
    pose = interpolate_actor_pose(actor, 1.05)
    assert actor.trajectory[10].x <= pose.x <= actor.trajectory[11].x
    assert pose.t == pytest.approx(1.05)

def test_render_frame_is_full_hd_and_nonblank(bundle):
    frame = render_frame(bundle, t=2.0, variant=RenderVariant(variant_id="base"))
    assert frame.size == (1920, 1080)
    assert len(frame.getcolors(maxcolors=10_000_000)) > 20
```

- [ ] **Step 2: Run tests and confirm failure**

Expected: renderer imports fail.

- [ ] **Step 3: Implement frame rendering**

Reuse `draw_lane_layer`, `publication_view_points`, `build_transform`, `find_closest_pair_with_time`, and `publication_fonts` from `semantic_trajectory_generation.visualization.plot`.

Render layers in this order:

1. off-white background and complete connected road surface;
2. lane boundaries, centerlines, and direction arrows;
3. faint full actor paths and two-second fading trails;
4. oriented actor rectangles using role colors: ego blue, core risk red, backgrounds gray-green;
5. optional small interaction marker and closest-pair connector near the risk moment;
6. top title band containing terrain and interaction label;
7. bottom compact band containing time, event phase, and only measured metrics.

Use linear interpolation for x, y, v, and curvature, and shortest-angle interpolation for yaw. Actors before `start_time` are hidden; actors after their final point remain at the final pose with reduced alpha.

- [ ] **Step 4: Add deterministic view variants**

Return three variants per case:

```python
RenderVariant(variant_id="balanced", zoom=1.00, time_padding_s=0.6, trail_s=2.0)
RenderVariant(variant_id="close", zoom=1.08, time_padding_s=0.4, trail_s=1.6)
RenderVariant(variant_id="context", zoom=0.94, time_padding_s=0.8, trail_s=2.4)
```

- [ ] **Step 5: Run renderer tests**

Expected: interpolation, dimensions, palette, and nonblank checks pass.

### Task 4: Encode MP4 videos and generate posters

**Files:**
- Create: `roadscene_agent/showcase_video/encoder.py`
- Modify: `tests/test_showcase_video.py`

- [ ] **Step 1: Write a failing encoder smoke test**

Encode twelve 320x180 synthetic frames and assert that the MP4 and poster are nonempty and readable through `imageio.v3.immeta`.

- [ ] **Step 2: Implement encoding**

Use `imageio.get_writer` with:

```python
writer = imageio.get_writer(
    output_path,
    fps=fps,
    codec="libx264",
    quality=8,
    pixelformat="yuv420p",
    ffmpeg_log_level="error",
)
```

Append RGB NumPy arrays, close the writer in `finally`, and save the designated risk-moment frame as a 300 DPI poster PNG.

- [ ] **Step 3: Run encoder tests**

Expected: a valid H.264/yuv420p MP4 and poster are produced.

### Task 5: Implement visual scoring, batch pipeline, and CLI

**Files:**
- Create: `roadscene_agent/showcase_video/scoring.py`
- Create: `roadscene_agent/showcase_video/pipeline.py`
- Create: `roadscene_agent/showcase_video/cli.py`
- Modify: `roadscene_agent/showcase_video/__init__.py`
- Modify: `tests/test_showcase_video.py`

- [ ] **Step 1: Write failing scoring and pipeline tests**

Require scores for road utilization, core actor visibility, interaction separation, trail continuity, and annotation overlap. Test that the higher-scoring variant is selected and that one-case dry run writes a catalog entry without mutating the source case.

- [ ] **Step 2: Implement scoring**

Score representative frames at 20%, 50%, risk moment, and 85% of the timeline. Use deterministic pixel/geometry checks:

- road utilization: drivable-road bounding box occupies 35-82% of the plot region;
- core visibility: ego and risk centers remain inside the plot region for at least 80% of sampled frames;
- interaction separation: risk-moment centers are both visible and not hidden by annotations;
- trail continuity: no consecutive sampled trail segment exceeds three times the actor's median segment length;
- label overlap: title/footer rectangles never intersect the plot rectangle.

- [ ] **Step 3: Implement batch generation**

For each case:

1. load the frozen case bundle;
2. score the three render variants;
3. select the highest score;
4. map its original timeline into a 10-second presentation timeline with short holds at start and risk moment;
5. render 240 frames at 24 fps;
6. encode MP4 and poster;
7. write a `VideoArtifact` entry with `benchmark_passed` or `showcase_demo` status.

- [ ] **Step 4: Implement review assets**

Create a 3x3 poster contact sheet and `review_index.md` containing the video name, terrain, interaction, measured metrics, source case, selected render variant, and relative MP4 link.

- [ ] **Step 5: Implement CLI**

Support:

```powershell
& 'C:\Users\HP\.conda\envs\roadsceneagent\python.exe' -m roadscene_agent.showcase_video.cli `
  --source-root outputs\experiments\full_mock_v15\cases `
  --output-root outputs\github_showcase `
  --cases all
```

Also support `--cases smoke_four_way_left_turn` and `--frames-only` for fast iteration.

- [ ] **Step 6: Run focused tests**

Expected: all showcase-video tests pass.

### Task 6: Generate and visually verify the first nine-video batch

**Files:**
- Create: `outputs/github_showcase/videos/selected/*.mp4`
- Create: `outputs/github_showcase/posters/*.png`
- Create: `outputs/github_showcase/manifests/video_catalog.json`
- Create: `outputs/github_showcase/manifests/selection_report.json`
- Create: `outputs/github_showcase/review/contact_sheet.png`
- Create: `outputs/github_showcase/review/review_index.md`

- [ ] **Step 1: Run a single-case smoke generation**

Generate the four-way case and verify 240 frames, one MP4, one poster, and one manifest record.

- [ ] **Step 2: Inspect the four-way poster and three sampled frames**

Confirm complete road geometry, visible direction arrows, readable labels, correct actor colors, and no annotation occlusion before running all cases.

- [ ] **Step 3: Generate all nine cases**

Run the batch CLI with `--cases all` and keep source benchmark folders unchanged.

- [ ] **Step 4: Perform automated artifact checks**

Require exactly nine selected MP4 files and nine posters, unique terrain coverage, 1920x1080 frame metadata, 9.5-12.5 second durations, nonzero file sizes, and measured metric consistency between catalog and source trajectories.

- [ ] **Step 5: Inspect the contact sheet and sampled video frames**

For every case, inspect start, pre-interaction, risk-moment, and end frames. Reject videos with wrong-way motion, discontinuity, hidden interactions, synchronized-looking background traffic, or illegible labels.

- [ ] **Step 6: Run regression tests**

Run:

```powershell
& 'C:\Users\HP\.conda\envs\roadsceneagent\python.exe' -m pytest tests\test_showcase_video.py tests\test_paper_showcase_publication_horizontal.py -q
```

Expected: all tests pass and the existing four-panel renderer remains unchanged.

- [ ] **Step 7: Present the review package**

Provide the contact sheet and review index first, followed by links to the nine MP4 files. Record the user's rejected case IDs for the second tuning iteration.
