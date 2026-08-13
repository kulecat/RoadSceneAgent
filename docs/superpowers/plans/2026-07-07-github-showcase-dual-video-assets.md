# GitHub Showcase Dual Video Assets Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Generate nine collision-stop videos and nine continuing near-miss videos without lane centerlines or interaction-point markers, including a continuously moving roundabout interaction.

**Architecture:** Keep source benchmark artifacts immutable and construct derived `TimedTrajectory` instances in a showcase-only variant layer. A pure OBB geometry module classifies first contact and clearance, a deterministic candidate search selects time shifts, and the renderer consumes an explicit outcome/timeline without changing the main scenario pipeline.

**Tech Stack:** Python 3.11, Pydantic 2, Pillow, imageio/imageio-ffmpeg, pytest, existing RoadSceneAgent schemas and BEV rendering helpers.

---

The workspace has no `.git` directory, so commit steps are replaced by test checkpoints and no source history operation is attempted.

### Task 1: Add Showcase-Only Road-Layer Controls

**Files:**
- Modify: `roadscene_agent/semantic_trajectory_generation/visualization/plot.py`
- Modify: `roadscene_agent/showcase_video/renderer.py`
- Test: `tests/test_showcase_video.py`

- [ ] **Step 1: Write failing tests for centerline and point-marker suppression**

Add a `monkeypatch` test that replaces `renderer.draw_lane_layer`, renders one frame, and asserts that the call contains `show_centerlines=False`. Add a source-level assertion that `render_frame` no longer calls `_draw_star`.

```python
def test_showcase_renderer_disables_centerlines(monkeypatch) -> None:
    captured = {}
    monkeypatch.setattr(renderer_module, "draw_lane_layer", lambda *a, **kw: captured.update(kw))
    bundle = load_case_bundle(default_showcase_cases()[0])
    render_frame(bundle, 2.0, RenderVariant(variant_id="balanced"))
    assert captured["show_centerlines"] is False
```

- [ ] **Step 2: Run the focused tests and verify failure**

Run:

```powershell
& 'C:\Users\HP\.conda\envs\roadsceneagent\python.exe' -m pytest tests/test_showcase_video.py -k "centerlines or point_marker" -q
```

Expected: failure because `draw_lane_layer` has no `show_centerlines` parameter and the star is still rendered.

- [ ] **Step 3: Add a backward-compatible lane-layer flag**

Extend the shared function without changing its default behavior:

```python
def draw_lane_layer(..., show_centerlines: bool = True) -> None:
    ...
    if show_centerlines:
        draw.line([transform(point) for point in path.centerline], fill=LANE_CENTERLINE, width=centerline_width)
```

Call it from `render_frame` with `show_centerlines=False` and remove the `_draw_star` call. Keep boundaries, road surfaces, and direction arrows enabled.

- [ ] **Step 4: Run focused and visualization regression tests**

Run:

```powershell
& 'C:\Users\HP\.conda\envs\roadsceneagent\python.exe' -m pytest tests/test_showcase_video.py tests/test_visualization.py -q
```

Expected: all tests pass and production visualization retains centerlines by default.

### Task 2: Implement OBB Contact and Clearance Geometry

**Files:**
- Create: `roadscene_agent/showcase_video/geometry.py`
- Test: `tests/test_showcase_video_geometry.py`

- [ ] **Step 1: Write failing SAT and clearance tests**

Cover separated, touching, overlapping, rotated, and crossing rectangles. Define touching as collision.

```python
def test_touching_oriented_boxes_are_contact() -> None:
    first = vehicle_corners(Pose2D(0.0, 0.0, 0.0), length=4.6, width=2.0)
    second = vehicle_corners(Pose2D(4.6, 0.0, 0.0), length=4.6, width=2.0)
    assert polygons_intersect(first, second)
    assert polygon_clearance(first, second) == pytest.approx(0.0)
```

- [ ] **Step 2: Run tests and verify imports fail**

Run:

```powershell
& 'C:\Users\HP\.conda\envs\roadsceneagent\python.exe' -m pytest tests/test_showcase_video_geometry.py -q
```

Expected: module import failure.

- [ ] **Step 3: Implement pure geometry helpers**

Create immutable `Pose2D`, `ContactSample`, and these functions:

```python
def vehicle_corners(pose: Pose2D, length: float = 4.6, width: float = 2.0) -> list[tuple[float, float]]: ...
def polygons_intersect(first: list[Point], second: list[Point], eps: float = 1e-9) -> bool: ...
def polygon_clearance(first: list[Point], second: list[Point]) -> float: ...
def sample_core_contact(timed: TimedTrajectory, sample_dt: float = 0.02) -> list[ContactSample]: ...
def first_contact(samples: list[ContactSample]) -> ContactSample | None: ...
def closest_clearance(samples: list[ContactSample]) -> ContactSample | None: ...
```

Use separating-axis projections for intersection and point-to-segment distance for non-intersecting clearance. Sample only times where both `ego` and `npc_attack` are defined.

- [ ] **Step 4: Run geometry tests**

Run the geometry test module; expected: all pass.

### Task 3: Derive Collision and Near-Miss Timelines

**Files:**
- Create: `roadscene_agent/showcase_video/derivation.py`
- Modify: `roadscene_agent/showcase_video/models.py`
- Test: `tests/test_showcase_video_derivation.py`

- [ ] **Step 1: Add failing tests for both outcomes**

Use the four-way source bundle. Assert the collision derivative has a first OBB contact and the near-miss derivative has no OBB contact, positive clearance, and at least two seconds of core motion after closest approach when route duration permits.

```python
collision = derive_outcome(bundle, "collision")
near_miss = derive_outcome(bundle, "near_miss")
assert first_contact(sample_core_contact(collision.timed)) is not None
assert first_contact(sample_core_contact(near_miss.timed)) is None
assert closest_clearance(sample_core_contact(near_miss.timed)).clearance_m > 0.0
```

- [ ] **Step 2: Run tests and verify missing API failure**

Run the new test module; expected: import failure.

- [ ] **Step 3: Add typed derivative models**

Add:

```python
class OutcomeVariant(BaseModel):
    outcome: Literal["collision", "near_miss"]
    timed: TimedTrajectory
    event_time: float
    center_distance_m: float
    obb_clearance_m: float
    first_contact: bool
    tuning_parameters: dict[str, object] = Field(default_factory=dict)
```

- [ ] **Step 4: Implement deterministic time-shift search**

Implement actor-shift cloning without changing source objects:

```python
def shift_actor_time(timed: TimedTrajectory, actor_id: str, delta_s: float) -> TimedTrajectory: ...
def derive_outcome(bundle: ShowcaseCaseBundle, outcome: OutcomeName) -> OutcomeVariant: ...
```

Search `npc_attack` offsets from `-4.0` to `4.0` seconds in `0.05` second increments. Collision candidates require contact and at least `1.0 s` of overlapping visible pre-event motion. Near-miss candidates require no contact, OBB clearance in `0.20-1.20 m`, and maximum available post-event motion. If time shifting cannot produce the target, apply a smooth normal-direction offset with peak magnitude no greater than `0.60 m`, tapering to zero outside a two-second event window.

- [ ] **Step 5: Recompute derived metrics**

Write `risk_metrics` values from the selected samples, including `collision`, `min_distance`, `obb_clearance`, `event_time`, and `showcase_outcome`. Preserve source metrics under `source_risk_metrics`.

- [ ] **Step 6: Run derivation and original showcase tests**

Expected: all pass without mutating the source JSON files.

### Task 4: Replace the Roundabout Core Pair with Continuous Legal Routes

**Files:**
- Modify: `roadscene_agent/showcase_video/catalog.py`
- Modify: `roadscene_agent/showcase_video/derivation.py`
- Test: `tests/test_showcase_video_derivation.py`

- [ ] **Step 1: Write the failing roundabout continuity test**

Load `full_roundabout_background` and compose core paths from its legal arm-3 entry and exit movements. Assert both actors exist from the first presentation time, each moves continuously for at least two seconds before the event, and neither has a step larger than three times its median step.

- [ ] **Step 2: Add roundabout showcase source metadata**

Add a catalog override:

```python
ROUNDABOUT_DERIVATION = {
    "case_id": "full_roundabout_background",
    "ego_source_actor": "npc_bg_8",
    "risk_source_actor": "npc_bg_7",
}
```

These routes are `approach_3_to_r10_0 -> ring_10_0` and `ring_9_0 -> r10_to_approach_3_0`.

- [ ] **Step 3: Compose and resample roundabout timed actors**

Relabel the two selected XY paths as `ego` and `npc_attack`, resample them at `0.1 s` with monotonic arc-length progress, and search start-time/speed combinations for collision and near-miss outcomes. Keep other long, noninterfering routes as background actors with staggered starts.

- [ ] **Step 4: Run roundabout tests and render keyframes**

Generate first, pre-event, event, and post-event PNGs. Expected: both core actors are visible from the opening frame, no actor pops in near the event, and the intended entry/exit interaction is readable.

### Task 5: Add Outcome-Aware Rendering and Timelines

**Files:**
- Modify: `roadscene_agent/showcase_video/renderer.py`
- Modify: `roadscene_agent/showcase_video/pipeline.py`
- Test: `tests/test_showcase_video.py`

- [ ] **Step 1: Write failing timeline tests**

Collision timeline assertions: final source times are identical for the last hold frames and equal first-contact time. Near-miss assertions: times remain monotonic and advance at least two source seconds after event where available.

- [ ] **Step 2: Implement `outcome_presentation_times`**

```python
def outcome_presentation_times(variant: OutcomeVariant, frame_count: int, fps: int) -> tuple[list[float], int]: ...
```

For collision, allocate the final `round(0.4 * fps)` frames to the first-contact time. For near miss, do not hold at the event; continue to `min(global_end, event_time + 3.0)`.

- [ ] **Step 3: Render derived data and truthful compact labels**

Pass `OutcomeVariant` to `render_frame`. Do not draw an event point. The footer may show `d_min`, OBB gap, time, and `collision true/false`. Remove terminology that names a collision or interaction point.

- [ ] **Step 4: Run rendering tests**

Expected: nonblank frames, correct no-centerline call, no star, collision freeze, and near-miss continuation.

### Task 6: Generate, Review, and Verify the 18 Assets

**Files:**
- Modify: `roadscene_agent/showcase_video/cli.py`
- Modify: `roadscene_agent/showcase_video/pipeline.py`
- Create: `roadscene_agent/showcase_video/verification.py`
- Test: `tests/test_showcase_video.py`

- [ ] **Step 1: Add CLI and manifest tests**

Add `--outcomes collision near_miss` and assert output paths follow the approved directory layout. Assert every manifest entry includes source case, map ID, outcome, event time, center distance, OBB clearance, tuning parameters, and status `showcase_demo`.

- [ ] **Step 2: Implement dual batch generation**

Generate candidates, selected MP4s, posters, two contact sheets, and review index under `outputs/github_showcase_dual/`. Do not overwrite `outputs/github_showcase/`.

- [ ] **Step 3: Implement verification report**

Verify file count, MP4 decoding, dimensions, FPS, outcome semantics, timeline behavior, actor visibility, roundabout continuity, and metric equality. Write `outputs/github_showcase_dual/manifests/verification_report.json`.

- [ ] **Step 4: Run unit and full regression tests**

Run:

```powershell
& 'C:\Users\HP\.conda\envs\roadsceneagent\python.exe' -m pytest tests/test_showcase_video.py tests/test_showcase_video_geometry.py tests/test_showcase_video_derivation.py -q
& 'C:\Users\HP\.conda\envs\roadsceneagent\python.exe' -m pytest -q
```

Expected: all focused and repository tests pass.

- [ ] **Step 5: Generate the full batch**

Run:

```powershell
& 'C:\Users\HP\.conda\envs\roadsceneagent\python.exe' -m roadscene_agent.showcase_video.cli --output-root outputs/github_showcase_dual --outcomes collision near_miss
```

Expected: 18 selected MP4s, 18 posters, candidate previews, two contact sheets, manifests, and a passing verification report.

- [ ] **Step 6: Perform visual QA**

Inspect both contact sheets and the opening/event/final frames of all videos. Regenerate only rejected terrain/outcome pairs. Confirm the roundabout pair approaches continuously and that collision videos end at first contact rather than passing through.
