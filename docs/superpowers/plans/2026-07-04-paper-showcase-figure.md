# Paper Showcase Figure Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build one publication-ready four-panel qualitative figure from a single frozen four-way-intersection near-miss scenario, with automatic candidate search, strict safety/legality gates, progressive semantic overlays, and auditable 300 DPI/SVG export.

**Architecture:** Reuse the existing deterministic `PrimitiveCompositionPlan -> compose_primitive_scenario()` path to generate 48 candidate near-miss scenes, reject invalid candidates, rank the survivors, and freeze the winner as a `MasterScenario`. Render all four panels from the same frozen map, actor paths, timing, camera, and hashes; panels differ only in visible layers. Keep this paper-showcase path isolated from authoritative benchmark outputs and from the normal interactive pipeline.

**Tech Stack:** Python 3.11, Pydantic v2, Pillow, existing RoadSceneAgent MapInfo/composer/validation/visualization modules, standard-library JSON/hashlib/base64/XML, pytest.

---

**Version-control note:** `E:\RoadSceneAgent` currently has no `.git` directory. Each task therefore ends with a verification checkpoint rather than a commit. If Git is initialized before execution, commit at each checkpoint using the suggested message.

## Fixed Design Contract

The implementation must preserve these invariants:

1. All four panels use one `MasterScenario`: same map, actors, route bindings, initial states, spatial paths, timed trajectories, interaction semantics, and camera bounds.
2. The four panels are not four independent experiments:
   - `(a)` map and actor roles;
   - `(b)` the same scene plus InteractionGraph/SceneFragment structure;
   - `(c)` the same scene plus primitive paths and anchors;
   - `(d)` the same scene plus timed near-miss evidence and validation.
3. Candidate search happens only before the winner is frozen. Rendering may not regenerate or modify trajectories.
4. Core interaction is a legal non-collision near miss:
   - `collision == false`;
   - `0.8 <= min_distance <= 1.5 m`;
   - `0.8 <= display_ttc <= 1.2 s`;
   - both core routes move forward and begin from different approaches;
   - no lane departure or unexpected background collision.
5. The final caption calls the figure a selected qualitative example. It does not claim random sampling, average performance, human-like realism, or high-fidelity closed-loop simulation.

## File Structure

### New source files

- `roadscene_agent/paper_showcase/__init__.py`: public exports for the showcase workflow.
- `roadscene_agent/paper_showcase/models.py`: search configuration, candidate metrics, gates, scores, frozen manifest, layer configuration, and artifact models.
- `roadscene_agent/paper_showcase/scenario.py`: load the fixed four-way map/retrieval context, generate deterministic candidate parameters, and build the five-actor primitive plan.
- `roadscene_agent/paper_showcase/scoring.py`: synchronous risk metrics, directionality/background hard gates, visual-composition score, and candidate ranking.
- `roadscene_agent/paper_showcase/pipeline.py`: execute candidates, freeze the winner, verify hashes, run bounded refinements, and write reports.
- `roadscene_agent/paper_showcase/renderer.py`: render the four layer-controlled panels from frozen artifacts using one transform and one camera.
- `roadscene_agent/paper_showcase/compose.py`: assemble panels, write the partially editable SVG layout, export 300 DPI PNG/contact sheet, and write bilingual captions.
- `roadscene_agent/paper_showcase/cli.py`: command-line entry point.

### New tests

- `tests/test_paper_showcase.py`: deterministic generation, plan semantics, gates, hashing, rendering layers, composition, and smoke integration.

### Existing files modified only after figure approval

- `docs/paper/roadsceneagent_zh_draft.md`: add the selected qualitative figure and an evidence-bounded interpretation.
- `docs/paper/build_word_draft.py`: no logic change expected; rerun it to rebuild the Word draft.

### Generated outputs

All generated assets go under `outputs/paper_showcase/four_way_near_miss/`; nothing under `outputs/experiments/` is modified.

```text
outputs/paper_showcase/four_way_near_miss/
  candidates/
    candidate_000/
    candidate_047/
  master/
    primitive_composition_plan.json
    primitive_composer_report.json
    AnchorPlan.json
    XYPath.json
    trajectory.json
    validation_report.json
  master_scenario_manifest.json
  showcase_selection_report.json
  showcase_visual_review.json
  candidate_contact_sheet.png
  showcase_panel_a.png
  showcase_panel_b.png
  showcase_panel_c.png
  showcase_panel_d.png
  showcase_figure.svg
  showcase_figure_300dpi.png
  showcase_caption_zh_en.md
```

## Task 1: Add Typed Showcase Models and Canonical Hashing

**Files:**
- Create: `roadscene_agent/paper_showcase/__init__.py`
- Create: `roadscene_agent/paper_showcase/models.py`
- Test: `tests/test_paper_showcase.py`

- [ ] **Step 1: Write failing model and hash tests**

Add these tests to `tests/test_paper_showcase.py`:

```python
from roadscene_agent.paper_showcase.models import (
    CandidateParameters,
    HardGateResult,
    ShowcaseSearchConfig,
    canonical_hash,
)


def test_canonical_hash_ignores_dictionary_key_order() -> None:
    assert canonical_hash({"b": 2, "a": 1}) == canonical_hash({"a": 1, "b": 2})


def test_showcase_defaults_encode_the_approved_near_miss_contract() -> None:
    config = ShowcaseSearchConfig()
    assert config.candidate_count == 48
    assert config.seed == 20260704
    assert config.min_distance_range_m == (0.8, 1.5)
    assert config.display_ttc_range_s == (0.8, 1.2)
    assert config.max_refinement_rounds == 5


def test_failed_hard_gate_keeps_machine_readable_reasons() -> None:
    result = HardGateResult(passed=False, reasons=["collision", "lane_departure"])
    assert result.reasons == ["collision", "lane_departure"]


def test_candidate_parameters_are_json_stable() -> None:
    candidate = CandidateParameters(
        candidate_id="candidate_000",
        ego_speed=6.5,
        risk_speed=8.8,
        arrival_delta=0.3,
        target_min_distance=1.1,
        background_speeds=[3.8, 4.4, 4.9],
        background_route_rotation=1,
    )
    assert candidate.model_dump(mode="json")["arrival_delta"] == 0.3
```

- [ ] **Step 2: Run the tests and confirm the import failure**

Run:

```powershell
& 'C:\Users\HP\.conda\envs\roadsceneagent\python.exe' -m pytest tests/test_paper_showcase.py -v
```

Expected: collection fails with `ModuleNotFoundError: roadscene_agent.paper_showcase`.

- [ ] **Step 3: Implement the typed models and canonical hash**

Create `roadscene_agent/paper_showcase/models.py` with these public types:

```python
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, Field


def canonical_json(value: Any) -> str:
    if isinstance(value, BaseModel):
        value = value.model_dump(mode="json")
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def canonical_hash(value: Any) -> str:
    return hashlib.sha256(canonical_json(value).encode("utf-8")).hexdigest()


class ShowcaseSearchConfig(BaseModel):
    candidate_count: int = Field(default=48, ge=4, le=200)
    seed: int = 20260704
    max_refinement_rounds: int = Field(default=5, ge=0, le=5)
    min_distance_range_m: tuple[float, float] = (0.8, 1.5)
    display_ttc_range_s: tuple[float, float] = (0.8, 1.2)
    arrival_delta_range_s: tuple[float, float] = (0.2, 0.5)
    output_dir: Path = Path("outputs/paper_showcase/four_way_near_miss")


class CandidateParameters(BaseModel):
    candidate_id: str
    ego_speed: float
    risk_speed: float
    arrival_delta: float
    target_min_distance: float
    background_speeds: list[float]
    background_route_rotation: int = Field(default=0, ge=0, le=2)


class CandidateMetrics(BaseModel):
    validation_passed: bool = False
    collision: bool = False
    min_distance_m: float = 999.0
    display_ttc_s: float = 999.0
    closest_time_s: float = 0.0
    arrival_delta_s: float = 0.0
    lane_departure: bool = False
    max_curvature: float = 0.0
    max_lateral_acc: float = 0.0
    core_routes_forward: bool = False
    all_routes_forward: bool = False
    distinct_core_approaches: bool = False
    closest_to_anchor_m: float = 999.0
    max_speed_jump_mps: float = 0.0
    max_position_jump_m: float = 0.0
    background_collision_count: int = 0
    background_maneuver_count: int = 0


class HardGateResult(BaseModel):
    passed: bool
    reasons: list[str] = Field(default_factory=list)


class ScoreBreakdown(BaseModel):
    interaction_quality: float = 0.0
    composition_quality: float = 0.0
    semantic_clarity: float = 0.0
    background_quality: float = 0.0
    total: float = 0.0


class CandidateEvaluation(BaseModel):
    parameters: CandidateParameters
    output_dir: str
    metrics: CandidateMetrics
    gate: HardGateResult
    score: ScoreBreakdown


class MasterScenarioManifest(BaseModel):
    scenario_id: str
    selected_candidate_id: str
    source_map_id: str
    source_map_info_path: str
    seed: int
    actor_ids: list[str]
    core_actor_ids: list[str]
    camera_bounds: tuple[float, float, float, float]
    shared_hashes: dict[str, str]
    selected_metrics: CandidateMetrics
    selected_score: ScoreBreakdown


class ShowcaseLayerConfig(BaseModel):
    panel_id: Literal["a", "b", "c", "d"]
    show_roles: bool = True
    show_interaction_graph: bool = False
    show_scene_fragments: bool = False
    show_spatial_paths: bool = False
    show_anchors: bool = False
    show_timing: bool = False
    show_risk_metrics: bool = False
    show_validation: bool = False


class RenderedPanel(BaseModel):
    panel_id: Literal["a", "b", "c", "d"]
    image_path: Path
    camera_hash: str
    master_hash: str
    visible_layers: list[str]


class ShowcaseArtifacts(BaseModel):
    output_dir: str
    manifest_path: str
    selection_report_path: str
    panel_paths: dict[str, str]
    figure_svg_path: str
    figure_png_path: str
    caption_path: str
```

Create `roadscene_agent/paper_showcase/__init__.py`:

```python
"""Publication showcase generation for RoadSceneAgent."""

from .models import ShowcaseArtifacts, ShowcaseSearchConfig

__all__ = ["ShowcaseArtifacts", "ShowcaseSearchConfig"]
```

- [ ] **Step 4: Run tests and verify the foundation passes**

Run the same pytest command. Expected: 4 tests pass.

- [ ] **Step 5: Verification checkpoint**

Run:

```powershell
rg -n "TODO|TBD|pass$" roadscene_agent/paper_showcase tests/test_paper_showcase.py
```

Expected: no unfinished implementation marker. Suggested commit if Git exists: `feat: add paper showcase models`.

## Task 2: Build the Fixed Five-Actor Scene and Deterministic Candidate Set

**Files:**
- Create: `roadscene_agent/paper_showcase/scenario.py`
- Modify: `tests/test_paper_showcase.py`

- [ ] **Step 1: Write failing tests for deterministic candidates and plan semantics**

```python
from roadscene_agent.paper_showcase.scenario import build_showcase_plan, generate_candidate_parameters


def test_candidate_generation_is_seeded_and_bounded() -> None:
    config = ShowcaseSearchConfig(candidate_count=12, seed=19)
    first = generate_candidate_parameters(config)
    second = generate_candidate_parameters(config)
    assert first == second
    assert len(first) == 12
    assert all(0.2 <= item.arrival_delta <= 0.5 for item in first)
    assert len({item.candidate_id for item in first}) == 12


def test_showcase_plan_uses_one_core_pair_and_three_diverse_background_actors() -> None:
    parameters = generate_candidate_parameters(ShowcaseSearchConfig(candidate_count=4))[0]
    plan = build_showcase_plan(parameters)
    assert plan.scenario_type == "left_turn_vs_straight_near_miss"
    assert plan.interactions[0].collision_expected is False
    assert plan.interactions[0].reference_actor_id == "ego"
    assert plan.interactions[0].risk_actor_id == "npc_attack"
    assert [item.actor_id for item in plan.background_actors] == ["npc_bg_1", "npc_bg_2", "npc_bg_3"]
    assert {item.route_source for item in plan.background_actors} == {
        "route_straight_6",
        "route_right_turn_9",
        "route_left_turn_12",
    }
```

- [ ] **Step 2: Confirm both tests fail**

Run:

```powershell
& 'C:\Users\HP\.conda\envs\roadsceneagent\python.exe' -m pytest tests/test_paper_showcase.py -k "candidate_generation or showcase_plan" -v
```

Expected: import failure for `roadscene_agent.paper_showcase.scenario`.

- [ ] **Step 3: Implement candidate generation and plan construction**

Create `roadscene_agent/paper_showcase/scenario.py`. Use `random.Random(config.seed)` and stratified ranges rather than unseeded randomness:

```python
from __future__ import annotations

import json
import random
from pathlib import Path

from roadscene_agent.llm.schemas import (
    BackgroundActorSpec,
    InteractionSpec,
    PrimitiveActorPlan,
    PrimitiveCompositionPlan,
    PrimitiveStep,
)
from roadscene_agent.paper_showcase.models import CandidateParameters, ShowcaseSearchConfig
from roadscene_agent.road_rag.schemas import MapInfo, RetrievalResult, RetrievalScore, RouteTemplate

BASELINE_CASE = Path("outputs/experiments/full_mock_v15/cases/smoke_four_way_left_turn")
BASELINE_MAP = Path("data/generated_maps/four_way_intersection/generated_four_way_intersection_004/map_info.json")


def generate_candidate_parameters(config: ShowcaseSearchConfig) -> list[CandidateParameters]:
    rng = random.Random(config.seed)
    candidates: list[CandidateParameters] = []
    for index in range(config.candidate_count):
        candidates.append(
            CandidateParameters(
                candidate_id=f"candidate_{index:03d}",
                ego_speed=round(rng.uniform(5.6, 7.8), 2),
                risk_speed=round(rng.uniform(7.2, 10.8), 2),
                arrival_delta=round(rng.uniform(*config.arrival_delta_range_s), 3),
                target_min_distance=round(rng.uniform(*config.min_distance_range_m), 2),
                background_speeds=[round(rng.uniform(3.2, 5.2), 2) for _ in range(3)],
                background_route_rotation=rng.randrange(3),
            )
        )
    return candidates


def build_showcase_plan(parameters: CandidateParameters) -> PrimitiveCompositionPlan:
    ego = PrimitiveActorPlan(
        actor_id="ego",
        role="turning_vehicle",
        route_source="route_left_turn_4",
        target_speed=parameters.ego_speed,
        primitive_sequence=[PrimitiveStep(
            primitive="turn_left",
            phase="turn_through_intersection",
            route_source="route_left_turn_4",
            target="interaction_point",
        )],
    )
    risk = PrimitiveActorPlan(
        actor_id="npc_attack",
        role="straight_conflict_vehicle",
        route_source="route_straight_14",
        target_speed=parameters.risk_speed,
        primitive_sequence=[PrimitiveStep(
            primitive="fast_approach",
            phase="straight_conflict_approach",
            route_source="route_straight_14",
            target="interaction_point",
        )],
    )
    interaction = InteractionSpec(
        interaction_id="core_near_miss",
        interaction_type="left_turn_vs_straight_conflict",
        reference_actor_id="ego",
        risk_actor_id="npc_attack",
        conflict_point_source="retrieval_conflict_point_0",
        arrival_order="risk_actor_after_reference",
        delta_t=parameters.arrival_delta,
        target_ttc=1.0,
        target_min_distance=parameters.target_min_distance,
        collision_expected=False,
    )
    route_sources = ["route_straight_6", "route_right_turn_9", "route_left_turn_12"]
    behaviors = ["route_follow", "turn_right", "turn_left"]
    rotation = parameters.background_route_rotation
    route_sources = route_sources[rotation:] + route_sources[:rotation]
    behaviors = behaviors[rotation:] + behaviors[:rotation]
    backgrounds = [
        BackgroundActorSpec(
            actor_id=f"npc_bg_{index + 1}",
            route_source=route_sources[index],
            behavior=behaviors[index],
            target_speed=parameters.background_speeds[index],
        )
        for index in range(3)
    ]
    return PrimitiveCompositionPlan(
        supported=True,
        scenario_type="left_turn_vs_straight_near_miss",
        road_type="four_way_intersection",
        actors=[ego, risk],
        interactions=[interaction],
        background_actors=backgrounds,
        required_primitives=["turn_left", "fast_approach", "route_follow", "turn_right"],
        reasoning_summary="Fixed five-actor paper showcase with one legal near-miss core interaction.",
    )
```

Add `load_showcase_context()` in the same file. It must load `BASELINE_MAP`, then reconstruct `RetrievalResult` from the first entry in `BASELINE_CASE/map_retrieval_report.json`:

```python
def load_showcase_context() -> tuple[MapInfo, RetrievalResult]:
    map_info = MapInfo.model_validate_json(BASELINE_MAP.read_text(encoding="utf-8"))
    report = json.loads((BASELINE_CASE / "map_retrieval_report.json").read_text(encoding="utf-8"))
    selected = next(item for item in report["results"] if item["map_id"] == map_info.map_id)
    retrieval = RetrievalResult(
        map_info=map_info,
        score=RetrievalScore.model_validate(selected["score"]),
        route_candidates=[RouteTemplate.model_validate(item) for item in selected["routes"]],
        conflict_points=[tuple(point) for point in selected["conflict_points"]],
        reasons=["fixed publication showcase baseline"],
    )
    return map_info, retrieval
```

- [ ] **Step 4: Run tests and inspect the fixed route names**

Run the targeted tests. Expected: pass. Also run:

```powershell
& 'C:\Users\HP\.conda\envs\roadsceneagent\python.exe' -c "from roadscene_agent.paper_showcase.scenario import load_showcase_context; m,r=load_showcase_context(); print(m.map_id, [x.name for x in r.route_candidates])"
```

Expected output includes `generated_four_way_intersection_004`, `route_left_turn_4`, and `route_straight_14`.

- [ ] **Step 5: Verification checkpoint**

Suggested commit if Git exists: `feat: add deterministic showcase scenario factory`.

## Task 3: Implement Near-Miss Metrics, Hard Gates, and Ranking

**Files:**
- Create: `roadscene_agent/paper_showcase/scoring.py`
- Modify: `tests/test_paper_showcase.py`

- [ ] **Step 1: Write failing tests for hard rejection and ranking**

```python
from roadscene_agent.paper_showcase.models import CandidateMetrics
from roadscene_agent.paper_showcase.scoring import evaluate_hard_gate, score_candidate


def valid_showcase_metrics() -> CandidateMetrics:
    return CandidateMetrics(
        validation_passed=True,
        collision=False,
        min_distance_m=1.08,
        display_ttc_s=0.96,
        closest_time_s=5.2,
        arrival_delta_s=0.31,
        lane_departure=False,
        max_curvature=0.14,
        max_lateral_acc=3.9,
        core_routes_forward=True,
        all_routes_forward=True,
        distinct_core_approaches=True,
        closest_to_anchor_m=0.35,
        max_speed_jump_mps=0.4,
        max_position_jump_m=1.2,
        background_collision_count=0,
        background_maneuver_count=3,
    )


def test_hard_gate_accepts_only_legal_non_collision_near_miss() -> None:
    config = ShowcaseSearchConfig()
    assert evaluate_hard_gate(valid_showcase_metrics(), config).passed is True
    collision = valid_showcase_metrics().model_copy(update={"collision": True})
    result = evaluate_hard_gate(collision, config)
    assert result.passed is False
    assert "collision" in result.reasons


def test_centered_near_miss_scores_higher_than_edge_case() -> None:
    centered = score_candidate(valid_showcase_metrics(), label_overlap_count=0, path_margin_px=80.0)
    edge = score_candidate(
        valid_showcase_metrics().model_copy(update={"min_distance_m": 1.49, "display_ttc_s": 1.19}),
        label_overlap_count=3,
        path_margin_px=12.0,
    )
    assert centered.total > edge.total
```

- [ ] **Step 2: Run and confirm the missing-module failure**

Run the two tests with `-k "hard_gate or centered_near_miss"`. Expected: import failure.

- [ ] **Step 3: Implement explicit hard gates and normalized scoring**

Create `roadscene_agent/paper_showcase/scoring.py`:

```python
from __future__ import annotations

from roadscene_agent.paper_showcase.models import (
    CandidateMetrics,
    HardGateResult,
    ScoreBreakdown,
    ShowcaseSearchConfig,
)


def _center_score(value: float, low: float, high: float) -> float:
    center = (low + high) / 2.0
    half = max((high - low) / 2.0, 1e-6)
    return max(0.0, 1.0 - abs(value - center) / half)


def evaluate_hard_gate(metrics: CandidateMetrics, config: ShowcaseSearchConfig) -> HardGateResult:
    reasons: list[str] = []
    if not metrics.validation_passed:
        reasons.append("validation_failed")
    if metrics.collision:
        reasons.append("collision")
    if not config.min_distance_range_m[0] <= metrics.min_distance_m <= config.min_distance_range_m[1]:
        reasons.append("min_distance_out_of_range")
    if not config.display_ttc_range_s[0] <= metrics.display_ttc_s <= config.display_ttc_range_s[1]:
        reasons.append("display_ttc_out_of_range")
    if metrics.lane_departure:
        reasons.append("lane_departure")
    if not metrics.core_routes_forward:
        reasons.append("reverse_or_non_forward_route")
    if not metrics.all_routes_forward:
        reasons.append("background_reverse_or_non_forward_route")
    if not metrics.distinct_core_approaches:
        reasons.append("same_core_approach")
    if metrics.closest_to_anchor_m > 3.0:
        reasons.append("risk_not_at_interaction_anchor")
    if metrics.max_speed_jump_mps > 2.0:
        reasons.append("speed_discontinuity")
    if metrics.max_position_jump_m > 3.0:
        reasons.append("trajectory_jump")
    if metrics.background_collision_count:
        reasons.append("unexpected_background_collision")
    if metrics.background_maneuver_count < 2:
        reasons.append("insufficient_background_diversity")
    return HardGateResult(passed=not reasons, reasons=reasons)


def score_candidate(
    metrics: CandidateMetrics,
    *,
    label_overlap_count: int,
    path_margin_px: float,
) -> ScoreBreakdown:
    interaction = 50.0 * (
        0.55 * _center_score(metrics.min_distance_m, 0.8, 1.5)
        + 0.45 * _center_score(metrics.display_ttc_s, 0.8, 1.2)
    )
    composition = 25.0 * max(0.0, min(1.0, path_margin_px / 60.0))
    semantic = 15.0 if metrics.core_routes_forward and metrics.distinct_core_approaches else 0.0
    background = 10.0 * min(metrics.background_maneuver_count / 3.0, 1.0)
    overlap_penalty = min(label_overlap_count * 2.5, 15.0)
    total = max(0.0, interaction + composition + semantic + background - overlap_penalty)
    return ScoreBreakdown(
        interaction_quality=round(interaction, 3),
        composition_quality=round(composition, 3),
        semantic_clarity=round(semantic, 3),
        background_quality=round(background, 3),
        total=round(total, 3),
    )


def estimate_composition_inputs(xy_path_path: str, map_info_path: str) -> tuple[int, float]:
    xy_path = json.loads(Path(xy_path_path).read_text(encoding="utf-8"))
    map_info = MapInfo.model_validate_json(Path(map_info_path).read_text(encoding="utf-8"))
    starts = [(actor["points"][0]["x"], actor["points"][0]["y"]) for actor in xy_path["actors"]]
    label_overlap_count = sum(
        math.dist(first, second) < 6.0
        for index, first in enumerate(starts)
        for second in starts[index + 1:]
    )
    map_points = [point for lane in map_info.lanes for point in lane.centerline]
    min_x = min(point[0] for point in map_points)
    max_x = max(point[0] for point in map_points)
    min_y = min(point[1] for point in map_points)
    max_y = max(point[1] for point in map_points)
    interaction_x, interaction_y = xy_path["interaction_point"]
    scale = min(1400.0 / max(max_x - min_x, 1.0), 900.0 / max(max_y - min_y, 1.0))
    interaction_margin_px = scale * min(
        interaction_x - min_x,
        max_x - interaction_x,
        interaction_y - min_y,
        max_y - interaction_y,
    )
    return int(label_overlap_count), max(0.0, interaction_margin_px)
```

The same module must also expose these typed extractors for Task 4. Add the imports `json`, `math`, `Path`, `MapInfo`, `TimedTrajectory`, `compute_min_distance`, and `project_point_to_polyline`, then add:

```python
def _actor(trajectory: TimedTrajectory, actor_id: str):
    return next(item for item in trajectory.actors if item.actor_id == actor_id)


def _closest_core_time(trajectory: TimedTrajectory) -> float:
    ego = _actor(trajectory, "ego")
    risk = _actor(trajectory, "npc_attack")
    risk_by_t = {round(point.t, 3): point for point in risk.trajectory}
    pairs = [
        (math.hypot(risk_by_t[round(point.t, 3)].x - point.x, risk_by_t[round(point.t, 3)].y - point.y), point.t)
        for point in ego.trajectory
        if round(point.t, 3) in risk_by_t
    ]
    return min(pairs)[1] if pairs else 0.0


def estimate_display_ttc(
    trajectory: dict,
    reference_actor_id: str = "ego",
    risk_actor_id: str = "npc_attack",
) -> float:
    timed = TimedTrajectory.model_validate(trajectory)
    first = _actor(timed, reference_actor_id)
    second = _actor(timed, risk_actor_id)
    first_by_t = {round(point.t, 3): point for point in first.trajectory}
    second_by_t = {round(point.t, 3): point for point in second.trajectory}
    common = sorted(set(first_by_t) & set(second_by_t))
    if len(common) < 2:
        return 999.0
    closest_t = min(
        common,
        key=lambda t: math.hypot(second_by_t[t].x - first_by_t[t].x, second_by_t[t].y - first_by_t[t].y),
    )
    target_t = closest_t - 1.0
    index = min(range(len(common) - 1), key=lambda item: abs(common[item] - target_t))
    t0, t1 = common[index], common[index + 1]
    dt = t1 - t0
    if dt <= 0.0:
        return 999.0
    p0, p1 = first_by_t[t0], first_by_t[t1]
    q0, q1 = second_by_t[t0], second_by_t[t1]
    rx, ry = q0.x - p0.x, q0.y - p0.y
    vx = (q1.x - q0.x - (p1.x - p0.x)) / dt
    vy = (q1.y - q0.y - (p1.y - p0.y)) / dt
    speed_sq = vx * vx + vy * vy
    if speed_sq <= 1e-9:
        return 999.0
    projected = -(rx * vx + ry * vy) / speed_sq
    return round(projected, 3) if projected > 0.0 else 999.0


def _route_progress_is_forward(actor, route: dict, map_info: MapInfo) -> bool:
    lanes = map_info.lane_by_id()
    polyline: list[tuple[float, float]] = []
    for lane_id in route.get("lane_sequence", []):
        for point in lanes[lane_id].centerline:
            if not polyline or math.dist(polyline[-1], point) > 1e-6:
                polyline.append(point)
    if len(polyline) < 2:
        return False
    progress = [project_point_to_polyline((point.x, point.y), polyline)[0] for point in actor.trajectory]
    return all(current + 0.5 >= previous for previous, current in zip(progress, progress[1:]))


def collect_candidate_metrics(
    *,
    trajectory_path: str,
    xy_path_path: str,
    validation_path: str,
    composer_report_path: str,
    map_info_path: str,
    requested_arrival_delta: float,
) -> CandidateMetrics:
    trajectory_data = json.loads(Path(trajectory_path).read_text(encoding="utf-8"))
    xy_path = json.loads(Path(xy_path_path).read_text(encoding="utf-8"))
    validation = json.loads(Path(validation_path).read_text(encoding="utf-8"))
    composer = json.loads(Path(composer_report_path).read_text(encoding="utf-8"))
    map_info = MapInfo.model_validate_json(Path(map_info_path).read_text(encoding="utf-8"))
    timed = TimedTrajectory.model_validate(trajectory_data)
    bindings = composer.get("route_bindings", {})
    ego = _actor(timed, "ego")
    risk_actor = _actor(timed, "npc_attack")
    backgrounds = [actor for actor in timed.actors if actor.actor_id.startswith("npc_bg_")]
    unexpected_collisions = 0
    for index, first in enumerate(timed.actors):
        for second in timed.actors[index + 1:]:
            if not ({first.actor_id, second.actor_id} & {item.actor_id for item in backgrounds}):
                continue
            distance = compute_min_distance(first, second, timed.dt)
            unexpected_collisions += int(distance is not None and distance < 1.0)
    ego_route = bindings.get("ego", {})
    risk_route = bindings.get("npc_attack", {})
    first_lane = str(ego_route.get("lane_sequence", [""])[0])
    second_lane = str(risk_route.get("lane_sequence", [""])[0])
    first_approach = "_".join(first_lane.split("_")[:2])
    second_approach = "_".join(second_lane.split("_")[:2])
    background_maneuvers = {
        bindings.get(actor.actor_id, {}).get("maneuver", "")
        for actor in backgrounds
    } - {""}
    risk = validation.get("risk", {})
    geometry = validation.get("geometry", {})
    all_forward = all(
        _route_progress_is_forward(actor, bindings.get(actor.actor_id, {}), map_info)
        for actor in timed.actors
    )
    speed_jumps = [
        abs(current.v - previous.v)
        for actor in timed.actors
        for previous, current in zip(actor.trajectory, actor.trajectory[1:])
    ]
    position_jumps = [
        math.hypot(current.x - previous.x, current.y - previous.y)
        for actor in timed.actors
        for previous, current in zip(actor.trajectory, actor.trajectory[1:])
    ]
    closest_time = _closest_core_time(timed)
    ego_closest = min(ego.trajectory, key=lambda point: abs(point.t - closest_time))
    risk_closest = min(risk_actor.trajectory, key=lambda point: abs(point.t - closest_time))
    closest_midpoint = ((ego_closest.x + risk_closest.x) / 2.0, (ego_closest.y + risk_closest.y) / 2.0)
    interaction_anchor = tuple(xy_path["interaction_point"])
    return CandidateMetrics(
        validation_passed=bool(validation.get("passed")),
        collision=bool(risk.get("collision")),
        min_distance_m=float(risk.get("min_distance", 999.0)),
        display_ttc_s=estimate_display_ttc(trajectory_data),
        closest_time_s=round(closest_time, 3),
        arrival_delta_s=requested_arrival_delta,
        lane_departure=not bool(geometry.get("lane_constraint_pass")),
        max_curvature=float(geometry.get("max_curvature", 0.0)),
        max_lateral_acc=float(geometry.get("max_lateral_acc", 0.0)),
        core_routes_forward=(
            _route_progress_is_forward(ego, ego_route, map_info)
            and _route_progress_is_forward(risk_actor, risk_route, map_info)
        ),
        all_routes_forward=all_forward,
        distinct_core_approaches=bool(first_approach and second_approach and first_approach != second_approach),
        closest_to_anchor_m=round(math.dist(closest_midpoint, interaction_anchor), 3),
        max_speed_jump_mps=round(max(speed_jumps, default=0.0), 3),
        max_position_jump_m=round(max(position_jumps, default=0.0), 3),
        background_collision_count=unexpected_collisions,
        background_maneuver_count=len(background_maneuvers),
    )
```

This definition makes `display_ttc` a clearly scoped figure annotation: projected closest-approach time one second before the actual closest frame. Keep the benchmark's existing `actual_min_ttc` untouched and report both values in `showcase_selection_report.json`.

- [ ] **Step 4: Add fixture-level TTC tests**

Add a small synthetic two-actor trajectory fixture where the projected closest approach is exactly `1.0 s`, then assert `estimate_display_ttc(trajectory) == pytest.approx(1.0, abs=0.05)`. Run the full showcase test file and expect all tests to pass.

- [ ] **Step 5: Verification checkpoint**

Suggested commit if Git exists: `feat: add showcase quality gates and scoring`.

## Task 4: Execute Candidates, Freeze the Winner, and Verify Shared Hashes

**Files:**
- Create: `roadscene_agent/paper_showcase/pipeline.py`
- Modify: `tests/test_paper_showcase.py`

- [ ] **Step 1: Write failing tests for winner selection and immutable manifests**

```python
from roadscene_agent.paper_showcase.pipeline import select_best_candidate, verify_master_hashes


def test_select_best_candidate_ignores_high_scoring_failed_gate(tmp_path) -> None:
    good = CandidateEvaluation(
        parameters=generate_candidate_parameters(ShowcaseSearchConfig(candidate_count=4))[0],
        output_dir=str(tmp_path / "good"),
        metrics=valid_showcase_metrics(),
        gate=HardGateResult(passed=True),
        score=ScoreBreakdown(total=82.0),
    )
    bad = good.model_copy(deep=True)
    bad.parameters.candidate_id = "candidate_bad"
    bad.gate = HardGateResult(passed=False, reasons=["collision"])
    bad.score = ScoreBreakdown(total=99.0)
    assert select_best_candidate([bad, good]).parameters.candidate_id == good.parameters.candidate_id


def test_master_hash_verification_detects_mutation(tmp_path) -> None:
    artifact = tmp_path / "XYPath.json"
    artifact.write_text('{"actors": []}', encoding="utf-8")
    hashes = {"XYPath.json": canonical_hash({"actors": []})}
    assert verify_master_hashes(tmp_path, hashes) == []
    artifact.write_text('{"actors": [1]}', encoding="utf-8")
    assert verify_master_hashes(tmp_path, hashes) == ["XYPath.json"]
```

- [ ] **Step 2: Run and verify failure**

Expected: missing `paper_showcase.pipeline`.

- [ ] **Step 3: Implement candidate execution and selection**

Create `roadscene_agent/paper_showcase/pipeline.py`. Import `Counter`, `json`, `shutil`, `Path`, `compose_primitive_scenario`, the showcase models/scoring/scenario helpers, `MapInfo`, and `RetrievalResult`. Add these public functions:

```python
def execute_candidate(
    parameters: CandidateParameters,
    config: ShowcaseSearchConfig,
    map_info: MapInfo,
    retrieval: RetrievalResult,
) -> CandidateEvaluation:
    candidate_dir = config.output_dir / "candidates" / parameters.candidate_id / "scenario"
    try:
        result = compose_primitive_scenario(
            scenario_id=f"paper_showcase_{parameters.candidate_id}",
            output_dir=candidate_dir,
            map_info=map_info,
            retrieval_result=retrieval,
            plan=build_showcase_plan(parameters),
        )
        metrics = collect_candidate_metrics(
            trajectory_path=result.trajectory_path,
            xy_path_path=result.xy_path_path,
            validation_path=result.validation_report_path,
            composer_report_path=result.primitive_composer_report_path,
            map_info_path=str(BASELINE_MAP),
            requested_arrival_delta=parameters.arrival_delta,
        )
        gate = evaluate_hard_gate(metrics, config)
        overlaps, margin = estimate_composition_inputs(result.xy_path_path, str(BASELINE_MAP))
        score = score_candidate(metrics, label_overlap_count=overlaps, path_margin_px=margin)
    except Exception as exc:
        metrics = CandidateMetrics(arrival_delta_s=parameters.arrival_delta)
        gate = HardGateResult(passed=False, reasons=[f"generation_error:{type(exc).__name__}:{exc}"])
        score = ScoreBreakdown()
    return CandidateEvaluation(
        parameters=parameters,
        output_dir=str(candidate_dir),
        metrics=metrics,
        gate=gate,
        score=score,
    )


def select_best_candidate(evaluations: list[CandidateEvaluation]) -> CandidateEvaluation:
    passing = [item for item in evaluations if item.gate.passed]
    if not passing:
        reason_counts = Counter(reason for item in evaluations for reason in item.gate.reasons)
        raise RuntimeError(f"No paper-showcase candidate passed hard gates: {dict(reason_counts)}")
    return max(passing, key=lambda item: item.score.total)


def freeze_master_candidate(
    selected: CandidateEvaluation,
    config: ShowcaseSearchConfig,
    map_info: MapInfo,
) -> MasterScenarioManifest:
    source_dir = Path(selected.output_dir)
    master_dir = config.output_dir / "master"
    if master_dir.exists():
        shutil.rmtree(master_dir)
    master_dir.mkdir(parents=True)
    filenames = [
        "primitive_composition_plan.json",
        "primitive_composer_report.json",
        "primitive_style_report.json",
        "AnchorPlan.json",
        "FrenetPath.json",
        "XYPath.json",
        "interaction_timing_policy.json",
        "trajectory.json",
        "validation_report.json",
    ]
    for filename in filenames:
        shutil.copy2(source_dir / filename, master_dir / filename)
    map_path = master_dir / "map_info.json"
    map_path.write_text(map_info.model_dump_json(indent=2), encoding="utf-8")
    xy_path = json.loads((master_dir / "XYPath.json").read_text(encoding="utf-8"))
    trajectory = json.loads((master_dir / "trajectory.json").read_text(encoding="utf-8"))
    all_points = [point for lane in map_info.lanes for point in lane.centerline]
    all_points.extend(
        (point["x"], point["y"])
        for actor in xy_path["actors"]
        for point in actor["points"]
    )
    min_x = min(point[0] for point in all_points)
    max_x = max(point[0] for point in all_points)
    min_y = min(point[1] for point in all_points)
    max_y = max(point[1] for point in all_points)
    padding = 0.08 * max(max_x - min_x, max_y - min_y)
    hashed_files = ["map_info.json", "primitive_composition_plan.json", "AnchorPlan.json", "XYPath.json", "trajectory.json", "validation_report.json"]
    hashes = {
        filename: canonical_hash(json.loads((master_dir / filename).read_text(encoding="utf-8")))
        for filename in hashed_files
    }
    manifest = MasterScenarioManifest(
        scenario_id=trajectory["scenario_id"],
        selected_candidate_id=selected.parameters.candidate_id,
        source_map_id=map_info.map_id,
        source_map_info_path=str(BASELINE_MAP),
        seed=config.seed,
        actor_ids=[actor["actor_id"] for actor in trajectory["actors"]],
        core_actor_ids=["ego", "npc_attack"],
        camera_bounds=(min_x - padding, min_y - padding, max_x + padding, max_y + padding),
        shared_hashes=hashes,
        selected_metrics=selected.metrics,
        selected_score=selected.score,
    )
    (config.output_dir / "master_scenario_manifest.json").write_text(
        manifest.model_dump_json(indent=2), encoding="utf-8"
    )
    return manifest


def verify_master_hashes(master_dir: Path, expected: dict[str, str]) -> list[str]:
    mismatches: list[str] = []
    for filename, expected_hash in expected.items():
        value = json.loads((master_dir / filename).read_text(encoding="utf-8"))
        if canonical_hash(value) != expected_hash:
            mismatches.append(filename)
    return mismatches


def search_showcase_master(
    config: ShowcaseSearchConfig,
) -> tuple[MasterScenarioManifest, list[CandidateEvaluation]]:
    map_info, retrieval = load_showcase_context()
    config.output_dir.mkdir(parents=True, exist_ok=True)
    evaluations = [
        execute_candidate(parameters, config, map_info, retrieval)
        for parameters in generate_candidate_parameters(config)
    ]
    best = select_best_candidate(evaluations)
    for round_index in range(config.max_refinement_rounds):
        refined = [
            execute_candidate(parameters, config, map_info, retrieval)
            for parameters in refine_parameters(best.parameters, round_index)
        ]
        evaluations.extend(refined)
        passing = [item for item in refined if item.gate.passed]
        if not passing:
            continue
        challenger = max(passing, key=lambda item: item.score.total)
        if challenger.score.total >= best.score.total + 0.5:
            best = challenger
    manifest = freeze_master_candidate(best, config, map_info)
    report = {
        "search_config": config.model_dump(mode="json"),
        "selected_candidate_id": best.parameters.candidate_id,
        "automatic_selected_candidate_id": best.parameters.candidate_id,
        "manual_override": False,
        "manual_override_reason": "",
        "evaluations": [item.model_dump(mode="json") for item in evaluations],
    }
    (config.output_dir / "showcase_selection_report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return manifest, evaluations
```

`execute_candidate()` must:

1. call `build_showcase_plan(parameters)`;
2. call `compose_primitive_scenario()` into `candidates/<candidate_id>/scenario`;
3. preserve the existing deterministic per-actor timing jitter and vary background speeds/route rotation through the plan;
4. collect metrics and hard-gate results;
5. estimate label overlaps/path margins from projected actor extents;
6. return a complete `CandidateEvaluation` even when generation fails, with `gate.passed=False` and a reason beginning `generation_error:`.

`freeze_master_candidate()` must copy only these selected artifacts into `master/`: plan, composer report, style report, anchor plan, Frenet path, XY path, timing policy, trajectory, validation report. It must compute canonical hashes for map info, plan, `AnchorPlan.json`, `XYPath.json`, `trajectory.json`, and `validation_report.json`; derive one camera box from map lanes plus all actor paths; and write `master_scenario_manifest.json`.

- [ ] **Step 4: Implement bounded parameter refinement without changing the scene identity**

Add:

```python
def refine_parameters(best: CandidateParameters, round_index: int) -> list[CandidateParameters]:
    deltas = (-0.08, -0.04, 0.04, 0.08)
    refined: list[CandidateParameters] = []
    for index, delta in enumerate(deltas):
        refined.append(best.model_copy(update={
            "candidate_id": f"refine_{round_index}_{index}",
            "arrival_delta": round(min(0.5, max(0.2, best.arrival_delta + delta)), 3),
            "risk_speed": round(max(6.5, best.risk_speed - delta * 3.0), 2),
        }))
    return refined
```

The top-level search runs the initial candidates, selects the best passing one, and performs at most `max_refinement_rounds`. A refinement replaces the winner only if it passes every hard gate and improves `score.total` by at least `0.5`. It may not change map, route names, actor IDs, or interaction type.

- [ ] **Step 5: Run a four-candidate smoke search**

Run:

```powershell
& 'C:\Users\HP\.conda\envs\roadsceneagent\python.exe' -m pytest tests/test_paper_showcase.py -v
```

Then invoke a Python one-liner using `ShowcaseSearchConfig(candidate_count=4, max_refinement_rounds=0, output_dir=Path("outputs/paper_showcase/_smoke"))`. Expected: either one selected candidate or an explicit hard-gate summary; no uncaught exception from individual candidate generation.

- [ ] **Step 6: Verification checkpoint**

Suggested commit if Git exists: `feat: search and freeze showcase master scenario`.

## Task 5: Render Four Progressive Panels from the Frozen Master

**Files:**
- Create: `roadscene_agent/paper_showcase/renderer.py`
- Modify: `tests/test_paper_showcase.py`

- [ ] **Step 1: Write failing layer and camera-invariance tests**

```python
from roadscene_agent.paper_showcase.renderer import panel_layer_configs, render_showcase_panels


def test_panel_layers_are_strictly_progressive() -> None:
    layers = panel_layer_configs()
    assert layers["a"].show_interaction_graph is False
    assert layers["b"].show_interaction_graph is True
    assert layers["b"].show_spatial_paths is False
    assert layers["c"].show_spatial_paths is True
    assert layers["c"].show_timing is False
    assert layers["d"].show_timing is True
    assert layers["d"].show_validation is True


def test_all_rendered_panels_use_manifest_camera_bounds(master_fixture, tmp_path) -> None:
    result = render_showcase_panels(master_fixture, tmp_path)
    assert set(result) == {"a", "b", "c", "d"}
    assert len({item.camera_hash for item in result.values()}) == 1
    assert all(item.image_path.exists() and item.image_path.stat().st_size > 10_000 for item in result.values())
```

- [ ] **Step 2: Confirm test failure**

Expected: missing renderer module.

- [ ] **Step 3: Implement one shared rendering scene and four layer masks**

Create `roadscene_agent/paper_showcase/renderer.py`. Reuse these functions/constants from `semantic_trajectory_generation.visualization.plot`: `draw_lane_layer`, `actor_color`, `build_transform`, `draw_direction_arrow`, `sample_polyline_with_direction`, and publication colors. Do not modify `plot.py` unless a missing helper is genuinely generic.

Define:

```python
def panel_layer_configs() -> dict[str, ShowcaseLayerConfig]:
    return {
        "a": ShowcaseLayerConfig(panel_id="a", show_roles=True),
        "b": ShowcaseLayerConfig(
            panel_id="b", show_roles=True, show_interaction_graph=True, show_scene_fragments=True,
        ),
        "c": ShowcaseLayerConfig(
            panel_id="c", show_roles=True, show_interaction_graph=True,
            show_scene_fragments=True, show_spatial_paths=True, show_anchors=True,
        ),
        "d": ShowcaseLayerConfig(
            panel_id="d", show_roles=True, show_interaction_graph=True,
            show_scene_fragments=True, show_spatial_paths=True, show_anchors=True,
            show_timing=True, show_risk_metrics=True, show_validation=True,
        ),
    }
```

Each panel uses a 1600x1100 canvas and the exact `manifest.camera_bounds` transform.

Rendering rules:

- `(a)`: road surface, lane boundaries, direction arrows, one oriented vehicle box per actor at initial state, compact role labels, and lightweight `incoming`/`target exit` labels for the two core routes. No full path.
- `(b)`: all `(a)` layers plus a red core edge between ego/risk initial positions, muted green background-fragment group marks, and two small labels: `core dangerous fragment`, `background fragments`.
- `(c)`: all `(b)` layers plus haloed actor paths, path-direction arrows, primitive labels (`turn_left`, `fast_approach`, `route_follow`), and interaction anchor. No time stamps or risk numbers.
- `(d)`: all `(c)` layers plus a fading trajectory tail and vehicle footprints at `t = t_closest - 1.0`, `t_closest`, and `t_closest + 1.0`; earlier/later footprints use lower opacity. Draw the closest-pair segment, `d_min`, highlighted-frame `TTC`, arrival `delta_t`, `collision: false`, and `validation: passed`.

Use oriented rectangles rather than point markers:

```python
def oriented_vehicle_polygon(x: float, y: float, yaw: float, length: float = 4.5, width: float = 1.9):
    corners = [(length/2, width/2), (length/2, -width/2), (-length/2, -width/2), (-length/2, width/2)]
    cos_yaw, sin_yaw = math.cos(yaw), math.sin(yaw)
    return [
        (x + dx * cos_yaw - dy * sin_yaw, y + dx * sin_yaw + dy * cos_yaw)
        for dx, dy in corners
    ]
```

Use the established color mapping: ego blue, risk actor orange-red, backgrounds green/purple/gold. Every colored path receives a white under-stroke. Avoid per-frame actor-ID labels; actor IDs appear only once near the initial footprint and in the legend.

- [ ] **Step 4: Add render metadata and invariance checks**

`master_fixture` is a path to `master_scenario_manifest.json`; `render_showcase_panels(manifest_path, output_dir)` loads frozen artifacts from the sibling `master/` directory. Each panel render returns `RenderedPanel`. The function must call `verify_master_hashes()` before and after rendering and raise `RuntimeError` if any source artifact changed.

- [ ] **Step 5: Run renderer tests and inspect all four PNGs**

Run pytest. Then use the local image viewer on all four outputs. Required visual checks:

- road geometry and lane arrows remain readable;
- actor colors are consistent across panels;
- panels share exact camera framing;
- the core pair is visually dominant without hiding backgrounds;
- labels do not cover the conflict point;
- panel `(d)` communicates near miss without appearing as a collision.

- [ ] **Step 6: Verification checkpoint**

Suggested commit if Git exists: `feat: render progressive paper showcase panels`.

## Task 6: Compose the Publication Figure, SVG, Contact Sheet, and Caption

**Files:**
- Create: `roadscene_agent/paper_showcase/compose.py`
- Modify: `tests/test_paper_showcase.py`

- [ ] **Step 1: Write failing output-format tests**

```python
from PIL import Image
from roadscene_agent.paper_showcase.compose import compose_showcase_figure


def test_composed_showcase_exports_svg_and_300dpi_png(rendered_panel_fixture, tmp_path) -> None:
    manifest, panels, evaluations = rendered_panel_fixture
    artifacts = compose_showcase_figure(panels, manifest, evaluations, tmp_path)
    assert artifacts.figure_svg_path.endswith("showcase_figure.svg")
    assert artifacts.figure_png_path.endswith("showcase_figure_300dpi.png")
    with Image.open(artifacts.figure_png_path) as image:
        assert image.width >= 5000
        assert image.height >= 1300
        assert image.info["dpi"][0] >= 299
    svg = Path(artifacts.figure_svg_path).read_text(encoding="utf-8")
    assert svg.count("<image") == 4
    assert all(label in svg for label in ["(a)", "(b)", "(c)", "(d)"])
```

- [ ] **Step 2: Run and confirm missing composer failure**

Expected: missing `paper_showcase.compose`.

- [ ] **Step 3: Implement horizontal four-panel composition**

Create `roadscene_agent/paper_showcase/compose.py` and expose `compose_showcase_figure(panels: dict[str, RenderedPanel], manifest: MasterScenarioManifest, evaluations: list[CandidateEvaluation], output_dir: Path, layout: str = "horizontal") -> ShowcaseArtifacts`.

- final PNG canvas: `5400 x 1450`, white background, 300 DPI;
- four equal panel slots with 40 px gutters;
- subfigure labels are outside the map drawing at the top-left of each slot;
- panel titles are `Map & roles`, `Interaction structure`, `Primitive paths`, `Timed near-miss`;
- resize with Lanczos without changing aspect ratio;
- SVG is an editable layout wrapper: panel PNGs are base64-embedded raster images, while panel labels, titles, borders, and metric footer remain vector text/shapes;
- contact sheet contains the top eight passing candidate visualizations with candidate ID, score, `d_min`, and TTC.

Also expose `layout="horizontal" | "grid"`, defaulting to `horizontal`. The grid fallback uses a 3600x2400 2x2 canvas while retaining the same per-panel camera and layer content. Task 8 may switch to `grid` only when the paper-scale readability score for the horizontal layout is below 4; the selected layout is recorded in the selection report.

The bilingual caption file must contain this wording, populated with selected values:

```markdown
**中文图注。** 同一四岔路口近失场景的逐层生成结果。(a) 固定地图、车辆初始状态与角色；(b) 在相同场景上加入核心危险交互边与背景场景片段；(c) 加入由运动原语生成的空间路径和交互锚点；(d) 经交互感知时序校准后的近失结果。核心车辆沿合法方向行驶，在不发生碰撞的条件下达到最小距离 {min_distance:.2f} m 和展示时刻 TTC {display_ttc:.2f} s。该图为按照预定义合法性、风险和可读性标准筛选的定性案例，定量结论来自独立的固定基准实验。

**English caption.** Progressive generation of the same near-miss scenario at a four-way intersection. (a) The fixed map, initial actor states, and semantic roles. (b) The core dangerous interaction edge and background scene fragments overlaid on the same scene. (c) Spatial paths and the interaction anchor generated by motion primitives. (d) The temporally calibrated near miss. Both core actors follow legal route directions and reach a minimum distance of {min_distance:.2f} m with a displayed TTC of {display_ttc:.2f} s without collision. This is a selected qualitative example under predefined legality, risk, and readability criteria; quantitative claims are reported using the separate frozen benchmark.
```

- [ ] **Step 4: Run output-format tests**

Expected: SVG contains four panel images and vector labels; PNG is at least 5000x1300 and stores approximately 300 DPI metadata.

- [ ] **Step 5: Verification checkpoint**

Suggested commit if Git exists: `feat: export publication showcase figure`.

## Task 7: Add the One-Command Showcase CLI

**Files:**
- Create: `roadscene_agent/paper_showcase/cli.py`
- Modify: `roadscene_agent/paper_showcase/__init__.py`
- Modify: `tests/test_paper_showcase.py`

- [ ] **Step 1: Write a failing CLI parser test**

```python
from roadscene_agent.paper_showcase.cli import build_parser


def test_showcase_cli_defaults_match_the_design_contract() -> None:
    args = build_parser().parse_args([])
    assert args.candidate_count == 48
    assert args.seed == 20260704
    assert args.max_refinement_rounds == 5
    assert args.output_dir.endswith("four_way_near_miss")
```

- [ ] **Step 2: Implement parser and main**

Create `roadscene_agent/paper_showcase/cli.py` with `argparse`. The control flow is fixed:

```python
from __future__ import annotations

import argparse
import json
from pathlib import Path

from roadscene_agent.paper_showcase.compose import compose_showcase_figure
from roadscene_agent.paper_showcase.models import ShowcaseSearchConfig
from roadscene_agent.paper_showcase.pipeline import search_showcase_master
from roadscene_agent.paper_showcase.renderer import render_showcase_panels


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Generate the RoadSceneAgent publication showcase figure.")
    parser.add_argument("--candidate-count", type=int, default=48)
    parser.add_argument("--seed", type=int, default=20260704)
    parser.add_argument("--max-refinement-rounds", type=int, default=5)
    parser.add_argument("--output-dir", default="outputs/paper_showcase/four_way_near_miss")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    config = ShowcaseSearchConfig(
        candidate_count=args.candidate_count,
        seed=args.seed,
        max_refinement_rounds=args.max_refinement_rounds,
        output_dir=Path(args.output_dir),
    )
    try:
        manifest, evaluations = search_showcase_master(config)
        manifest_path = config.output_dir / "master_scenario_manifest.json"
        panels = render_showcase_panels(manifest_path, config.output_dir)
        artifacts = compose_showcase_figure(panels, manifest, evaluations, config.output_dir)
        summary = {
            "status": "ok",
            "selected_candidate_id": manifest.selected_candidate_id,
            "score": manifest.selected_score.total,
            "min_distance_m": manifest.selected_metrics.min_distance_m,
            "display_ttc_s": manifest.selected_metrics.display_ttc_s,
            "collision": manifest.selected_metrics.collision,
            "figure": artifacts.figure_png_path,
        }
        print(json.dumps(summary, ensure_ascii=False, indent=2))
        return 0
    except Exception as exc:
        print(json.dumps({"status": "failed", "error": f"{type(exc).__name__}: {exc}"}, ensure_ascii=False, indent=2))
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
```

Supported command:

```powershell
& 'C:\Users\HP\.conda\envs\roadsceneagent\python.exe' -m roadscene_agent.paper_showcase.cli `
  --candidate-count 48 `
  --seed 20260704 `
  --max-refinement-rounds 5 `
  --output-dir outputs/paper_showcase/four_way_near_miss
```

`main()` must print only a concise JSON summary containing selected candidate, gate status, score, min distance, display TTC, collision flag, and final figure path. It returns exit code `0` only if the final manifest passes all hard gates and all expected artifacts exist; otherwise it returns `1` and preserves reports for diagnosis.

- [ ] **Step 3: Run the CLI test and smoke command**

First run pytest. Then run the CLI with `--candidate-count 4 --max-refinement-rounds 0 --output-dir outputs/paper_showcase/_cli_smoke`.

Expected: deterministic JSON summary or an explicit no-passing-candidate report, never a silent partial success.

- [ ] **Step 4: Verification checkpoint**

Suggested commit if Git exists: `feat: add paper showcase CLI`.

## Task 8: Run the Full Search and Perform Bounded Visual Iteration

**Files:**
- Generate: `outputs/paper_showcase/four_way_near_miss/*`
- Create through pipeline: `outputs/paper_showcase/four_way_near_miss/showcase_visual_review.json`

- [ ] **Step 1: Run the full deterministic search**

Use the Task 7 command with 48 candidates and 5 refinement rounds. Expected:

- at least one candidate passes every hard gate;
- `showcase_selection_report.json` lists all attempted candidates and rejection reasons;
- selected candidate has `collision=false`, `d_min` in `[0.8,1.5]`, and display TTC in `[0.8,1.2]`;
- `master_scenario_manifest.json` contains hashes for all frozen artifacts.

- [ ] **Step 2: Inspect the top-eight candidate contact sheet**

Open `candidate_contact_sheet.png` with the image viewer. Select the automatic winner unless another hard-gate-passing candidate is clearly better on all of these dimensions:

| Criterion | Score 1 | Score 5 |
|---|---|---|
| Core interaction clarity | core pair is ambiguous | near miss is instantly readable |
| Progressive narrative | panels look unrelated | each panel adds exactly one conceptual layer |
| Route legality readability | direction is hard to infer | lane arrows and vehicle headings make legality obvious |
| Visual hierarchy | backgrounds dominate | ego/risk pair dominates, backgrounds add context |
| Label cleanliness | severe overlaps | no meaningful overlap or clipping |
| Paper-scale readability | illegible when reduced | readable at double-column width |

Any manual override must be recorded in `showcase_selection_report.json` with both automatic and selected candidate IDs plus a one-sentence reason. The replacement must pass all hard gates.

- [ ] **Step 3: Record the Codex visual audit**

Write `showcase_visual_review.json` with integer scores 1–5 for the six criteria, mean score, panel-specific notes, reviewer type `codex_assisted_internal_review`, and `approved`. Copy the same review summary into `showcase_selection_report.json["visual_review"]` so the selection report remains the single audit trail required by the design specification.

Approval requires:

- every criterion >= 4;
- mean >= 4.5;
- no clipped label;
- no path/vehicle color inconsistency;
- no visual implication of collision when `collision=false`.

- [ ] **Step 4: Iterate only presentation or bounded timing parameters**

If the audit fails, make one controlled revision per round:

1. label placement/font size;
2. path width/opacity/legend density;
3. camera padding;
4. background time offsets;
5. core arrival delta/risk speed through `refine_parameters()`.

After each round, rerun all hard gates and hash-freeze a new winner. Stop after passing or after 5 rounds. Never directly edit XY points, vehicle positions, collision flags, or reported metrics.

- [ ] **Step 5: Final visual verification**

Open `showcase_figure_300dpi.png` at full resolution and at approximately double-column display width. Confirm the figure remains readable in both views.

## Task 9: Integrate the Approved Figure into the Paper Draft

**Files:**
- Modify: `docs/paper/roadsceneagent_zh_draft.md`
- Run: `docs/paper/build_word_draft.py`

- [ ] **Step 1: Add the figure to the qualitative-results section**

Insert the final PNG into the section that explains the progressive trajectory-generation chain. Use the Chinese caption from `showcase_caption_zh_en.md` and add one paragraph explaining:

- the same scene is used in all panels;
- selection optimizes qualitative readability under fixed legality/risk constraints;
- the figure is illustrative, while numerical claims still come from `full_mock_v15` and other authoritative experiment outputs.

- [ ] **Step 2: Check evidence wording**

Search the paper for and remove any implication that this selected image is random, statistically representative, human-like, or a high-fidelity closed-loop result:

```powershell
rg -n "随机代表|平均效果|human-like|高保真|闭环真实性|完全真实" docs/paper/roadsceneagent_zh_draft.md
```

Expected: no unsupported showcase claim.

- [ ] **Step 3: Rebuild and render-check the Word draft**

Run:

```powershell
& 'C:\Users\HP\.conda\envs\roadsceneagent\python.exe' docs/paper/build_word_draft.py
```

Then use the document rendering workflow to inspect the page containing the figure. Required checks: no crop, caption stays with figure, panel labels are readable, and the figure fits the intended page width.

- [ ] **Step 4: Verification checkpoint**

Suggested commit if Git exists: `docs: add progressive showcase figure to paper draft`.

## Task 10: Final Regression and Evidence Audit

**Files:**
- Verify all source, test, output, and paper files above.

- [ ] **Step 1: Run focused tests**

```powershell
& 'C:\Users\HP\.conda\envs\roadsceneagent\python.exe' -m pytest tests/test_paper_showcase.py -v
```

Expected: all showcase tests pass.

- [ ] **Step 2: Run relevant existing tests**

```powershell
& 'C:\Users\HP\.conda\envs\roadsceneagent\python.exe' -m pytest tests/test_semantic_trajectory_generation.py tests/test_validation_benchmark.py -q
```

Expected: existing trajectory, visualization, and benchmark tests pass unchanged.

- [ ] **Step 3: Run the full suite**

```powershell
& 'C:\Users\HP\.conda\envs\roadsceneagent\python.exe' -m pytest -q
```

Expected: zero failures.

- [ ] **Step 4: Verify immutable artifacts and required outputs**

Run a script that loads `master_scenario_manifest.json`, calls `verify_master_hashes()`, verifies every required output exists and is nonempty, and opens both PNGs with Pillow. Expected: empty mismatch list and valid image dimensions/DPI.

- [ ] **Step 5: Audit the scientific boundary**

Confirm:

- showcase output is outside authoritative benchmark directories;
- the report logs every rejected candidate;
- manual override, if any, is disclosed;
- final metrics are read from frozen trajectory/validation artifacts rather than typed into the caption;
- all four panels have the same `master_hash` and `camera_hash`;
- no panel-specific trajectory regeneration exists;
- the paper calls it a selected qualitative example.

- [ ] **Step 6: Final checkpoint**

If Git exists: `git status --short`, inspect the diff, and commit with `feat: add auditable paper showcase workflow`. Without Git, save the pytest logs and final CLI JSON summary alongside `showcase_selection_report.json`.

## Completion Criteria

The feature is complete only when all of the following are true:

1. The full search produces at least one hard-gate-passing legal near miss.
2. `collision=false`, `d_min` is 0.8–1.5 m, and display TTC is 0.8–1.2 s.
3. Core actors enter from different approaches and move in legal lane directions.
4. Three background actors use at least two maneuver classes and create no unexpected collision.
5. All four panels share source hashes and camera hash.
6. Panel progression matches `(a)` roles, `(b)` interaction structure, `(c)` primitive paths, `(d)` timed risk.
7. The internal visual audit has no score below 4 and mean score at least 4.5.
8. SVG, 300 DPI PNG, contact sheet, selection report, manifest, visual review, and bilingual caption all exist.
9. Existing tests and the full test suite pass.
10. The paper draft accurately labels the image as a selected qualitative example and keeps quantitative evidence separate.
