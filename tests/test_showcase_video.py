from __future__ import annotations

import pytest
from PIL import Image

import roadscene_agent.showcase_video.renderer as renderer_module
from roadscene_agent.showcase_video.catalog import default_showcase_cases, load_case_bundle
from roadscene_agent.showcase_video.cli import build_parser, select_specs
from roadscene_agent.showcase_video.derivation import derive_outcome
from roadscene_agent.showcase_video.encoder import encode_video
from roadscene_agent.showcase_video.models import (
    RenderVariant,
    ShowcaseCaseSpec,
    VideoArtifact,
    validate_unique_cases,
)
from roadscene_agent.showcase_video.renderer import (
    frame_layout,
    interpolate_actor_pose,
    render_frame,
    role_color,
)
from roadscene_agent.showcase_video.pipeline import (
    generate_case_assets,
    generate_dual_showcase_batch,
    generate_outcome_case_assets,
    outcome_presentation_times,
    presentation_times,
    write_review_assets,
)
from roadscene_agent.showcase_video.scoring import VariantScore, score_variant, select_best_variant
from roadscene_agent.showcase_video.verification import verify_dual_assets


def test_showcase_video_models_enforce_publication_defaults() -> None:
    spec = ShowcaseCaseSpec(
        case_id="smoke_four_way_left_turn",
        terrain="four_way_intersection",
        interaction_label="Left-turn near-miss",
    )

    assert spec.canvas_size == (1920, 1080)
    assert spec.duration_s == 10.0
    assert spec.fps == 24


def test_validate_unique_cases_rejects_duplicate_terrain() -> None:
    first = ShowcaseCaseSpec(case_id="case_a", terrain="curve_road", interaction_label="A")
    second = ShowcaseCaseSpec(case_id="case_b", terrain="curve_road", interaction_label="B")

    with pytest.raises(ValueError, match="duplicate terrain"):
        validate_unique_cases([first, second])


def test_video_artifact_serializes_paths_as_strings() -> None:
    artifact = VideoArtifact(
        case_id="case_a",
        terrain="curve_road",
        source_case="case_a",
        status="benchmark_passed",
        video_path="outputs/video.mp4",
        poster_path="outputs/poster.png",
        duration_s=10.0,
        fps=24,
    )
    variant = RenderVariant(variant_id="balanced")

    assert artifact.model_dump(mode="json")["video_path"] == "outputs/video.mp4"
    assert variant.trail_s == 2.0


def test_default_showcase_catalog_covers_nine_unique_terrains() -> None:
    specs = default_showcase_cases()

    assert len(specs) == 9
    assert {spec.terrain for spec in specs} == {
        "multi_lane_straight",
        "freeway_mainline",
        "freeway_ramp",
        "four_way_intersection",
        "t_intersection",
        "curve_road",
        "roundabout",
        "y_intersection_120",
        "y_intersection_asymmetric",
    }


def test_load_case_bundle_reads_authoritative_four_way_case() -> None:
    spec = next(item for item in default_showcase_cases() if item.terrain == "four_way_intersection")
    bundle = load_case_bundle(spec)

    assert bundle.map_info.road_type == "four_way_intersection"
    assert bundle.xy_path.scenario_id == spec.case_id
    assert bundle.timed.scenario_id == spec.case_id
    assert bundle.validation.passed is True
    assert bundle.case_report["status"] == "passed"


def test_interpolate_actor_pose_is_continuous() -> None:
    spec = next(item for item in default_showcase_cases() if item.terrain == "four_way_intersection")
    actor = load_case_bundle(spec).timed.actors[0]
    first = actor.trajectory[10]
    second = actor.trajectory[11]
    target_t = (first.t + second.t) / 2.0

    pose = interpolate_actor_pose(actor, target_t)

    assert pose is not None
    assert pose.t == pytest.approx(target_t)
    assert pose.x == pytest.approx((first.x + second.x) / 2.0)
    assert pose.y == pytest.approx((first.y + second.y) / 2.0)


def test_interpolate_actor_pose_keeps_actor_visible_before_motion_start() -> None:
    spec = next(item for item in default_showcase_cases() if item.terrain == "freeway_mainline")
    actor = next(
        item for item in load_case_bundle(spec).timed.actors if item.actor_id == "npc_attack"
    )

    pose = interpolate_actor_pose(actor, actor.trajectory[0].t - 1.0)

    assert pose is not None
    assert pose.x == pytest.approx(actor.trajectory[0].x)
    assert pose.y == pytest.approx(actor.trajectory[0].y)


def test_render_frame_is_full_hd_and_nonblank() -> None:
    spec = next(item for item in default_showcase_cases() if item.terrain == "four_way_intersection")
    bundle = load_case_bundle(spec)
    frame = render_frame(bundle, t=2.0, variant=RenderVariant(variant_id="balanced"))
    layout = frame_layout(spec.canvas_size)

    assert frame.size == (1920, 1080)
    assert len(frame.getcolors(maxcolors=10_000_000) or []) > 20
    assert layout.title_rect[3] < layout.plot_rect[1]
    assert layout.footer_rect[1] > layout.plot_rect[3]


def test_render_frame_accepts_derived_outcome() -> None:
    spec = next(item for item in default_showcase_cases() if item.terrain == "four_way_intersection")
    bundle = load_case_bundle(spec)
    outcome = derive_outcome(bundle, "near_miss")

    frame = render_frame(
        bundle,
        t=outcome.event_time,
        variant=RenderVariant(variant_id="balanced"),
        outcome=outcome,
    )

    assert frame.size == (1920, 1080)
    assert len(frame.getcolors(maxcolors=10_000_000) or []) > 20


def test_showcase_renderer_disables_lane_centerlines(monkeypatch) -> None:
    spec = next(item for item in default_showcase_cases() if item.terrain == "four_way_intersection")
    bundle = load_case_bundle(spec)
    captured: dict[str, object] = {}

    def capture_lane_layer(*_args, **kwargs) -> None:
        captured.update(kwargs)

    monkeypatch.setattr(renderer_module, "draw_lane_layer", capture_lane_layer)

    render_frame(bundle, t=2.0, variant=RenderVariant(variant_id="balanced"))

    assert captured["show_centerlines"] is False


def test_showcase_renderer_does_not_draw_interaction_point_marker(monkeypatch) -> None:
    spec = next(item for item in default_showcase_cases() if item.terrain == "four_way_intersection")
    bundle = load_case_bundle(spec)

    def reject_star(*_args, **_kwargs) -> None:
        raise AssertionError("showcase video must not draw an interaction-point marker")

    monkeypatch.setattr(renderer_module, "_draw_star", reject_star)

    render_frame(bundle, t=2.0, variant=RenderVariant(variant_id="balanced"))


def test_role_colors_match_publication_palette() -> None:
    assert role_color("ego", "ego") == (0, 114, 178)
    assert role_color("npc_attack", "risk_actor") == (202, 57, 45)
    assert role_color("npc_bg_1", "background_actor") == (83, 143, 109)


def test_encode_video_writes_h264_mp4_and_poster(tmp_path) -> None:
    frames = []
    for index in range(12):
        frame = Image.new("RGB", (320, 180), (248, 249, 250))
        frame.putpixel((20 + index, 40), (0, 114, 178))
        frames.append(frame)
    video_path = tmp_path / "smoke.mp4"
    poster_path = tmp_path / "poster.png"

    result = encode_video(frames, video_path, fps=6, poster_path=poster_path, poster_index=6)

    assert result.frame_count == 12
    assert video_path.stat().st_size > 1_000
    assert Image.open(poster_path).size == (320, 180)


def test_presentation_times_focus_on_risk_and_are_monotonic() -> None:
    spec = next(item for item in default_showcase_cases() if item.terrain == "four_way_intersection")
    bundle = load_case_bundle(spec)

    times, risk_index = presentation_times(bundle, frame_count=48)

    assert len(times) == 48
    assert times == sorted(times)
    assert 0 < risk_index < len(times) - 1
    assert times.count(times[risk_index]) >= 3


def test_merge_presentation_starts_when_ramp_actor_appears() -> None:
    spec = next(item for item in default_showcase_cases() if item.terrain == "freeway_ramp")
    bundle = load_case_bundle(spec)
    risk_actor = next(actor for actor in bundle.timed.actors if actor.actor_id == "npc_attack")

    times, _risk_index = presentation_times(bundle, frame_count=48)

    assert times[0] == pytest.approx(risk_actor.trajectory[0].t)


def test_collision_timeline_stops_at_first_contact() -> None:
    spec = next(item for item in default_showcase_cases() if item.terrain == "four_way_intersection")
    outcome = derive_outcome(load_case_bundle(spec), "collision")

    times, event_index = outcome_presentation_times(outcome, frame_count=48, fps=12)

    assert max(times) == pytest.approx(outcome.event_time)
    assert times[event_index] == pytest.approx(outcome.event_time)
    assert times[-5:] == pytest.approx([outcome.event_time] * 5)


def test_near_miss_timeline_continues_after_risk_event() -> None:
    spec = next(item for item in default_showcase_cases() if item.terrain == "four_way_intersection")
    outcome = derive_outcome(load_case_bundle(spec), "near_miss")

    times, event_index = outcome_presentation_times(outcome, frame_count=48, fps=12)

    assert times == sorted(times)
    assert times[event_index] == pytest.approx(outcome.event_time, abs=0.15)
    assert times[-1] - outcome.event_time >= 2.0


def test_variant_scoring_returns_bounded_components() -> None:
    spec = next(item for item in default_showcase_cases() if item.terrain == "four_way_intersection")
    bundle = load_case_bundle(spec)
    score = score_variant(bundle, RenderVariant(variant_id="balanced"))

    assert 0.0 <= score.total <= 1.0
    assert set(score.components) == {
        "road_utilization",
        "core_visibility",
        "interaction_visibility",
        "trail_continuity",
        "annotation_clearance",
    }


def test_select_best_variant_uses_total_score() -> None:
    low = VariantScore(variant_id="context", total=0.4, components={})
    high = VariantScore(variant_id="balanced", total=0.8, components={})

    assert select_best_variant([low, high]).variant_id == "balanced"


def test_generate_case_assets_writes_traceable_video_and_poster(tmp_path) -> None:
    source = next(item for item in default_showcase_cases() if item.terrain == "four_way_intersection")
    spec = source.model_copy(update={"canvas_size": (640, 360), "fps": 6, "duration_s": 2.0})

    artifact, selection = generate_case_assets(spec, tmp_path, frame_count=12)

    assert artifact.case_id == spec.case_id
    assert artifact.status == "benchmark_passed"
    assert (tmp_path / artifact.video_path).stat().st_size > 1_000
    assert Image.open(tmp_path / artifact.poster_path).size == (640, 360)
    assert selection["selected_variant"] in {"balanced", "close", "context"}
    assert len(selection["variant_scores"]) == 3


def test_generate_outcome_case_assets_uses_separate_output_tree(tmp_path) -> None:
    source = next(item for item in default_showcase_cases() if item.terrain == "four_way_intersection")
    spec = source.model_copy(update={"canvas_size": (640, 360), "fps": 6, "duration_s": 2.0})

    artifact, selection = generate_outcome_case_assets(
        spec,
        "collision",
        tmp_path,
        frame_count=12,
    )

    assert artifact.status == "showcase_demo"
    assert artifact.video_path == "videos/collision/four_way_intersection.mp4"
    assert artifact.poster_path == "posters/collision/four_way_intersection.png"
    assert (tmp_path / artifact.video_path).stat().st_size > 1_000
    assert selection["outcome"] == "collision"


def test_generate_dual_batch_writes_separate_manifests_and_review_sheets(tmp_path) -> None:
    source = next(item for item in default_showcase_cases() if item.terrain == "four_way_intersection")
    spec = source.model_copy(update={"canvas_size": (640, 360), "fps": 6, "duration_s": 2.0})

    artifacts, selections = generate_dual_showcase_batch(
        [spec],
        tmp_path,
        outcomes=["collision", "near_miss"],
        frames_only=True,
    )

    assert len(artifacts) == 2
    assert {item.validation_summary["outcome"] for item in artifacts} == {"collision", "near_miss"}
    assert len(selections) == 2
    assert (tmp_path / "manifests" / "video_catalog.json").exists()
    assert (tmp_path / "manifests" / "collision_selection_report.json").exists()
    assert (tmp_path / "manifests" / "near_miss_selection_report.json").exists()
    assert (tmp_path / "review" / "collision_contact_sheet.png").exists()
    assert (tmp_path / "review" / "near_miss_contact_sheet.png").exists()
    assert (tmp_path / "manifests" / "verification_report.json").exists()

    report = verify_dual_assets(
        tmp_path,
        expected_terrains={"four_way_intersection"},
        outcomes=["collision", "near_miss"],
        require_video=False,
    )
    assert report["passed"] is True


def test_select_specs_supports_all_and_single_case() -> None:
    specs = default_showcase_cases()

    assert len(select_specs(specs, ["all"])) == 9
    selected = select_specs(specs, ["smoke_ramp_merge"])
    assert [item.case_id for item in selected] == ["smoke_ramp_merge"]


def test_cli_accepts_dual_outcomes() -> None:
    args = build_parser().parse_args(["--outcomes", "collision", "near_miss"])

    assert args.outcomes == ["collision", "near_miss"]


def test_write_review_assets_creates_contact_sheet_and_index(tmp_path) -> None:
    artifacts = []
    for index, spec in enumerate(default_showcase_cases()):
        poster = tmp_path / "posters" / f"{spec.terrain}.png"
        poster.parent.mkdir(parents=True, exist_ok=True)
        Image.new("RGB", (640, 360), (240 - index, 245, 248)).save(poster)
        artifacts.append(
            VideoArtifact(
                case_id=spec.case_id,
                terrain=spec.terrain,
                source_case=spec.case_id,
                status="benchmark_passed",
                video_path=f"videos/selected/{spec.terrain}.mp4",
                poster_path=f"posters/{spec.terrain}.png",
                duration_s=10.0,
                fps=24,
            )
        )

    contact_sheet, review_index = write_review_assets(tmp_path, artifacts)

    assert Image.open(contact_sheet).size == (1920, 1080)
    assert "smoke_ramp_merge" in review_index.read_text(encoding="utf-8")
