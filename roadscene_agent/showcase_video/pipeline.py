"""Batch orchestration helpers for showcase videos."""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path

from PIL import Image, ImageDraw, ImageOps

from roadscene_agent.semantic_trajectory_generation.visualization.plot import find_closest_pair_with_time

from .catalog import ShowcaseCaseBundle, load_case_bundle
from .derivation import OutcomeName, derive_outcome
from .encoder import encode_video
from .models import OutcomeVariant, RenderVariant, ShowcaseCaseSpec, VideoArtifact
from .renderer import default_render_variants, render_frame
from .scoring import score_variant, select_best_variant


def _linspace(start: float, end: float, count: int, *, endpoint: bool = True) -> list[float]:
    if count <= 0:
        return []
    if count == 1:
        return [end if endpoint else start]
    denominator = count - 1 if endpoint else count
    return [start + (end - start) * index / denominator for index in range(count)]


def presentation_times(bundle: ShowcaseCaseBundle, frame_count: int) -> tuple[list[float], int]:
    if frame_count < 12:
        raise ValueError("presentation timeline requires at least 12 frames")
    all_points = [point for actor in bundle.timed.actors for point in actor.trajectory]
    global_start = min(point.t for point in all_points)
    global_end = max(point.t for point in all_points)
    closest = find_closest_pair_with_time(bundle.timed)
    risk_time = closest.t if closest is not None else (global_start + global_end) / 2.0
    source_start = max(global_start, risk_time - 4.0)
    source_end = min(global_end, risk_time + 4.0)
    interaction_type = str(bundle.timed.risk_metrics.get("timing_policy", {}).get("interaction_type", ""))
    if interaction_type == "merge_conflict":
        risk_actor = next((actor for actor in bundle.timed.actors if actor.actor_id == "npc_attack"), None)
        if risk_actor is not None:
            source_start = risk_actor.trajectory[0].t
            source_end = min(global_end, risk_time + 2.0)
    if source_end - source_start < 2.0:
        source_start, source_end = global_start, global_end

    hold_start = max(2, round(frame_count * 0.05))
    hold_risk = max(3, round(frame_count * 0.10))
    hold_end = max(2, round(frame_count * 0.05))
    moving = frame_count - hold_start - hold_risk - hold_end
    pre_count = max(1, round(moving * 0.55))
    post_count = moving - pre_count
    times = [source_start] * hold_start
    times.extend(_linspace(source_start, risk_time, pre_count, endpoint=False))
    risk_index = len(times)
    times.extend([risk_time] * hold_risk)
    times.extend(_linspace(risk_time, source_end, post_count, endpoint=True))
    times.extend([source_end] * hold_end)
    return times[:frame_count], risk_index


def outcome_presentation_times(
    variant: OutcomeVariant,
    frame_count: int,
    fps: int,
) -> tuple[list[float], int]:
    if frame_count < 12:
        raise ValueError("outcome presentation timeline requires at least 12 frames")
    all_points = [point for actor in variant.timed.actors for point in actor.trajectory]
    global_start = min(point.t for point in all_points)
    global_end = max(point.t for point in all_points)
    event_time = variant.event_time
    source_start = max(global_start, event_time - 4.0)

    if variant.outcome == "collision":
        hold_start = max(2, round(frame_count * 0.05))
        hold_contact = max(1, round(0.4 * fps))
        moving = frame_count - hold_start - hold_contact
        times = [source_start] * hold_start
        times.extend(_linspace(source_start, event_time, moving, endpoint=False))
        event_index = len(times)
        times.extend([event_time] * hold_contact)
        return times, event_index

    source_end = min(global_end, event_time + 3.0)
    hold_start = max(2, round(frame_count * 0.05))
    hold_end = max(2, round(frame_count * 0.05))
    moving = frame_count - hold_start - hold_end
    times = [source_start] * hold_start
    times.extend(_linspace(source_start, source_end, moving, endpoint=True))
    times.extend([source_end] * hold_end)
    event_index = min(range(len(times)), key=lambda index: abs(times[index] - event_time))
    return times, event_index


def _measured_metrics(bundle: ShowcaseCaseBundle) -> dict[str, object]:
    risk = bundle.timed.risk_metrics
    return {
        key: risk.get(key)
        for key in ("target_ttc", "actual_min_ttc", "target_min_distance", "min_distance", "collision")
        if key in risk
    }


def generate_case_assets(
    spec: ShowcaseCaseSpec,
    output_root: str | Path,
    *,
    frame_count: int | None = None,
    variants: list[RenderVariant] | None = None,
    encode: bool = True,
) -> tuple[VideoArtifact, dict[str, object]]:
    root = Path(output_root)
    bundle = load_case_bundle(spec)
    render_variants = variants or default_render_variants()
    scores = [score_variant(bundle, variant) for variant in render_variants]
    selected_score = select_best_variant(scores)
    selected_variant = next(variant for variant in render_variants if variant.variant_id == selected_score.variant_id)
    total_frames = frame_count or round(spec.duration_s * spec.fps)
    times, risk_index = presentation_times(bundle, total_frames)

    candidate_dir = root / "videos" / "candidates" / spec.terrain
    candidate_dir.mkdir(parents=True, exist_ok=True)
    risk_time = times[risk_index]
    for variant in render_variants:
        preview = render_frame(bundle, risk_time, variant)
        preview.save(candidate_dir / f"{variant.variant_id}.png", dpi=(300, 300), optimize=True)

    video_path = root / "videos" / "selected" / f"{spec.terrain}.mp4"
    poster_path = root / "posters" / f"{spec.terrain}.png"
    if encode:
        frames = (render_frame(bundle, source_t, selected_variant) for source_t in times)
        encode_video(frames, video_path, fps=spec.fps, poster_path=poster_path, poster_index=risk_index)
    else:
        poster_path.parent.mkdir(parents=True, exist_ok=True)
        render_frame(bundle, risk_time, selected_variant).save(poster_path, dpi=(300, 300), optimize=True)

    status = "benchmark_passed" if bundle.validation.passed else "showcase_demo"
    artifact = VideoArtifact(
        case_id=spec.case_id,
        terrain=spec.terrain,
        source_case=spec.case_id,
        status=status,
        video_path=video_path.relative_to(root).as_posix() if encode else "",
        poster_path=poster_path.relative_to(root).as_posix(),
        duration_s=total_frames / spec.fps,
        fps=spec.fps,
        measured_metrics=_measured_metrics(bundle),
        tuning_parameters=selected_variant.model_dump(mode="json"),
        validation_summary={
            "passed": bundle.validation.passed,
            "directionality_valid": bundle.case_report.get("metrics", {}).get("directionality_valid"),
            "source_status": bundle.case_report.get("status"),
        },
    )
    selection = {
        "case_id": spec.case_id,
        "terrain": spec.terrain,
        "selected_variant": selected_variant.variant_id,
        "risk_frame_index": risk_index,
        "risk_source_time": risk_time,
        "variant_scores": [score.model_dump(mode="json") for score in scores],
    }
    return artifact, selection


def generate_outcome_case_assets(
    spec: ShowcaseCaseSpec,
    outcome_name: OutcomeName,
    output_root: str | Path,
    *,
    frame_count: int | None = None,
    variants: list[RenderVariant] | None = None,
    encode: bool = True,
) -> tuple[VideoArtifact, dict[str, object]]:
    root = Path(output_root)
    bundle = load_case_bundle(spec)
    outcome = derive_outcome(bundle, outcome_name)
    derived_bundle = replace(bundle, timed=outcome.timed)
    render_variants = variants or default_render_variants()
    scores = [score_variant(derived_bundle, variant) for variant in render_variants]
    selected_score = select_best_variant(scores)
    selected_variant = next(variant for variant in render_variants if variant.variant_id == selected_score.variant_id)
    total_frames = frame_count or round(spec.duration_s * spec.fps)
    times, event_index = outcome_presentation_times(outcome, total_frames, spec.fps)

    candidate_dir = root / "videos" / "candidates" / outcome_name / spec.terrain
    candidate_dir.mkdir(parents=True, exist_ok=True)
    for variant in render_variants:
        preview = render_frame(bundle, outcome.event_time, variant, outcome=outcome)
        preview.save(candidate_dir / f"{variant.variant_id}.png", dpi=(300, 300), optimize=True)

    video_path = root / "videos" / outcome_name / f"{spec.terrain}.mp4"
    poster_path = root / "posters" / outcome_name / f"{spec.terrain}.png"
    if encode:
        frames = (render_frame(bundle, source_t, selected_variant, outcome=outcome) for source_t in times)
        encode_video(frames, video_path, fps=spec.fps, poster_path=poster_path, poster_index=event_index)
    else:
        poster_path.parent.mkdir(parents=True, exist_ok=True)
        render_frame(bundle, outcome.event_time, selected_variant, outcome=outcome).save(
            poster_path,
            dpi=(300, 300),
            optimize=True,
        )

    measured_metrics = {
        "collision": outcome.first_contact,
        "event_time": round(outcome.event_time, 6),
        "min_distance": round(outcome.center_distance_m, 6),
        "obb_clearance": round(outcome.obb_clearance_m, 6),
    }
    artifact = VideoArtifact(
        case_id=f"{spec.case_id}_{outcome_name}",
        terrain=spec.terrain,
        source_case=spec.case_id,
        status="showcase_demo",
        video_path=video_path.relative_to(root).as_posix() if encode else "",
        poster_path=poster_path.relative_to(root).as_posix(),
        duration_s=total_frames / spec.fps,
        fps=spec.fps,
        measured_metrics=measured_metrics,
        tuning_parameters={**selected_variant.model_dump(mode="json"), **outcome.tuning_parameters},
        validation_summary={
            "outcome": outcome_name,
            "source_validation_passed": bundle.validation.passed,
            "first_contact": outcome.first_contact,
        },
    )
    selection = {
        "case_id": spec.case_id,
        "terrain": spec.terrain,
        "map_id": bundle.map_info.map_id,
        "outcome": outcome_name,
        "selected_variant": selected_variant.variant_id,
        "event_frame_index": event_index,
        "event_source_time": outcome.event_time,
        "measured_metrics": measured_metrics,
        "tuning_parameters": outcome.tuning_parameters,
        "variant_scores": [score.model_dump(mode="json") for score in scores],
    }
    return artifact, selection


def write_json(path: str | Path, value: object) -> Path:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")
    return target


def write_review_assets(
    output_root: str | Path,
    artifacts: list[VideoArtifact],
    *,
    contact_sheet_name: str = "contact_sheet.png",
    review_index_name: str = "review_index.md",
    review_title: str = "RoadSceneAgent Showcase Video Review",
) -> tuple[Path, Path]:
    root = Path(output_root)
    review_dir = root / "review"
    review_dir.mkdir(parents=True, exist_ok=True)
    sheet = Image.new("RGB", (1920, 1080), (248, 249, 250))
    for index, artifact in enumerate(artifacts):
        poster = Image.open(root / artifact.poster_path).convert("RGB")
        tile = ImageOps.fit(poster, (640, 360), method=Image.Resampling.LANCZOS)
        tile_draw = ImageDraw.Draw(tile)
        tile_draw.rectangle((0, 0, 640, 34), fill=(255, 255, 255), outline=(210, 215, 220))
        tile_draw.text((12, 9), f"{index + 1}. {artifact.terrain.replace('_', ' ')}", fill=(25, 31, 37))
        sheet.paste(tile, ((index % 3) * 640, (index // 3) * 360))
    contact_sheet = review_dir / contact_sheet_name
    sheet.save(contact_sheet, dpi=(300, 300), optimize=True)

    lines = [f"# {review_title}", ""]
    for index, artifact in enumerate(artifacts, 1):
        metrics = ", ".join(f"{key}={value}" for key, value in artifact.measured_metrics.items())
        lines.extend(
            [
                f"## {index}. {artifact.terrain.replace('_', ' ').title()}",
                "",
                f"- Case: `{artifact.case_id}`",
                f"- Status: `{artifact.status}`",
                f"- Video: [`{artifact.video_path}`](../{artifact.video_path})" if artifact.video_path else "- Video: frames only",
                f"- Poster: [`{artifact.poster_path}`](../{artifact.poster_path})",
                f"- Metrics: {metrics or 'semantic event only'}",
                "",
            ]
        )
    review_index = review_dir / review_index_name
    review_index.write_text("\n".join(lines), encoding="utf-8")
    return contact_sheet, review_index


def generate_showcase_batch(
    specs: list[ShowcaseCaseSpec],
    output_root: str | Path,
    *,
    frames_only: bool = False,
) -> tuple[list[VideoArtifact], list[dict[str, object]]]:
    root = Path(output_root)
    artifacts: list[VideoArtifact] = []
    selections: list[dict[str, object]] = []
    for spec in specs:
        print(f"[showcase] rendering {spec.case_id}", flush=True)
        artifact, selection = generate_case_assets(spec, root, encode=not frames_only)
        artifacts.append(artifact)
        selections.append(selection)
    write_json(root / "manifests" / "video_catalog.json", [item.model_dump(mode="json") for item in artifacts])
    write_json(root / "manifests" / "selection_report.json", selections)
    write_review_assets(root, artifacts)
    return artifacts, selections


def generate_dual_showcase_batch(
    specs: list[ShowcaseCaseSpec],
    output_root: str | Path,
    *,
    outcomes: list[OutcomeName],
    frames_only: bool = False,
) -> tuple[list[VideoArtifact], list[dict[str, object]]]:
    root = Path(output_root)
    artifacts: list[VideoArtifact] = []
    selections: list[dict[str, object]] = []
    for outcome_name in outcomes:
        outcome_artifacts: list[VideoArtifact] = []
        outcome_selections: list[dict[str, object]] = []
        for spec in specs:
            print(f"[showcase:{outcome_name}] rendering {spec.case_id}", flush=True)
            artifact, selection = generate_outcome_case_assets(
                spec,
                outcome_name,
                root,
                encode=not frames_only,
            )
            artifacts.append(artifact)
            selections.append(selection)
            outcome_artifacts.append(artifact)
            outcome_selections.append(selection)
        write_json(root / "manifests" / f"{outcome_name}_selection_report.json", outcome_selections)
        write_review_assets(
            root,
            outcome_artifacts,
            contact_sheet_name=f"{outcome_name}_contact_sheet.png",
            review_index_name=f"{outcome_name}_review_index.md",
            review_title=f"RoadSceneAgent {outcome_name.replace('_', ' ').title()} Video Review",
        )
    write_json(root / "manifests" / "video_catalog.json", [item.model_dump(mode="json") for item in artifacts])
    lines = ["# RoadSceneAgent Dual Showcase Review", ""]
    for outcome_name in outcomes:
        lines.append(f"- [{outcome_name.replace('_', ' ').title()} review]({outcome_name}_review_index.md)")
    (root / "review" / "review_index.md").write_text("\n".join(lines), encoding="utf-8")
    from .verification import verify_dual_assets

    verify_dual_assets(
        root,
        expected_terrains={spec.terrain for spec in specs},
        outcomes=list(outcomes),
        require_video=not frames_only,
    )
    return artifacts, selections
