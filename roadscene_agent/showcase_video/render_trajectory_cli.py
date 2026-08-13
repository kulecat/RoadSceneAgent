"""Render one generated trajectory folder into a publication-style MP4 video."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any

from roadscene_agent.road_rag.schemas import MapInfo
from roadscene_agent.semantic_trajectory_generation.schemas import AnchorPlan, TimedTrajectory, ValidationReport, XYPath
from roadscene_agent.showcase_video.catalog import ShowcaseCaseBundle
from roadscene_agent.showcase_video.encoder import encode_video
from roadscene_agent.showcase_video.geometry import closest_clearance, first_contact, sample_core_contact
from roadscene_agent.showcase_video.models import RenderVariant, ShowcaseCaseSpec
from roadscene_agent.showcase_video.pipeline import presentation_times
from roadscene_agent.showcase_video.renderer import render_frame


REPO_ROOT = Path(__file__).resolve().parents[2]


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Render a generated RoadSceneAgent trajectory.json as MP4.")
    parser.add_argument("trajectory", nargs="?", default=None, help="Path to scenario/trajectory.json.")
    parser.add_argument("--output", default=None, help="Output MP4 path. Defaults beside trajectory.json.")
    parser.add_argument("--poster", default=None, help="Poster PNG path. Defaults beside the output MP4.")
    parser.add_argument("--duration-s", type=float, default=10.0, help="Presentation video duration in seconds.")
    parser.add_argument("--fps", type=int, default=24, help="Video frames per second.")
    parser.add_argument("--zoom", type=float, default=1.0, help="Rendering zoom. Use 1.05 for closer view.")
    parser.add_argument(
        "--stop-on-collision",
        action="store_true",
        help="If risk_metrics.collision=true, stop the presentation immediately after the collision moment.",
    )
    parser.add_argument("--no-open-video", action="store_true", help="Do not open the generated MP4 after rendering.")
    return parser


def main() -> int:
    args = build_parser().parse_args()
    trajectory_path = _resolve_trajectory_arg(args.trajectory)
    if trajectory_path is None:
        return 2

    try:
        bundle = _load_bundle(trajectory_path, duration_s=args.duration_s, fps=args.fps)
        output_path = _resolve_output_path(args.output, trajectory_path)
        poster_path = _resolve_poster_path(args.poster, output_path)
        artifact = render_trajectory_video(
            bundle,
            output_path,
            poster_path,
            duration_s=args.duration_s,
            fps=args.fps,
            zoom=args.zoom,
            stop_on_collision=args.stop_on_collision,
        )
    except Exception as exc:  # noqa: BLE001 - CLI should print a readable failure for demo use.
        print(f"[render-video] failed: {exc}", file=sys.stderr)
        return 1

    print("[render-video] video:", artifact["video_path"])
    print("[render-video] poster:", artifact["poster_path"])
    print("[render-video] report:", artifact["report_path"])
    if not args.no_open_video:
        _open_file(Path(str(artifact["video_path"])))
    return 0


def render_trajectory_video(
    bundle: ShowcaseCaseBundle,
    output_path: str | Path,
    poster_path: str | Path,
    *,
    duration_s: float = 10.0,
    fps: int = 24,
    zoom: float = 1.0,
    stop_on_collision: bool = False,
) -> dict[str, object]:
    frame_count = max(12, round(duration_s * fps))
    variant = RenderVariant(variant_id="trajectory_demo", zoom=zoom, time_padding_s=0.6, trail_s=2.0)
    times, risk_index, collision_stop_applied = _presentation_times_for_render(
        bundle,
        frame_count,
        fps,
        stop_on_collision=stop_on_collision,
    )
    frames = (render_frame(bundle, source_t, variant) for source_t in times)
    encoded = encode_video(frames, output_path, fps=fps, poster_path=poster_path, poster_index=risk_index)
    report = {
        "scenario_id": bundle.timed.scenario_id,
        "scenario_type": bundle.timed.scenario_type,
        "map_id": bundle.map_info.map_id,
        "road_type": bundle.map_info.road_type,
        "video_path": str(encoded.video_path),
        "poster_path": str(encoded.poster_path),
        "frame_count": encoded.frame_count,
        "fps": encoded.fps,
        "duration_s": round(encoded.frame_count / encoded.fps, 3),
        "risk_frame_index": risk_index,
        "risk_source_time": times[risk_index],
        "timeline_end_source_time": times[-1],
        "stop_on_collision": stop_on_collision,
        "collision_stop_applied": collision_stop_applied,
        "risk_metrics": bundle.timed.risk_metrics,
    }
    report_path = Path(output_path).with_suffix(".render_report.json")
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    return {
        "video_path": str(encoded.video_path),
        "poster_path": str(encoded.poster_path),
        "report_path": str(report_path),
    }


def _presentation_times_for_render(
    bundle: ShowcaseCaseBundle,
    frame_count: int,
    fps: int,
    *,
    stop_on_collision: bool,
) -> tuple[list[float], int, bool]:
    if not stop_on_collision or not _has_collision_metric(bundle.timed):
        times, risk_index = presentation_times(bundle, frame_count)
        return times, risk_index, False

    event_time = _collision_event_time(bundle.timed)
    if event_time is None:
        times, risk_index = presentation_times(bundle, frame_count)
        return times, risk_index, False

    all_points = [point for actor in bundle.timed.actors for point in actor.trajectory]
    global_start = min(point.t for point in all_points)
    source_start = max(global_start, event_time - 4.0)
    hold_start = max(2, round(frame_count * 0.05))
    hold_contact = max(1, round(0.45 * fps))
    moving = max(1, frame_count - hold_start - hold_contact)
    times = [source_start] * hold_start
    times.extend(_linspace(source_start, event_time, moving, endpoint=False))
    event_index = min(len(times), frame_count - 1)
    times.extend([event_time] * hold_contact)
    if len(times) < frame_count:
        times.extend([event_time] * (frame_count - len(times)))
    return times[:frame_count], event_index, True


def _has_collision_metric(timed: TimedTrajectory) -> bool:
    value = timed.risk_metrics.get("collision")
    if isinstance(value, bool):
        return value
    return str(value).strip().lower() in {"true", "1", "yes"}


def _collision_event_time(timed: TimedTrajectory) -> float | None:
    samples = sample_core_contact(timed, sample_dt=0.02)
    sample = first_contact(samples) or closest_clearance(samples)
    return None if sample is None else sample.t


def _linspace(start: float, end: float, count: int, *, endpoint: bool = True) -> list[float]:
    if count <= 0:
        return []
    if count == 1:
        return [end if endpoint else start]
    denominator = count - 1 if endpoint else count
    return [start + (end - start) * index / denominator for index in range(count)]


def _resolve_trajectory_arg(value: str | None) -> Path | None:
    raw = value
    if not raw:
        raw = input("请输入 trajectory.json 文件路径: ").strip()
    raw = raw.strip().strip('"').strip("'")
    if not raw:
        print("[render-video] 未输入 trajectory.json 路径。", file=sys.stderr)
        return None
    path = Path(raw)
    if not path.is_absolute():
        path = REPO_ROOT / path
    path = path.resolve()
    if not path.exists():
        print(f"[render-video] trajectory.json 不存在: {path}", file=sys.stderr)
        return None
    if path.name.lower() != "trajectory.json":
        print(f"[render-video] 请输入 trajectory.json 文件，而不是: {path.name}", file=sys.stderr)
        return None
    return path


def _resolve_output_path(value: str | None, trajectory_path: Path) -> Path:
    if value:
        output = Path(value.strip().strip('"').strip("'"))
        if not output.is_absolute():
            output = REPO_ROOT / output
        return output.resolve()
    return trajectory_path.with_name("showcase_video.mp4")


def _resolve_poster_path(value: str | None, output_path: Path) -> Path:
    if value:
        poster = Path(value.strip().strip('"').strip("'"))
        if not poster.is_absolute():
            poster = REPO_ROOT / poster
        return poster.resolve()
    return output_path.with_suffix(".png")


def _load_bundle(trajectory_path: Path, *, duration_s: float, fps: int) -> ShowcaseCaseBundle:
    scenario_dir = trajectory_path.parent
    run_dir = scenario_dir.parent if scenario_dir.name.lower() == "scenario" else scenario_dir
    timed = TimedTrajectory.model_validate_json(trajectory_path.read_text(encoding="utf-8"))
    xy_path = _model(scenario_dir / "XYPath.json", XYPath)
    anchor_plan = _model(scenario_dir / "AnchorPlan.json", AnchorPlan)
    validation = _optional_validation(scenario_dir / "validation_report.json", timed)
    pipeline_report = _optional_json(run_dir / "pipeline_report.json")
    map_info = _load_map_info(timed.map_id, pipeline_report)
    spec = ShowcaseCaseSpec(
        case_id=timed.scenario_id,
        terrain=map_info.road_type,
        interaction_label=_interaction_label(timed),
        duration_s=duration_s,
        fps=fps,
        canvas_size=(1920, 1080),
        source_root=str(run_dir),
    )
    return ShowcaseCaseBundle(
        spec=spec,
        source_dir=run_dir,
        map_info=map_info,
        xy_path=xy_path,
        timed=timed,
        anchor_plan=anchor_plan,
        validation=validation,
        case_report=_optional_json(run_dir / "case_report.json"),
        pipeline_report=pipeline_report,
        interaction_graph=_optional_json(run_dir / "interaction_graph.json"),
        actor_role_plan=_optional_json(run_dir / "actor_role_plan.json"),
    )


def _load_map_info(map_id: str, pipeline_report: dict[str, Any]) -> MapInfo:
    selected_map = pipeline_report.get("selected_map", {}) if isinstance(pipeline_report, dict) else {}
    map_path_value = selected_map.get("map_info_path") if isinstance(selected_map, dict) else None
    candidates: list[Path] = []
    if map_path_value:
        candidate = Path(str(map_path_value))
        candidates.append(candidate if candidate.is_absolute() else REPO_ROOT / candidate)
    candidates.extend((REPO_ROOT / "data" / "generated_maps").rglob(f"{map_id}/map_info.json"))
    candidates.extend((REPO_ROOT / "data" / "map_sources").rglob(f"{map_id}/map_info.json"))
    for candidate in candidates:
        if candidate.exists():
            return MapInfo.model_validate_json(candidate.read_text(encoding="utf-8"))
    raise FileNotFoundError(
        "无法自动找到地图 map_info.json。请确认 pipeline_report.json 里有 selected_map.map_info_path，"
        f"或 data/generated_maps/**/{map_id}/map_info.json 存在。"
    )


def _model(path: Path, model_type):
    if not path.exists():
        raise FileNotFoundError(f"required artifact not found: {path}")
    return model_type.model_validate_json(path.read_text(encoding="utf-8"))


def _optional_json(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def _optional_validation(path: Path, timed: TimedTrajectory) -> ValidationReport:
    if path.exists():
        return ValidationReport.model_validate_json(path.read_text(encoding="utf-8"))
    return ValidationReport(
        scenario_id=timed.scenario_id,
        passed=False,
        geometry={},
        behavior={},
        risk=timed.risk_metrics,
        repair_suggestions=["validation_report.json was not found during ad-hoc video rendering"],
    )


def _interaction_label(timed: TimedTrajectory) -> str:
    policy = timed.risk_metrics.get("timing_policy", {})
    interaction_type = policy.get("interaction_type") if isinstance(policy, dict) else None
    return str(interaction_type or timed.scenario_type).replace("_", " ").title()


def _open_file(path: Path) -> None:
    try:
        if sys.platform.startswith("win"):
            os.startfile(path)  # type: ignore[attr-defined]
        elif sys.platform == "darwin":
            subprocess.Popen(["open", str(path)])
        else:
            subprocess.Popen(["xdg-open", str(path)])
    except Exception as exc:  # noqa: BLE001 - opening output should not invalidate rendering.
        print(f"[render-video] unable to open video automatically: {exc}")


if __name__ == "__main__":
    raise SystemExit(main())
