"""Verification helpers for dual showcase output batches."""

from __future__ import annotations

import json
from pathlib import Path

import imageio.v2 as imageio
from PIL import Image


def _read_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def verify_dual_assets(
    output_root: str | Path,
    *,
    expected_terrains: set[str],
    outcomes: list[str],
    require_video: bool = True,
) -> dict[str, object]:
    root = Path(output_root)
    catalog_path = root / "manifests" / "video_catalog.json"
    errors: list[str] = []
    entries = _read_json(catalog_path) if catalog_path.exists() else []
    if not entries:
        errors.append("video catalog is missing or empty")

    by_outcome: dict[str, list[dict[str, object]]] = {outcome: [] for outcome in outcomes}
    for entry in entries:
        outcome = str(entry.get("validation_summary", {}).get("outcome", ""))
        if outcome in by_outcome:
            by_outcome[outcome].append(entry)

    checked_videos = 0
    checked_posters = 0
    for outcome in outcomes:
        terrain_set = {str(entry.get("terrain")) for entry in by_outcome[outcome]}
        if terrain_set != expected_terrains:
            errors.append(f"{outcome} terrain coverage mismatch: {sorted(terrain_set)}")
        for entry in by_outcome[outcome]:
            metrics = entry.get("measured_metrics", {})
            collision = bool(metrics.get("collision"))
            clearance = float(metrics.get("obb_clearance", -1.0))
            if outcome == "collision" and (not collision or abs(clearance) > 1e-6):
                errors.append(f"{entry.get('terrain')} collision semantics mismatch")
            if outcome == "near_miss" and (collision or clearance <= 0.0):
                errors.append(f"{entry.get('terrain')} near-miss semantics mismatch")

            poster_path = root / str(entry.get("poster_path", ""))
            if not poster_path.exists() or poster_path.stat().st_size == 0:
                errors.append(f"missing poster: {poster_path}")
            else:
                with Image.open(poster_path) as poster:
                    if poster.width < 320 or poster.height < 180:
                        errors.append(f"poster is too small: {poster_path}")
                checked_posters += 1

            if not require_video:
                continue
            video_path = root / str(entry.get("video_path", ""))
            if not video_path.exists() or video_path.stat().st_size < 1_000:
                errors.append(f"missing or empty video: {video_path}")
                continue
            reader = imageio.get_reader(video_path)
            try:
                metadata = reader.get_meta_data()
                size = tuple(metadata.get("size", ()))
                fps = float(metadata.get("fps", 0.0))
                if size != (1920, 1080):
                    errors.append(f"unexpected video size {size}: {video_path}")
                if abs(fps - float(entry.get("fps", 0))) > 0.1:
                    errors.append(f"unexpected video fps {fps}: {video_path}")
                reader.get_data(0)
                checked_videos += 1
            finally:
                reader.close()

    if "roundabout" in expected_terrains:
        for outcome in outcomes:
            roundabout = next((entry for entry in by_outcome[outcome] if entry.get("terrain") == "roundabout"), None)
            tuning = {} if roundabout is None else roundabout.get("tuning_parameters", {})
            if tuning.get("roundabout_route_composition") != "approach_3_merge_with_ring_4_to_14":
                errors.append(f"{outcome} roundabout continuity composition missing")

    report: dict[str, object] = {
        "passed": not errors,
        "expected_per_outcome": len(expected_terrains),
        "entry_count": len(entries),
        "checked_videos": checked_videos,
        "checked_posters": checked_posters,
        "outcomes": {outcome: sorted(str(entry.get("terrain")) for entry in values) for outcome, values in by_outcome.items()},
        "errors": errors,
    }
    report_path = root / "manifests" / "verification_report.json"
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    return report
