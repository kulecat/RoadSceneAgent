"""One-command entry point for the publication showcase workflow."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from roadscene_agent.paper_showcase.compose import compose_showcase_figure
from roadscene_agent.paper_showcase.models import ShowcaseSearchConfig
from roadscene_agent.paper_showcase.pipeline import search_showcase_master
from roadscene_agent.paper_showcase.renderer import render_showcase_panels


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Generate the RoadSceneAgent publication showcase figure."
    )
    parser.add_argument("--candidate-count", type=int, default=48)
    parser.add_argument("--seed", type=int, default=20260704)
    parser.add_argument("--max-refinement-rounds", type=int, default=5)
    parser.add_argument(
        "--output-dir",
        default="outputs/paper_showcase/four_way_near_miss",
    )
    parser.add_argument("--layout", choices=("horizontal", "grid"), default="horizontal")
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
        artifacts = compose_showcase_figure(
            panels,
            manifest,
            evaluations,
            config.output_dir,
            layout=args.layout,
        )
        required = [
            Path(artifacts.figure_png_path),
            Path(artifacts.figure_svg_path),
            Path(artifacts.caption_path),
        ]
        if not all(path.exists() and path.stat().st_size > 0 for path in required):
            raise RuntimeError("One or more final showcase artifacts are missing or empty.")
        summary = {
            "status": "ok",
            "selected_candidate_id": manifest.selected_candidate_id,
            "hard_gate_passed": True,
            "score": manifest.selected_score.total,
            "min_distance_m": manifest.selected_metrics.min_distance_m,
            "display_ttc_s": manifest.selected_metrics.display_ttc_s,
            "collision": manifest.selected_metrics.collision,
            "layout": args.layout,
            "figure": artifacts.figure_png_path,
        }
        print(json.dumps(summary, ensure_ascii=False, indent=2))
        return 0
    except Exception as exc:
        print(
            json.dumps(
                {"status": "failed", "error": f"{type(exc).__name__}: {exc}"},
                ensure_ascii=False,
                indent=2,
            )
        )
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
