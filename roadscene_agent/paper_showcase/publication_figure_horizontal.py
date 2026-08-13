"""CLI for the horizontal 1x4 paper showcase figure."""

from __future__ import annotations

import argparse
import json

from roadscene_agent.paper_showcase.publication_figure import (
    render_publication_figure_horizontal,
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Render the horizontal 1x4 paper showcase figure."
    )
    parser.add_argument(
        "--manifest",
        default="outputs/paper_showcase/four_way_near_miss/master_scenario_manifest.json",
    )
    parser.add_argument(
        "--output-dir",
        default="outputs/paper_showcase/four_way_near_miss_horizontal",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    artifacts = render_publication_figure_horizontal(args.manifest, args.output_dir)
    print(json.dumps({"status": "ok", **artifacts}, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
