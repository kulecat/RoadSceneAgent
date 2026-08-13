"""Command-line entry point for showcase video generation."""

from __future__ import annotations

import argparse
from pathlib import Path

from .catalog import default_showcase_cases
from .models import ShowcaseCaseSpec
from .pipeline import generate_dual_showcase_batch, generate_showcase_batch


def select_specs(specs: list[ShowcaseCaseSpec], requested: list[str]) -> list[ShowcaseCaseSpec]:
    if not requested or requested == ["all"] or "all" in requested:
        return specs
    by_id = {spec.case_id: spec for spec in specs}
    unknown = [case_id for case_id in requested if case_id not in by_id]
    if unknown:
        raise ValueError(f"unknown showcase case(s): {', '.join(unknown)}")
    return [by_id[case_id] for case_id in requested]


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Generate RoadSceneAgent showcase videos")
    parser.add_argument("--source-root", default="outputs/experiments/full_mock_v15/cases")
    parser.add_argument("--output-root", default="outputs/github_showcase")
    parser.add_argument("--cases", nargs="+", default=["all"])
    parser.add_argument("--outcomes", nargs="+", choices=["collision", "near_miss"])
    parser.add_argument("--frames-only", action="store_true")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    specs = [spec.model_copy(update={"source_root": args.source_root}) for spec in default_showcase_cases()]
    selected = select_specs(specs, args.cases)
    if args.outcomes:
        generate_dual_showcase_batch(
            selected,
            Path(args.output_root),
            outcomes=args.outcomes,
            frames_only=args.frames_only,
        )
    else:
        generate_showcase_batch(selected, Path(args.output_root), frames_only=args.frames_only)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
