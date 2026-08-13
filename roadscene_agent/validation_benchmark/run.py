"""Command line entry point for RoadSceneAgent capability benchmark."""

from __future__ import annotations

import argparse
import json
from datetime import datetime
from pathlib import Path

from roadscene_agent.validation_benchmark.cases import full_cases, smoke_cases
from roadscene_agent.validation_benchmark.runner import run_benchmark


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run RoadSceneAgent terrain/scenario capability benchmark.",
    )
    parser.add_argument(
        "--mode",
        choices=["smoke", "full"],
        default="smoke",
        help="Benchmark scope. smoke runs one representative case per terrain; full runs the scenario matrix.",
    )
    parser.add_argument(
        "--output-dir",
        default=None,
        help="Output directory. Defaults to outputs/validation_benchmark/<timestamp>_<mode>.",
    )
    parser.add_argument("--maps-root", default="data/generated_maps")
    parser.add_argument("--top-k", type=int, default=3)
    parser.add_argument("--dt", type=float, default=0.1)
    parser.add_argument(
        "--mock-llm",
        action="store_true",
        help="Use deterministic fallback planning; intended for stable regression runs.",
    )
    parser.add_argument(
        "--live-llm",
        action="store_true",
        help="Call the configured live LLM provider during the benchmark.",
    )
    parser.add_argument(
        "--no-generate-maps",
        action="store_true",
        help="Disable synthetic map generation when retrieval cannot satisfy a case.",
    )
    parser.add_argument(
        "--keep-going",
        action="store_true",
        help="Continue running remaining cases after a failure.",
    )
    parser.add_argument(
        "--fail-fast",
        action="store_true",
        help="Stop at the first failing case.",
    )
    return parser


def main() -> int:
    args = build_parser().parse_args()
    cases = smoke_cases() if args.mode == "smoke" else full_cases()
    run_id = _default_run_id(args.mode)
    output_dir = Path(args.output_dir) if args.output_dir else Path("outputs") / "validation_benchmark" / run_id
    keep_going = args.keep_going or not args.fail_fast

    report = run_benchmark(
        cases=cases,
        output_dir=output_dir,
        maps_root=args.maps_root,
        use_llm=args.live_llm and not args.mock_llm,
        use_langchain=args.live_llm and not args.mock_llm,
        generate_missing_maps=not args.no_generate_maps,
        keep_going=keep_going,
        top_k=args.top_k,
        dt=args.dt,
        run_id=run_id,
    )
    print(json.dumps(report.model_dump(mode="json"), ensure_ascii=False, indent=2))
    return 0 if report.failed_cases == 0 else 1


def _default_run_id(mode: str) -> str:
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    return f"{stamp}_{mode}"


if __name__ == "__main__":
    raise SystemExit(main())
