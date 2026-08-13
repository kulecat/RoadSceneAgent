"""CLI for module 2 scenario generation."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from roadscene_agent.scenario_generation.generator import generate_scenario


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Generate a trajectory-level RoadSceneAgent scenario.")
    parser.add_argument("request", nargs="?", help="Natural-language scenario request.")
    parser.add_argument("--request-file", default=None, help="UTF-8 text file containing the scenario request.")
    parser.add_argument("--output-dir", default="outputs/scenarios/latest")
    parser.add_argument("--scenario-id", default=None)
    parser.add_argument("--top-k", type=int, default=3)
    parser.add_argument("--dt", type=float, default=0.1)
    return parser


def main() -> int:
    args = build_parser().parse_args()
    if args.request_file:
        request = Path(args.request_file).read_text(encoding="utf-8").strip()
    else:
        request = args.request
    if not request:
        raise SystemExit("Provide a request argument or --request-file.")
    result = generate_scenario(
        request=request,
        output_dir=args.output_dir,
        scenario_id=args.scenario_id,
        top_k=args.top_k,
        dt=args.dt,
    )
    print(json.dumps(result.model_dump(mode="json"), ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
