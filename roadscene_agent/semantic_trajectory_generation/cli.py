"""CLI for InteractionGraph-driven semantic module-2 generation."""

from __future__ import annotations

import argparse
import json

from roadscene_agent.pipeline.orchestrator import run_llm_pipeline


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate a reusable InteractionGraph-driven semantic scenario.")
    parser.add_argument("request", nargs="?", default="ego follows a slow vehicle and changes lane to overtake while a fast target-lane vehicle approaches")
    parser.add_argument("--output-root", default="outputs/semantic_scenarios")
    parser.add_argument("--scenario-id", default=None)
    parser.add_argument("--dt", type=float, default=0.1)
    parser.add_argument("--no-llm", action="store_true")
    args = parser.parse_args()

    result = run_llm_pipeline(
        request=args.request,
        scenario_id=args.scenario_id,
        output_root=args.output_root,
        use_llm=not args.no_llm,
        dt=args.dt,
    )
    print(json.dumps(result.model_dump(mode="json"), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
