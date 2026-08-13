"""Interactive CLI for the LLM-assisted RoadSceneAgent pipeline."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

from roadscene_agent.pipeline.orchestrator import run_llm_pipeline
from roadscene_agent.pipeline.report import PipelineResult


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run RoadSceneAgent from a natural-language scenario request.")
    parser.add_argument("request", nargs="?", default=None, help="Scenario request. If omitted, the CLI prompts for it.")
    parser.add_argument("--output-root", default="outputs/llm_pipeline")
    parser.add_argument("--maps-root", default="data/generated_maps")
    parser.add_argument("--scenario-id", default=None)
    parser.add_argument("--top-k", type=int, default=3)
    parser.add_argument("--dt", type=float, default=0.1)
    parser.add_argument("--llm-config", default=None, help="Optional provider config JSON path.")
    parser.add_argument("--provider", default=None, help="LLM provider name from the config.")
    parser.add_argument("--model", default=None, help="Override the configured LLM model.")
    parser.add_argument("--stream-llm", action="store_true", help="Stream LangChain LLM output to stdout when supported.")
    parser.add_argument("--no-langchain", action="store_true", help="Disable LangChain and use the lightweight client fallback.")
    parser.add_argument("--timeout-s", type=float, default=120.0, help="LLM request timeout in seconds.")
    parser.add_argument("--no-llm", action="store_true", help="Disable LLM and use deterministic fallback.")
    parser.add_argument("--no-generate-maps", action="store_true", help="Do not generate synthetic maps when retrieval fails.")
    parser.add_argument("--no-open-image", action="store_true", help="Do not automatically open the generated visualization PNG.")
    return parser


def main() -> int:
    args = build_parser().parse_args()
    request = args.request
    if not request:
        request = input("请输入场景描述: ").strip()
    if not request:
        print("未输入场景描述。")
        return 2

    result = run_llm_pipeline(
        request=request,
        output_root=args.output_root,
        scenario_id=args.scenario_id,
        maps_root=args.maps_root,
        top_k=args.top_k,
        use_llm=not args.no_llm,
        use_langchain=not args.no_langchain,
        llm_config_path=args.llm_config,
        provider=args.provider,
        model=args.model,
        stream_llm=args.stream_llm,
        timeout_s=args.timeout_s,
        generate_missing_maps=not args.no_generate_maps,
        dt=args.dt,
    )
    print(json.dumps(result.model_dump(mode="json"), ensure_ascii=False, indent=2))
    if not args.no_open_image:
        image_path = _preferred_png_path(result)
        if image_path is not None:
            _open_image(image_path)
    return 0 if result.status == "ok" else 1


def _preferred_png_path(result: PipelineResult) -> Path | None:
    if result.status != "ok":
        return None
    for key in ("visualization_path", "temporal_visualization_path"):
        value = result.generation.get(key)
        if not value:
            continue
        path = Path(str(value))
        if path.exists():
            return path
    return None


def _open_image(path: Path) -> None:
    try:
        if sys.platform.startswith("win"):
            os.startfile(path)  # type: ignore[attr-defined]
        elif sys.platform == "darwin":
            subprocess.Popen(["open", str(path)])
        else:
            subprocess.Popen(["xdg-open", str(path)])
    except Exception as exc:  # noqa: BLE001 - opening a result image should not change generation status.
        print(f"无法自动打开图片 {path}: {exc}")


if __name__ == "__main__":
    raise SystemExit(main())
