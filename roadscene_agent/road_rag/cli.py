"""Command line demo for the map retrieval module."""

from __future__ import annotations

import argparse
import json

from roadscene_agent.road_rag.map_database import MapDatabase
from roadscene_agent.road_rag.map_retriever import MapRetriever


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Retrieve a RoadSceneAgent map for a scenario request.")
    parser.add_argument("request", help="Natural-language scenario request.")
    parser.add_argument("--maps-root", default=None, help="Directory containing map_info.json files.")
    parser.add_argument("--top-k", type=int, default=3)
    return parser


def main() -> int:
    args = build_parser().parse_args()
    database = MapDatabase(args.maps_root).load() if args.maps_root else None
    retriever = MapRetriever(database)
    report = retriever.retrieve(args.request, top_k=args.top_k)

    payload = {
        "query": report.query.model_dump(mode="json"),
        "results": [
            {
                "map_id": result.map_info.map_id,
                "road_type": result.map_info.road_type,
                "bev_image": result.map_info.files.bev_image,
                "score": result.score.model_dump(mode="json"),
                "routes": [route.model_dump(mode="json") for route in result.route_candidates],
                "conflict_points": result.conflict_points,
            }
            for result in report.results
        ],
        "failures": [failure.model_dump(mode="json") for failure in report.failures],
    }
    print(json.dumps(payload, ensure_ascii=False, indent=2))
    return 0 if report.results else 1


if __name__ == "__main__":
    raise SystemExit(main())
