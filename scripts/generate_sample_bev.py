"""Regenerate high-resolution BEV images for all MapInfo assets."""

from __future__ import annotations

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from roadscene_agent.map_builder.bev_renderer import render_bev
from roadscene_agent.road_rag.schemas import MapInfo

MAPS_ROOT = PROJECT_ROOT / "data" / "maps"


def draw_map(map_info_path: Path) -> None:
    map_info = MapInfo.model_validate_json(map_info_path.read_text(encoding="utf-8"))
    output = map_info_path.parent / "bev.png"
    render_bev(map_info, output)
    print(f"wrote {output.relative_to(PROJECT_ROOT)}")


def main() -> int:
    for map_info_path in sorted(MAPS_ROOT.rglob("map_info.json")):
        draw_map(map_info_path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
