"""Download small OSM road extracts through Overpass API."""

from __future__ import annotations

from pathlib import Path
from urllib.parse import urlencode
from urllib.request import Request, urlopen

DEFAULT_OVERPASS_URL = "https://overpass-api.de/api/interpreter"


def build_road_query(bbox_wsen: tuple[float, float, float, float], timeout: int = 60) -> str:
    west, south, east, north = bbox_wsen
    bbox = f"{south},{west},{north},{east}"
    return f"""
[out:xml][timeout:{timeout}];
(
  way["highway"]({bbox});
  node["highway"="traffic_signals"]({bbox});
  node["highway"="crossing"]({bbox});
);
(._;>;);
out body;
""".strip()


def download_osm_bbox(
    bbox_wsen: tuple[float, float, float, float],
    output_path: str | Path,
    endpoint: str = DEFAULT_OVERPASS_URL,
    timeout: int = 60,
) -> Path:
    query = build_road_query(bbox_wsen, timeout=timeout)
    data = urlencode({"data": query}).encode("utf-8")
    request = Request(endpoint, data=data, headers={"User-Agent": "RoadSceneAgent/0.1"})

    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)

    with urlopen(request, timeout=timeout + 15) as response:
        output.write_bytes(response.read())

    return output
