"""Load OSM collection region config."""

from __future__ import annotations

from pathlib import Path

import yaml
from pydantic import BaseModel, Field


class MapSourceRegion(BaseModel):
    region_id: str
    enabled: bool = True
    bbox_wsen: tuple[float, float, float, float]
    target_road_type: str | None = None
    expected_tags: list[str] = Field(default_factory=list)
    required_osm_tags: dict[str, str] = Field(default_factory=dict)
    osm_way_ids: list[int] = Field(default_factory=list)
    description_hint: str = ""

    @property
    def bbox_swne(self) -> tuple[float, float, float, float]:
        west, south, east, north = self.bbox_wsen
        return south, west, north, east


def load_regions(path: str | Path) -> list[MapSourceRegion]:
    source = Path(path)
    with source.open("r", encoding="utf-8") as fh:
        payload = yaml.safe_load(fh) or {}
    return expand_regions(payload, source)


def load_region_files(paths: list[str | Path]) -> list[MapSourceRegion]:
    regions: list[MapSourceRegion] = []
    for path in paths:
        regions.extend(load_regions(path))
    return regions


def load_regions_from_dir(path: str | Path) -> list[MapSourceRegion]:
    directory = Path(path)
    regions: list[MapSourceRegion] = []
    for source in sorted(directory.glob("*.yaml")):
        regions.extend(load_regions(source))
    for source in sorted(directory.glob("*.yml")):
        regions.extend(load_regions(source))
    return regions


def expand_regions(payload: dict, source_path: Path) -> list[MapSourceRegion]:
    if "regions" in payload:
        return [MapSourceRegion.model_validate(item) for item in payload.get("regions", [])]

    if "items" in payload:
        defaults = payload.get("defaults", {})
        road_type = payload.get("road_type") or defaults.get("target_road_type") or source_path.stem
        prefix = payload.get("id_prefix") or road_type
        return [
            expand_compact_item(
                item=item,
                index=index,
                prefix=prefix,
                road_type=road_type,
                defaults=defaults,
            )
            for index, item in enumerate(payload.get("items", []), start=1)
        ]

    if isinstance(payload, list):
        road_type = source_path.stem
        return [
            expand_compact_item(
                item=item,
                index=index,
                prefix=road_type,
                road_type=road_type,
                defaults={},
            )
            for index, item in enumerate(payload, start=1)
        ]

    return []


def expand_compact_item(
    item: dict,
    index: int,
    prefix: str,
    road_type: str,
    defaults: dict,
) -> MapSourceRegion:
    region_id = item.get("region_id") or f"{prefix}_{index:03d}"
    expected_tags = list(defaults.get("expected_tags", []))
    expected_tags.extend(item.get("expected_tags", []))
    expected_tags = sorted(set(expected_tags), key=expected_tags.index)

    required_osm_tags = dict(defaults.get("required_osm_tags", {}))
    required_osm_tags.update(item.get("required_osm_tags", {}))

    payload = {
        "region_id": region_id,
        "enabled": item.get("enabled", defaults.get("enabled", True)),
        "bbox_wsen": item["bbox_wsen"],
        "target_road_type": item.get("target_road_type", defaults.get("target_road_type", road_type)),
        "expected_tags": expected_tags,
        "required_osm_tags": required_osm_tags,
        "osm_way_ids": item.get("osm_way_ids", []),
        "description_hint": item.get("description_hint", ""),
    }
    return MapSourceRegion.model_validate(payload)
