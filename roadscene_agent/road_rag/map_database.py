"""Map database loader for RoadSceneAgent."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

from roadscene_agent.road_rag.schemas import MapInfo

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_GENERATED_MAP_ROOT = PROJECT_ROOT / "data" / "generated_maps"
DEFAULT_MAP_ROOT = DEFAULT_GENERATED_MAP_ROOT


@dataclass(frozen=True)
class MapRecord:
    map_info: MapInfo
    path: Path
    map_dir: Path

    @property
    def map_id(self) -> str:
        return self.map_info.map_id

    def resolve_asset_path(self, value: str | None) -> Path | None:
        if not value:
            return None

        path = Path(value)
        if path.is_absolute():
            return path

        project_relative = PROJECT_ROOT / path
        if project_relative.exists():
            return project_relative

        return self.map_dir / path


class MapDatabase:
    """Loads map_info.json files from a map asset directory."""

    def __init__(self, maps_root: str | Path = DEFAULT_MAP_ROOT) -> None:
        self.maps_root = Path(maps_root)
        self.records: list[MapRecord] = []
        self._by_id: dict[str, MapRecord] = {}

    def load(self) -> "MapDatabase":
        if not self.maps_root.exists():
            self.records = []
            self._by_id = {}
            return self

        records: list[MapRecord] = []
        seen_ids: set[str] = set()

        for path in sorted(self.maps_root.rglob("map_info.json")):
            with path.open("r", encoding="utf-8") as fh:
                payload = json.load(fh)
            map_info = MapInfo.model_validate(payload)

            if map_info.map_id in seen_ids:
                raise ValueError(f"Duplicate map_id found: {map_info.map_id}")
            seen_ids.add(map_info.map_id)
            records.append(MapRecord(map_info=map_info, path=path, map_dir=path.parent))

        self.records = records
        self._by_id = {record.map_id: record for record in records}
        return self

    def __iter__(self) -> Iterable[MapRecord]:
        return iter(self.records)

    def __len__(self) -> int:
        return len(self.records)

    def get(self, map_id: str) -> MapRecord:
        try:
            return self._by_id[map_id]
        except KeyError as exc:
            raise KeyError(f"Map not found: {map_id}") from exc

    def write_index(self, path: str | Path | None = None) -> Path:
        target = Path(path) if path else self.maps_root / "map_index.json"
        target.parent.mkdir(parents=True, exist_ok=True)
        index = [
            {
                "map_id": record.map_id,
                "road_type": record.map_info.road_type,
                "tags": record.map_info.tags,
                "description": record.map_info.description,
                "map_info_path": _project_relative_or_absolute(record.path),
            }
            for record in self.records
        ]
        with target.open("w", encoding="utf-8") as fh:
            json.dump(index, fh, ensure_ascii=False, indent=2)
        return target


def _project_relative_or_absolute(path: Path) -> str:
    try:
        return str(path.resolve().relative_to(PROJECT_ROOT))
    except ValueError:
        return str(path.resolve())
