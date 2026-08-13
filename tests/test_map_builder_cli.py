from __future__ import annotations

import json

from roadscene_agent.map_builder.cli import find_existing_bbox_record, resolve_batch_region_id


def test_batch_region_id_appends_after_existing_directories(tmp_path) -> None:
    source_root = tmp_path / "data" / "map_sources" / "t_intersection"
    map_root = tmp_path / "data" / "maps" / "t_intersection"
    for index in range(1, 6):
        (source_root / f"t_intersection_{index:03d}").mkdir(parents=True)
        (map_root / f"t_intersection_{index:03d}").mkdir(parents=True)

    reserved_indices = {}

    first = resolve_batch_region_id(
        configured_region_id="t_intersection_001",
        source_root=source_root,
        map_root=map_root,
        reserved_indices=reserved_indices,
        auto_increment=True,
    )
    second = resolve_batch_region_id(
        configured_region_id="t_intersection_002",
        source_root=source_root,
        map_root=map_root,
        reserved_indices=reserved_indices,
        auto_increment=True,
    )

    assert first == "t_intersection_006"
    assert second == "t_intersection_007"


def test_batch_region_id_keeps_free_configured_id(tmp_path) -> None:
    source_root = tmp_path / "data" / "map_sources" / "curve_road"
    map_root = tmp_path / "data" / "maps" / "curve_road"
    (map_root / "curve_road_001").mkdir(parents=True)

    resolved = resolve_batch_region_id(
        configured_region_id="curve_road_002",
        source_root=source_root,
        map_root=map_root,
        reserved_indices={},
        auto_increment=True,
    )

    assert resolved == "curve_road_002"


def test_batch_region_id_does_not_append_when_disabled(tmp_path) -> None:
    source_root = tmp_path / "data" / "map_sources" / "roundabout"
    map_root = tmp_path / "data" / "maps" / "roundabout"
    (map_root / "roundabout_001").mkdir(parents=True)

    resolved = resolve_batch_region_id(
        configured_region_id="roundabout_001",
        source_root=source_root,
        map_root=map_root,
        reserved_indices={},
        auto_increment=False,
    )

    assert resolved == "roundabout_001"


def test_find_existing_bbox_record(tmp_path) -> None:
    map_dir = tmp_path / "data" / "maps" / "roundabout" / "roundabout_001"
    map_dir.mkdir(parents=True)
    map_info = {
        "map_id": "roundabout_001",
        "road_type": "roundabout",
        "source": {"type": "osm", "region": "roundabout_001", "osm_bbox": [1.0, 2.0, 3.0, 4.0]},
        "lanes": [],
    }
    (map_dir / "map_info.json").write_text(json.dumps(map_info), encoding="utf-8")

    existing = find_existing_bbox_record(
        map_root=tmp_path / "data" / "maps" / "roundabout",
        bbox_wsen=(1.0, 2.0, 3.0, 4.0),
    )

    assert existing == {
        "map_id": "roundabout_001",
        "map_info": str(map_dir / "map_info.json"),
    }
