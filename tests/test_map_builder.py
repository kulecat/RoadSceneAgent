from __future__ import annotations

from pathlib import Path

from roadscene_agent.map_builder import MapBuildMetadata, build_map_info, parse_sumo_net, validate_map_info
from roadscene_agent.map_builder.bev_renderer import focused_render_points, junction_polygon_points, lane_divider_polylines, render_bev
from roadscene_agent.map_builder.map_info_builder import write_map_info
from roadscene_agent.map_builder.source_config import load_regions


SAMPLE_NET_XML = """<?xml version="1.0" encoding="UTF-8"?>
<net>
    <edge id="west_in" from="west" to="center" priority="1">
        <lane id="west_in_0" index="0" speed="13.9" length="50.0" width="3.2" shape="0.0,0.0 50.0,0.0"/>
    </edge>
    <edge id="north_out" from="center" to="north" priority="1">
        <lane id="north_out_0" index="0" speed="13.9" length="50.0" width="3.2" shape="50.0,0.0 50.0,50.0"/>
    </edge>
    <edge id="east_in" from="east" to="center" priority="1">
        <lane id="east_in_0" index="0" speed="13.9" length="50.0" width="3.2" shape="100.0,0.0 50.0,0.0"/>
    </edge>
    <edge id="west_out" from="center" to="west" priority="1">
        <lane id="west_out_0" index="0" speed="13.9" length="50.0" width="3.2" shape="50.0,0.0 0.0,0.0"/>
    </edge>
    <junction id="center" type="priority" x="50.0" y="0.0" incLanes="west_in_0 east_in_0" intLanes="" shape="45.0,-5.0 55.0,-5.0 55.0,5.0 45.0,5.0"/>
    <connection from="west_in" to="north_out" fromLane="0" toLane="0"/>
    <connection from="east_in" to="west_out" fromLane="0" toLane="0"/>
</net>
"""

SAMPLE_NET_WITH_DISCONNECTED_EDGE_XML = """<?xml version="1.0" encoding="UTF-8"?>
<net>
    <edge id="west_in" from="west" to="center" priority="1">
        <lane id="west_in_0" index="0" speed="13.9" length="50.0" width="3.2" shape="0.0,0.0 50.0,0.0"/>
    </edge>
    <edge id="north_out" from="center" to="north" priority="1">
        <lane id="north_out_0" index="0" speed="13.9" length="50.0" width="3.2" shape="50.0,0.0 50.0,50.0"/>
    </edge>
    <edge id="east_in" from="east" to="center" priority="1">
        <lane id="east_in_0" index="0" speed="13.9" length="50.0" width="3.2" shape="100.0,0.0 50.0,0.0"/>
    </edge>
    <edge id="west_out" from="center" to="west" priority="1">
        <lane id="west_out_0" index="0" speed="13.9" length="50.0" width="3.2" shape="50.0,0.0 0.0,0.0"/>
    </edge>
    <edge id="edge_noise" from="noise_a" to="noise_b" priority="1">
        <lane id="edge_noise_0" index="0" speed="13.9" length="30.0" width="3.2" shape="200.0,200.0 230.0,200.0"/>
    </edge>
    <junction id="center" type="priority" x="50.0" y="0.0" incLanes="west_in_0 east_in_0" intLanes="" shape="45.0,-5.0 55.0,-5.0 55.0,5.0 45.0,5.0"/>
    <junction id="noise_a" type="dead_end" x="200.0" y="200.0" incLanes="" intLanes="" shape="199.0,199.0 201.0,199.0 201.0,201.0 199.0,201.0"/>
    <junction id="noise_b" type="dead_end" x="230.0" y="200.0" incLanes="edge_noise_0" intLanes="" shape="229.0,199.0 231.0,199.0 231.0,201.0 229.0,201.0"/>
    <connection from="west_in" to="north_out" fromLane="0" toLane="0"/>
    <connection from="east_in" to="west_out" fromLane="0" toLane="0"/>
</net>
"""

SAMPLE_MULTILANE_NET_XML = """<?xml version="1.0" encoding="UTF-8"?>
<net>
    <edge id="main" from="start" to="end" priority="1">
        <lane id="main_0" index="0" speed="13.9" length="80.0" width="3.2" shape="0.0,0.0 80.0,0.0"/>
        <lane id="main_1" index="1" speed="13.9" length="80.0" width="3.2" shape="0.0,3.2 80.0,3.2"/>
    </edge>
    <junction id="start" type="dead_end" x="0.0" y="1.6" incLanes="" intLanes="" shape="-1.0,-2.0 1.0,-2.0 1.0,5.2 -1.0,5.2"/>
    <junction id="end" type="dead_end" x="80.0" y="1.6" incLanes="main_0 main_1" intLanes="" shape="79.0,-2.0 81.0,-2.0 81.0,5.2 79.0,5.2"/>
</net>
"""


def write_sample_net(tmp_path: Path) -> Path:
    path = tmp_path / "net.xml"
    path.write_text(SAMPLE_NET_XML, encoding="utf-8")
    return path


def write_disconnected_sample_net(tmp_path: Path) -> Path:
    path = tmp_path / "net.xml"
    path.write_text(SAMPLE_NET_WITH_DISCONNECTED_EDGE_XML, encoding="utf-8")
    return path


def write_multilane_sample_net(tmp_path: Path) -> Path:
    path = tmp_path / "net.xml"
    path.write_text(SAMPLE_MULTILANE_NET_XML, encoding="utf-8")
    return path


def test_parse_sumo_net(tmp_path: Path) -> None:
    network = parse_sumo_net(write_sample_net(tmp_path))

    assert len(network.public_edges) == 4
    assert "west_in_0" in network.lanes
    assert network.connections[0].from_lane_id == "west_in_0"
    assert network.connections[0].to_lane_id == "north_out_0"


def test_build_map_info_from_sumo_net(tmp_path: Path) -> None:
    net_path = write_sample_net(tmp_path)
    network = parse_sumo_net(net_path)
    map_info = build_map_info(
        network,
        MapBuildMetadata(
            map_id="tmp_intersection",
            road_type="four_way_intersection",
            tags=["intersection", "left_turn", "opposite_straight"],
            sumo_net_path=str(net_path),
            map_info_path=str(tmp_path / "map_info.json"),
            bev_image_path=str(tmp_path / "bev.png"),
        ),
    )

    assert map_info.map_id == "tmp_intersection"
    assert map_info.topology["has_left_turn_lane"] is True
    assert {route.maneuver for route in map_info.route_templates} >= {"left_turn", "straight"}

    render_bev(map_info, tmp_path / "bev.png")
    write_map_info(map_info, tmp_path / "map_info.json")
    report = validate_map_info(map_info)

    assert report.passed is True
    assert (tmp_path / "bev.png").exists()
    assert (tmp_path / "map_info.json").exists()


def test_renderer_uses_sumo_junction_shapes(tmp_path: Path) -> None:
    net_path = write_sample_net(tmp_path)
    network = parse_sumo_net(net_path)
    map_info = build_map_info(
        network,
        MapBuildMetadata(
            map_id="tmp_intersection",
            road_type="four_way_intersection",
            sumo_net_path=str(net_path),
        ),
    )

    polygons = junction_polygon_points(map_info)

    assert polygons == [[(45.0, -5.0), (55.0, -5.0), (55.0, 5.0), (45.0, 5.0)]]


def test_renderer_focuses_intersection_points(tmp_path: Path) -> None:
    net_path = write_sample_net(tmp_path)
    network = parse_sumo_net(net_path)
    map_info = build_map_info(
        network,
        MapBuildMetadata(
            map_id="tmp_intersection",
            road_type="four_way_intersection",
            sumo_net_path=str(net_path),
        ),
    )
    points = [
        (-80.0, 0.0),
        (-60.0, 0.0),
        (-40.0, 0.0),
        (-20.0, 0.0),
        (0.0, 0.0),
        (20.0, 0.0),
        (40.0, 0.0),
        (60.0, 0.0),
        (80.0, 0.0),
        (100.0, 0.0),
        (50.0, 50.0),
        (50.0, -50.0),
    ]

    focused = focused_render_points(map_info, points)

    assert len(focused) < len(points)
    assert (0.0, 0.0) in focused


def test_renderer_detects_lane_dividers(tmp_path: Path) -> None:
    net_path = write_multilane_sample_net(tmp_path)
    network = parse_sumo_net(net_path)
    map_info = build_map_info(
        network,
        MapBuildMetadata(
            map_id="tmp_multilane",
            road_type="multi_lane_straight",
            sumo_net_path=str(net_path),
        ),
    )

    dividers = lane_divider_polylines(map_info)

    assert len(dividers) == 1
    assert dividers[0][0] == (0.0, 1.6)
    assert dividers[0][-1] == (80.0, 1.6)


def test_build_map_info_prunes_disconnected_edge(tmp_path: Path) -> None:
    net_path = write_disconnected_sample_net(tmp_path)
    network = parse_sumo_net(net_path)
    map_info = build_map_info(
        network,
        MapBuildMetadata(
            map_id="tmp_pruned_intersection",
            road_type="four_way_intersection",
            sumo_net_path=str(net_path),
        ),
    )

    lane_ids = {lane.lane_id for lane in map_info.lanes}
    pruning = map_info.quality["disconnected_component_pruning"]

    assert "edge_noise_0" not in lane_ids
    assert pruning["input_lane_count"] == 5
    assert pruning["kept_lane_count"] == 4
    assert pruning["removed_lane_ids"] == ["edge_noise_0"]


def test_build_map_info_exposes_signalized_junctions() -> None:
    net_path = Path(
        "data/generated_maps/four_way_intersection/"
        "generated_four_way_intersection_004/raw/net.xml"
    )
    network = parse_sumo_net(net_path)
    map_info = build_map_info(
        network,
        MapBuildMetadata(
            map_id="signalized_four_way",
            road_type="four_way_intersection",
            tags=["synthetic", "four_way"],
        ),
    )

    assert map_info.topology["has_traffic_signals"] is True
    assert map_info.topology["signalized_junction_ids"] == ["center"]
    assert "signalized" in map_info.tags


def test_load_compact_region_config(tmp_path: Path) -> None:
    config = tmp_path / "multi_lane_straight.yaml"
    config.write_text(
        """
road_type: multi_lane_straight
id_prefix: multi_lane_straight
defaults:
  expected_tags:
    - multi_lane
    - straight
items:
  - bbox_wsen: [2.0, 48.0, 2.1, 48.1]
  - bbox_wsen: [3.0, 49.0, 3.1, 49.1]
    expected_tags:
      - cut_in
""",
        encoding="utf-8",
    )

    regions = load_regions(config)

    assert [region.region_id for region in regions] == [
        "multi_lane_straight_001",
        "multi_lane_straight_002",
    ]
    assert regions[0].enabled is True
    assert regions[0].target_road_type == "multi_lane_straight"
    assert regions[1].expected_tags == ["multi_lane", "straight", "cut_in"]
