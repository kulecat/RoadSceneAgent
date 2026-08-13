from __future__ import annotations

from pathlib import Path

from PIL import Image

from roadscene_agent.paper_showcase.publication_figure import (
    HORIZONTAL_CANVAS_SIZE,
    HORIZONTAL_PANEL_SLOTS,
    build_horizontal_panel_svg,
    build_horizontal_svg,
    horizontal_layout_geometry,
    load_publication_scene,
    render_publication_figure_horizontal,
)


MANIFEST = Path(
    "outputs/paper_showcase/four_way_near_miss/master_scenario_manifest.json"
)


def test_horizontal_layout_places_all_panels_in_one_row() -> None:
    assert HORIZONTAL_CANVAS_SIZE == (7200, 1800)
    assert list(HORIZONTAL_PANEL_SLOTS) == list("abcd")
    y_positions = {slot[1] for slot in HORIZONTAL_PANEL_SLOTS.values()}
    assert y_positions == {40}
    right_edges = [x + width for x, _, width, _ in HORIZONTAL_PANEL_SLOTS.values()]
    assert max(right_edges) <= HORIZONTAL_CANVAS_SIZE[0]


def test_horizontal_annotation_band_does_not_overlap_map_plot() -> None:
    for panel_id in "abcd":
        geometry = horizontal_layout_geometry(panel_id)
        assert geometry["title_bottom"] < geometry["annotation_top"]
        assert geometry["annotation_bottom"] + 20 <= geometry["map_top"]
        assert geometry["map_bottom"] <= HORIZONTAL_CANVAS_SIZE[1] - 35
    scene = load_publication_scene(MANIFEST)
    for panel_id in "abcd":
        panel = build_horizontal_panel_svg(scene, panel_id)
        assert 'data-layer="annotation-band"' in panel
        assert 'data-layer="map-content"' in panel


def test_horizontal_panels_preserve_progressive_layers_without_conflict_circle() -> None:
    scene = load_publication_scene(MANIFEST)
    panels = {panel_id: build_horizontal_panel_svg(scene, panel_id) for panel_id in "abcd"}
    assert "Prompt" in panels["a"]
    assert "InteractionGraph" in panels["b"]
    assert "turn_left" in panels["c"]
    assert "fast_approach" in panels["c"]
    assert 'data-layer="ghost-pose"' in panels["d"]
    assert 'data-layer="closest-connector"' in panels["d"]
    assert "d_min = 1.17 m" in panels["d"]
    assert "TTC* = 1.04 s" in panels["d"]
    assert all("conflict region" not in panel for panel in panels.values())
    assert all('data-layer="road-surface"' in panel for panel in panels.values())


def test_horizontal_svg_is_native_vector_and_uses_frozen_scene() -> None:
    scene = load_publication_scene(MANIFEST)
    svg = build_horizontal_svg(scene)
    assert '<svg xmlns="http://www.w3.org/2000/svg" width="7200" height="1800"' in svg
    assert "<image" not in svg
    assert svg.count('data-panel="') == 4
    assert scene.hash_mismatches == []


def test_horizontal_export_writes_publication_png_and_reduced_preview(tmp_path: Path) -> None:
    artifacts = render_publication_figure_horizontal(MANIFEST, tmp_path)
    with Image.open(artifacts["png"]) as image:
        assert image.size == HORIZONTAL_CANVAS_SIZE
        assert image.info["dpi"][0] >= 299
    with Image.open(artifacts["preview"]) as image:
        assert image.size == (1800, 450)
    assert Path(artifacts["pdf"]).read_bytes().startswith(b"%PDF")
    assert Path(artifacts["svg"]).read_text(encoding="utf-8").count('data-panel="') == 4
