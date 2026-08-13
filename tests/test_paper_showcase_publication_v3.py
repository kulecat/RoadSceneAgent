from __future__ import annotations

from pathlib import Path

from PIL import Image

from roadscene_agent.paper_showcase.publication_figure import (
    V3_RISK_POSE_SCALE,
    build_v3_panel_svg,
    build_v3_road_surface_svg,
    build_v3_svg,
    load_publication_scene,
    v3_panel_transform,
    v3_pose_clearance,
    render_publication_figure_v3,
)


MANIFEST = Path(
    "outputs/paper_showcase/four_way_near_miss/master_scenario_manifest.json"
)


def test_v3_road_surface_is_connected_filled_geometry() -> None:
    scene = load_publication_scene(MANIFEST)
    transform = v3_panel_transform(scene, "a")
    markup = build_v3_road_surface_svg(scene, transform)
    assert 'data-layer="road-surface"' in markup
    assert 'fill-rule="evenodd"' in markup
    assert " Z" in markup


def test_v3_panels_omit_conflict_region_circle_and_use_academic_background_text() -> None:
    scene = load_publication_scene(MANIFEST)
    panel_a = build_v3_panel_svg(scene, "a")
    panel_b = build_v3_panel_svg(scene, "b")
    assert 'data-layer="conflict-region"' not in panel_a
    assert "conflict region" not in panel_a
    assert "background: independent safe fragments" in panel_b
    assert "no invented edges" not in panel_b


def test_v3_risk_pose_rectangles_do_not_intersect() -> None:
    scene = load_publication_scene(MANIFEST)
    clearance = v3_pose_clearance(scene)
    assert V3_RISK_POSE_SCALE == 0.50
    assert clearance > 0.0


def test_v3_primitive_and_timed_panels_use_rollout_styling() -> None:
    scene = load_publication_scene(MANIFEST)
    panel_c = build_v3_panel_svg(scene, "c")
    panel_d = build_v3_panel_svg(scene, "d")
    assert 'data-layer="v3-spatial-path"' in panel_c
    assert 'stroke-width="5.2"' in panel_c
    assert 'data-layer="ghost-pose"' in panel_d
    assert panel_d.count('data-layer="ghost-pose"') == 4
    assert 'data-layer="closest-connector"' in panel_d
    assert "TTC* (risk moment)" in panel_d
    assert "PET" not in panel_d
    assert "conflict region" not in panel_d


def test_v3_export_is_vector_and_keeps_v2_outputs_separate(tmp_path: Path) -> None:
    artifacts = render_publication_figure_v3(MANIFEST, tmp_path)
    svg = Path(artifacts["svg"]).read_text(encoding="utf-8")
    assert "<image" not in svg
    assert 'data-layer="road-surface"' in svg
    assert 'data-layer="conflict-region"' not in svg
    assert Path(artifacts["pdf"]).read_bytes().startswith(b"%PDF")
    with Image.open(artifacts["png"]) as image:
        assert image.size == (4200, 2640)
        assert image.info["dpi"][0] >= 299
    assert set(artifacts["panels"]) == set("abcd")
    assert build_v3_svg(load_publication_scene(MANIFEST)) == svg
