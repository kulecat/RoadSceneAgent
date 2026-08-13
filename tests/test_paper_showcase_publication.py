from __future__ import annotations

from pathlib import Path

from PIL import Image

from roadscene_agent.paper_showcase.publication_figure import (
    PANEL_TITLES_V2,
    RISK_POSE_GLYPH_SCALE,
    interaction_graph_spec,
    load_publication_scene,
    metric_lines,
    publication_panel_layers,
    render_publication_figure,
    zoom_camera_bounds,
)


def test_v2_panel_titles_match_paper_contract() -> None:
    assert PANEL_TITLES_V2 == {
        "a": "Map grounding",
        "b": "Interaction planning",
        "c": "Primitive paths",
        "d": "Timed near-miss validation",
    }


def test_risk_pose_glyph_is_symbolic_and_keeps_connector_visible() -> None:
    assert 0.40 <= RISK_POSE_GLYPH_SCALE <= 0.55


def test_metric_lines_are_truthful_and_do_not_claim_pet() -> None:
    lines = metric_lines(min_distance=1.166, arrival_delta=0.359, ttc=1.036)
    text = "\n".join(lines)
    assert "d_min(center) = 1.17 m" in text
    assert "Delta t_arrival = 0.36 s" in text
    assert "TTC* = 1.04 s" in text
    assert "collision = false" in text
    assert "Validation passed" in text
    assert "PET" not in text


def test_zoom_camera_bounds_enlarges_map_without_changing_center() -> None:
    original = (0.0, 0.0, 100.0, 80.0)
    zoomed = zoom_camera_bounds(original, scale=0.80)
    assert zoomed == (10.0, 8.0, 90.0, 72.0)


def test_load_publication_scene_preserves_manifest_hashes() -> None:
    scene = load_publication_scene(
        Path("outputs/paper_showcase/four_way_near_miss/master_scenario_manifest.json")
    )
    assert scene.manifest.selected_candidate_id == "candidate_043"
    assert scene.manifest.source_map_id == "generated_four_way_intersection_004"
    assert scene.hash_mismatches == []
    assert [actor.actor_id for actor in scene.timed.actors] == scene.manifest.actor_ids


def test_panel_semantics_are_progressive() -> None:
    layers = publication_panel_layers()
    assert layers["a"] == {"map", "roles", "prompt", "conflict_region"}
    assert "interaction_graph" in layers["b"]
    assert "spatial_paths" not in layers["b"]
    assert "spatial_paths" in layers["c"]
    assert "timed_risk" in layers["d"]


def test_interaction_graph_contains_no_invented_background_edges() -> None:
    graph = interaction_graph_spec()
    assert graph["dangerous_edges"] == [("ego", "npc_attack")]
    assert graph["background_edges"] == []


def test_publication_export_is_vector_and_300dpi(tmp_path: Path) -> None:
    artifacts = render_publication_figure(
        Path("outputs/paper_showcase/four_way_near_miss/master_scenario_manifest.json"),
        tmp_path,
    )
    svg = Path(artifacts["svg"]).read_text(encoding="utf-8")
    assert "<image" not in svg
    assert "ego in" not in svg
    assert "risk in" not in svg
    assert "TTC* (risk moment)" in svg
    assert svg.count("turn_left") == 1
    assert svg.count("fast_approach") == 1
    assert Path(artifacts["pdf"]).read_bytes().startswith(b"%PDF")
    with Image.open(artifacts["png"]) as image:
        assert image.info["dpi"][0] >= 299
        assert image.width >= 3600
    assert set(artifacts["panels"]) == set("abcd")
    assert all(Path(path).exists() for path in artifacts["panels"].values())
