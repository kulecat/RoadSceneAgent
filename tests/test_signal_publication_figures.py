from __future__ import annotations

from pathlib import Path

from PIL import Image

from roadscene_agent.paper_showcase.signal_publication_figures import (
    SIGNAL_COMPOSITE_SIZE,
    SIGNAL_FIGURE_SIZE,
    build_signal_composite_svg,
    build_signal_figure_svg,
    load_signal_figure_case,
    render_signal_composite_figure,
    render_signal_publication_figures,
)


EXPERIMENT_ROOT = Path("outputs/experiments/traffic_signal_v1")
CASE_IDS = (
    "signal_s1_red_light_near_miss",
    "signal_s2_permissive_left_near_miss",
    "signal_s3_protected_left_negative_control",
)


def test_signal_figure_cases_preserve_authoritative_metrics_and_counterfactual_hashes() -> None:
    cases = [load_signal_figure_case(EXPERIMENT_ROOT, case_id) for case_id in CASE_IDS]
    assert [round(case.report["min_distance"], 3) for case in cases] == [1.147, 1.060, 6.402]
    assert [round(case.report["ttc"], 3) for case in cases] == [0.969, 0.864, 2.815]
    assert cases[1].report["source_hashes"] == cases[2].report["source_hashes"]
    assert all(case.report["collision"] is False for case in cases)


def test_signal_figure_svg_exposes_case_specific_control_evidence() -> None:
    s1, s2, s3 = [load_signal_figure_case(EXPERIMENT_ROOT, case_id) for case_id in CASE_IDS]
    svg1 = build_signal_figure_svg(s1)
    svg2 = build_signal_figure_svg(s2)
    svg3 = build_signal_figure_svg(s3)
    assert "RED-LIGHT VIOLATION" in svg1
    assert "1 expected red violation" in svg1
    assert "UNSAFE GAP ACCEPTANCE" in svg2
    assert "PERMISSIVE GREEN" in svg2
    assert "PET = 0.57 s" in svg2
    assert "PROTECTED LEFT" in svg3
    assert "HELD ON RED" in svg3
    assert "RISK SUPPRESSED" in svg3
    assert "PET = 2.43 s" in svg3
    for svg in (svg1, svg2, svg3):
        assert 'data-layer="road-surface"' in svg
        assert 'data-layer="stop-line"' in svg
        assert 'data-layer="highlight-pose"' in svg
        assert "conflict region" not in svg.lower()
        assert "<image" not in svg


def test_signal_figure_export_writes_three_300_dpi_images_and_previews(tmp_path: Path) -> None:
    artifacts = render_signal_publication_figures(EXPERIMENT_ROOT, tmp_path)
    assert set(artifacts) == set(CASE_IDS)
    for case_id, paths in artifacts.items():
        with Image.open(paths["png"]) as image:
            assert image.size == SIGNAL_FIGURE_SIZE
            assert image.info["dpi"][0] >= 299
        with Image.open(paths["preview"]) as image:
            assert image.size == (1200, 880)
        assert Path(paths["pdf"]).read_bytes().startswith(b"%PDF")
        assert Path(paths["svg"]).exists(), case_id


def test_signal_composite_is_compact_three_panel_paper_figure() -> None:
    cases = [load_signal_figure_case(EXPERIMENT_ROOT, case_id) for case_id in CASE_IDS]
    svg = build_signal_composite_svg(cases)
    assert SIGNAL_COMPOSITE_SIZE == (7200, 2100)
    assert svg.count('data-panel="') == 3
    assert "(a) S1 Red-light violation" in svg
    assert "(b) S2 Permissive-left unsafe gap" in svg
    assert "(c) S3 Protected-left control" in svg
    assert "Signal:" in svg
    assert "Event:" in svg
    assert "Result:" in svg
    assert "risk crosses stop line at" not in svg
    assert "opposing movement held at stop line" not in svg
    assert "<image" not in svg


def test_signal_composite_export_is_300_dpi_and_has_reduced_preview(tmp_path: Path) -> None:
    artifacts = render_signal_composite_figure(EXPERIMENT_ROOT, tmp_path)
    with Image.open(artifacts["png"]) as image:
        assert image.size == SIGNAL_COMPOSITE_SIZE
        assert image.info["dpi"][0] >= 299
    with Image.open(artifacts["preview"]) as image:
        assert image.size == (1800, 525)
    assert Path(artifacts["pdf"]).read_bytes().startswith(b"%PDF")
