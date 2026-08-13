"""Build paper-ready experiment folders from benchmark outputs."""

from __future__ import annotations

import csv
import json
import shutil
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field


class PaperExperimentPackage(BaseModel):
    """Manifest for a generated paper experiment package."""

    output_dir: str
    benchmark_root: str
    ablation_root: str | None = None
    live_root: str | None = None
    module_contribution_root: str | None = None
    module_sensitivity_root: str | None = None
    failure_analysis_root: str | None = None
    figure_catalog_root: str | None = None
    paper_charts_root: str | None = None
    visual_audit_root: str | None = None
    completion_audit_root: str | None = None
    additional_experiment_roots: dict[str, str] = Field(default_factory=dict)
    files: dict[str, str] = Field(default_factory=dict)


def build_paper_experiment_package(
    benchmark_root: str | Path,
    output_dir: str | Path,
    ablation_root: str | Path | None = None,
    live_root: str | Path | None = None,
    module_contribution_root: str | Path | None = None,
    module_sensitivity_root: str | Path | None = None,
    failure_analysis_root: str | Path | None = None,
    figure_catalog_root: str | Path | None = None,
    paper_charts_root: str | Path | None = None,
    visual_audit_root: str | Path | None = None,
    completion_audit_root: str | Path | None = None,
    additional_experiment_roots: dict[str, str | Path] | None = None,
) -> PaperExperimentPackage:
    """Collect existing experiment outputs into a paper-facing folder."""

    benchmark = Path(benchmark_root)
    target = Path(output_dir)
    target.mkdir(parents=True, exist_ok=True)
    tables_dir = target / "tables"
    figures_dir = target / "figures"
    notes_dir = target / "notes"
    tables_dir.mkdir(exist_ok=True)
    figures_dir.mkdir(exist_ok=True)
    notes_dir.mkdir(exist_ok=True)

    report = _load_json(benchmark / "benchmark_report.json")
    files: dict[str, str] = {}

    main_table = tables_dir / "main_benchmark_table.csv"
    _write_main_table(main_table, report)
    files["main_benchmark_table"] = str(main_table)

    rq_table = tables_dir / "rq_metrics_table.csv"
    _write_rq_table(rq_table, benchmark / "experiments")
    files["rq_metrics_table"] = str(rq_table)

    risk_table = tables_dir / "risk_metrics_table.csv"
    _write_risk_table(risk_table, report)
    files["risk_metrics_table"] = str(risk_table)

    background_table = tables_dir / "background_metrics_table.csv"
    _write_background_table(background_table, report)
    files["background_metrics_table"] = str(background_table)

    sample_target = figures_dir / "sample_visualizations"
    _copy_sample_visualizations(benchmark / "sample_visualizations", sample_target)
    files["sample_visualizations"] = str(sample_target)

    if ablation_root is not None:
        ablation_source = Path(ablation_root)
        ablation_target = notes_dir / "ablation"
        _copy_existing_files(
            ablation_source,
            ablation_target,
            ["ablation_report.json", "ablation_matrix.csv", "ablation_summary.md", "experiment_notes.md"],
        )
        files["ablation_notes"] = str(ablation_target)

    if live_root is not None:
        live_source = Path(live_root)
        live_target = notes_dir / "live_llm_stability"
        _copy_existing_files(live_source, live_target, ["experiment_notes.md"])
        files["live_llm_notes"] = str(live_target)

    if module_contribution_root is not None:
        module_source = Path(module_contribution_root)
        module_target = notes_dir / "module_contribution"
        _copy_existing_files(
            module_source,
            module_target,
            [
                "module_contribution_report.json",
                "module_contribution_matrix.csv",
                "module_contribution_summary.md",
            ],
        )
        files["module_contribution_notes"] = str(module_target)

    if module_sensitivity_root is not None:
        sensitivity_source = Path(module_sensitivity_root)
        sensitivity_target = notes_dir / "module_sensitivity"
        _copy_existing_files(
            sensitivity_source,
            sensitivity_target,
            [
                "module_sensitivity_report.json",
                "module_sensitivity_matrix.csv",
                "module_sensitivity_summary.md",
            ],
        )
        files["module_sensitivity_notes"] = str(sensitivity_target)

    if failure_analysis_root is not None:
        failure_source = Path(failure_analysis_root)
        failure_target = notes_dir / "failure_analysis"
        _copy_existing_files(
            failure_source,
            failure_target,
            ["failure_analysis_report.json", "failure_analysis_matrix.csv", "failure_analysis_summary.md"],
        )
        files["failure_analysis_notes"] = str(failure_target)

    if figure_catalog_root is not None:
        catalog_source = Path(figure_catalog_root)
        catalog_target = figures_dir / "figure_catalog"
        if catalog_target.exists():
            shutil.rmtree(catalog_target)
        shutil.copytree(catalog_source, catalog_target)
        files["figure_catalog"] = str(catalog_target)

    if paper_charts_root is not None:
        charts_source = Path(paper_charts_root)
        charts_target = figures_dir / "paper_charts"
        if charts_target.exists():
            shutil.rmtree(charts_target)
        shutil.copytree(charts_source, charts_target)
        files["paper_charts"] = str(charts_target)

    if visual_audit_root is not None:
        visual_source = Path(visual_audit_root)
        visual_target = notes_dir / "visual_audit"
        _copy_existing_files(
            visual_source,
            visual_target,
            ["visual_audit_report.json", "visual_audit_matrix.csv", "visual_audit_summary.md"],
        )
        files["visual_audit_notes"] = str(visual_target)

    if completion_audit_root is not None:
        completion_source = Path(completion_audit_root)
        completion_target = notes_dir / "completion_audit"
        _copy_existing_files(
            completion_source,
            completion_target,
            [
                "experiment_completion_report.json",
                "experiment_completion_matrix.csv",
                "experiment_completion_summary.md",
            ],
        )
        files["completion_audit_notes"] = str(completion_target)

    packaged_experiment_roots: dict[str, str] = {}
    for name, source_value in sorted((additional_experiment_roots or {}).items()):
        safe_name = "".join(character if character.isalnum() or character in {"_", "-"} else "_" for character in name)
        source = Path(source_value)
        destination = notes_dir / "additional_experiments" / safe_name
        destination.mkdir(parents=True, exist_ok=True)
        source_files = source.iterdir() if source.exists() else []
        for source_file in source_files:
            if source_file.is_file():
                shutil.copy2(source_file, destination / source_file.name)
        files[f"experiment_{safe_name}"] = str(destination)
        packaged_experiment_roots[name] = str(source)

    summary_path = target / "paper_experiment_summary.md"
    summary_path.write_text(_summary_markdown(report, files), encoding="utf-8")
    files["summary"] = str(summary_path)

    manifest = PaperExperimentPackage(
        output_dir=str(target),
        benchmark_root=str(benchmark),
        ablation_root=str(ablation_root) if ablation_root is not None else None,
        live_root=str(live_root) if live_root is not None else None,
        module_contribution_root=str(module_contribution_root) if module_contribution_root is not None else None,
        module_sensitivity_root=str(module_sensitivity_root) if module_sensitivity_root is not None else None,
        failure_analysis_root=str(failure_analysis_root) if failure_analysis_root is not None else None,
        figure_catalog_root=str(figure_catalog_root) if figure_catalog_root is not None else None,
        paper_charts_root=str(paper_charts_root) if paper_charts_root is not None else None,
        visual_audit_root=str(visual_audit_root) if visual_audit_root is not None else None,
        completion_audit_root=str(completion_audit_root) if completion_audit_root is not None else None,
        additional_experiment_roots=packaged_experiment_roots,
        files=files,
    )
    manifest_path = target / "paper_package_manifest.json"
    manifest_path.write_text(json.dumps(manifest.model_dump(mode="json"), ensure_ascii=False, indent=2), encoding="utf-8")
    files["manifest"] = str(manifest_path)
    manifest.files = files
    return manifest


def _load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _write_main_table(path: Path, report: dict[str, Any]) -> None:
    fieldnames = [
        "case_id",
        "terrain",
        "scenario_name",
        "status",
        "passed",
        "expected_road_type",
        "selected_road_type",
        "validation_passed",
        "directionality_valid",
    ]
    with path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        for case in report.get("cases", []):
            metrics = case.get("metrics", {})
            writer.writerow(
                {
                    "case_id": case.get("case_id", ""),
                    "terrain": case.get("terrain", ""),
                    "scenario_name": case.get("scenario_name", ""),
                    "status": case.get("status", ""),
                    "passed": case.get("passed", False),
                    "expected_road_type": metrics.get("expected_road_type", ""),
                    "selected_road_type": metrics.get("selected_road_type", ""),
                    "validation_passed": metrics.get("validation_passed", ""),
                    "directionality_valid": metrics.get("directionality_valid", ""),
                }
            )


def _write_rq_table(path: Path, experiments_dir: Path) -> None:
    fieldnames = ["group_id", "title", "total_cases", "passed_cases", "failed_cases", "passed_rate", "metric_summary"]
    with path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        for metrics_path in sorted(experiments_dir.glob("RQ*/metrics.json")):
            metrics = _load_json(metrics_path)
            writer.writerow(
                {
                    "group_id": metrics.get("group_id", metrics_path.parent.name),
                    "title": metrics.get("title", ""),
                    "total_cases": metrics.get("total_cases", ""),
                    "passed_cases": metrics.get("passed_cases", ""),
                    "failed_cases": metrics.get("failed_cases", ""),
                    "passed_rate": metrics.get("passed_rate", ""),
                    "metric_summary": json.dumps(metrics.get("metric_summary", {}), ensure_ascii=False, sort_keys=True),
                }
            )


def _write_risk_table(path: Path, report: dict[str, Any]) -> None:
    fieldnames = [
        "case_id",
        "scenario_name",
        "target_ttc",
        "actual_min_ttc",
        "target_min_distance",
        "min_distance",
        "collision",
        "collision_expected",
        "risk_passed",
    ]
    with path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        for case in report.get("cases", []):
            risk = case.get("metrics", {}).get("risk", {})
            if not isinstance(risk, dict):
                continue
            writer.writerow(
                {
                    "case_id": case.get("case_id", ""),
                    "scenario_name": case.get("scenario_name", ""),
                    "target_ttc": risk.get("target_ttc", ""),
                    "actual_min_ttc": risk.get("actual_min_ttc", ""),
                    "target_min_distance": risk.get("target_min_distance", ""),
                    "min_distance": risk.get("min_distance", ""),
                    "collision": risk.get("collision", ""),
                    "collision_expected": risk.get("collision_expected", ""),
                    "risk_passed": risk.get("passed", ""),
                }
            )


def _write_background_table(path: Path, report: dict[str, Any]) -> None:
    fieldnames = ["case_id", "terrain", "scenario_name", "background_actor_count", "background_route_behaviors"]
    with path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        for case in report.get("cases", []):
            metrics = case.get("metrics", {})
            writer.writerow(
                {
                    "case_id": case.get("case_id", ""),
                    "terrain": case.get("terrain", ""),
                    "scenario_name": case.get("scenario_name", ""),
                    "background_actor_count": metrics.get("background_actor_count", ""),
                    "background_route_behaviors": ";".join(str(item) for item in metrics.get("background_route_behaviors", [])),
                }
            )


def _copy_sample_visualizations(source: Path, target: Path) -> None:
    target.mkdir(parents=True, exist_ok=True)
    if not source.exists():
        return
    for file_path in source.glob("*.png"):
        shutil.copy2(file_path, target / file_path.name)


def _copy_existing_files(source: Path, target: Path, names: list[str]) -> None:
    target.mkdir(parents=True, exist_ok=True)
    for name in names:
        file_path = source / name
        if file_path.exists():
            shutil.copy2(file_path, target / name)


def _summary_markdown(report: dict[str, Any], files: dict[str, str]) -> str:
    lines = [
        "# RoadSceneAgent Paper Experiment Package",
        "",
        f"- Run ID: `{report.get('run_id', '')}`",
        f"- Total cases: {report.get('total_cases', 0)}",
        f"- Passed cases: {report.get('passed_cases', 0)}",
        f"- Failed cases: {report.get('failed_cases', 0)}",
        f"- Passed rate: {float(report.get('passed_rate', 0.0)):.2%}",
        "",
        "## Included Tables",
        f"- Main benchmark table: `{files.get('main_benchmark_table', '')}`",
        f"- RQ metrics table: `{files.get('rq_metrics_table', '')}`",
        f"- Risk metrics table: `{files.get('risk_metrics_table', '')}`",
        f"- Background metrics table: `{files.get('background_metrics_table', '')}`",
        "",
        "## Terrain Coverage",
    ]
    terrain_board = report.get("terrain_board", {})
    lines.extend(f"- {terrain}: {status}" for terrain, status in terrain_board.items())
    lines.extend(["", "## Scenario Coverage"])
    scenario_board = report.get("scenario_board", {})
    lines.extend(f"- {scenario}: {status}" for scenario, status in scenario_board.items())
    lines.extend(["", "## Figure Samples", f"- `{files.get('sample_visualizations', '')}`"])
    if files.get("figure_catalog"):
        lines.extend(["", "## Selected Paper Figures", f"- `{files['figure_catalog']}`"])
    if files.get("paper_charts"):
        lines.extend(["", "## Paper Charts", f"- `{files['paper_charts']}`"])
    if files.get("ablation_notes"):
        lines.extend(["", "## Ablation Notes", f"- `{files['ablation_notes']}`"])
    if files.get("live_llm_notes"):
        lines.extend(["", "## Live LLM Notes", f"- `{files['live_llm_notes']}`"])
    if files.get("module_contribution_notes"):
        lines.extend(["", "## Module Contribution Notes", f"- `{files['module_contribution_notes']}`"])
    if files.get("module_sensitivity_notes"):
        lines.extend(["", "## Module Sensitivity Notes", f"- `{files['module_sensitivity_notes']}`"])
    if files.get("failure_analysis_notes"):
        lines.extend(["", "## Failure Analysis Notes", f"- `{files['failure_analysis_notes']}`"])
    if files.get("visual_audit_notes"):
        lines.extend(["", "## Visualization Audit Notes", f"- `{files['visual_audit_notes']}`"])
    return "\n".join(lines) + "\n"
