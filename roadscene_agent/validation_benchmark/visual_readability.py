"""Structured manual readability audit for trajectory visualizations."""

from __future__ import annotations

import csv
from pathlib import Path

from pydantic import BaseModel, Field


class VisualReadabilityRating(BaseModel):
    image_path: str
    terrain: str
    view_type: str
    lane_direction: int = Field(ge=1, le=5)
    road_boundary: int = Field(ge=1, le=5)
    actor_color: int = Field(ge=1, le=5)
    temporal_readability: int = Field(ge=1, le=5)
    risk_annotation: int = Field(ge=1, le=5)
    clutter_control: int = Field(ge=1, le=5)
    semantic_plausibility: int = Field(ge=1, le=5)
    notes: str = ""

    def score(self) -> float:
        values = [
            self.lane_direction,
            self.road_boundary,
            self.actor_color,
            self.temporal_readability,
            self.risk_annotation,
            self.clutter_control,
            self.semantic_plausibility,
        ]
        return round(sum(values) / len(values), 6)


class VisualReadabilityReport(BaseModel):
    reviewer: str
    author_confirmed: bool
    rated_images: int
    passed_images: int
    pass_rate: float
    mean_score: float
    criterion_means: dict[str, float]
    ratings: list[VisualReadabilityRating]
    protocol: list[str]


def build_visual_readability_report(
    ratings: list[VisualReadabilityRating],
    *,
    reviewer: str,
    author_confirmed: bool,
) -> VisualReadabilityReport:
    criteria = [
        "lane_direction",
        "road_boundary",
        "actor_color",
        "temporal_readability",
        "risk_annotation",
        "clutter_control",
        "semantic_plausibility",
    ]
    passed = sum(
        rating.score() >= 4.0 and all(getattr(rating, criterion) >= 3 for criterion in criteria)
        for rating in ratings
    )
    criterion_means = {
        criterion: round(sum(getattr(rating, criterion) for rating in ratings) / len(ratings), 6)
        if ratings
        else 0.0
        for criterion in criteria
    }
    return VisualReadabilityReport(
        reviewer=reviewer,
        author_confirmed=author_confirmed,
        rated_images=len(ratings),
        passed_images=passed,
        pass_rate=round(passed / len(ratings), 6) if ratings else 0.0,
        mean_score=round(sum(rating.score() for rating in ratings) / len(ratings), 6) if ratings else 0.0,
        criterion_means=criterion_means,
        ratings=ratings,
        protocol=[
            "Score every criterion from 1 (unreadable/invalid) to 5 (clear and publication-ready).",
            "An image passes when its mean is at least 4.0 and no criterion is below 3.",
            "Author confirmation must remain false for assistant pre-audits and true only after author review.",
        ],
    )


def write_visual_readability_outputs(
    output_dir: str | Path,
    report: VisualReadabilityReport,
) -> None:
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    (output / "human_visual_audit_report.json").write_text(
        report.model_dump_json(indent=2), encoding="utf-8"
    )
    with (output / "visual_readability_matrix.csv").open("w", encoding="utf-8", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(
            [
                "image_path",
                "terrain",
                "view_type",
                "lane_direction",
                "road_boundary",
                "actor_color",
                "temporal_readability",
                "risk_annotation",
                "clutter_control",
                "semantic_plausibility",
                "mean_score",
                "notes",
            ]
        )
        for item in report.ratings:
            writer.writerow(
                [
                    item.image_path,
                    item.terrain,
                    item.view_type,
                    item.lane_direction,
                    item.road_boundary,
                    item.actor_color,
                    item.temporal_readability,
                    item.risk_annotation,
                    item.clutter_control,
                    item.semantic_plausibility,
                    item.score(),
                    item.notes,
                ]
            )
    (output / "visual_readability_summary.md").write_text(_summary(report), encoding="utf-8")


def _summary(report: VisualReadabilityReport) -> str:
    lines = [
        "# Visual Readability Audit",
        "",
        f"- Reviewer: `{report.reviewer}`",
        f"- Author confirmed: {report.author_confirmed}",
        f"- Rated images: {report.rated_images}",
        f"- Passed: {report.passed_images}/{report.rated_images} ({report.pass_rate:.2%})",
        f"- Mean score: {report.mean_score:.2f}/5",
        "",
        "| Criterion | Mean score |",
        "| --- | ---: |",
    ]
    for name, value in report.criterion_means.items():
        lines.append(f"| {name} | {value:.2f} |")
    lines.append("")
    if not report.author_confirmed:
        lines.append("This is an assistant pre-audit and must not be reported as a human study until the author confirms it.")
        lines.append("")
    return "\n".join(lines)
