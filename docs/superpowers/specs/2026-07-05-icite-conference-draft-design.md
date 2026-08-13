# ICITE Conference Draft Design

## Goal

Create an English 8--9 page initial conference manuscript for ICITE 2026 from the verified RoadSceneAgent Chinese long draft, the authoritative experiment archive, and the IOS Press Word template. Preserve a clear boundary between completed evidence and planned traffic-control experiments.

## Format Contract

- Start from `D:/roadscnenagent/IOS-TEMPLATE.docx`; never modify the source template.
- Preserve its A4 single-column page geometry, paragraph styles, caption styles, references style, and equation layout.
- Target 8--9 manuscript pages, within the user-specified 6--10 page range.
- Use English throughout the manuscript.
- Keep clearly marked placeholders for author names, affiliations, ORCID, and corresponding-author details.
- Remove the template's instructional examples and author-background form from the manuscript body.

## Paper Structure

1. Title, authors, abstract, and keywords.
2. Introduction and contributions.
3. Related work.
4. Problem formulation and system overview.
5. Method: map grounding, InteractionGraph, reusable SceneFragments, primitives, interaction-aware timing, resource allocation, and validation.
6. Experiments: benchmark protocol, semantic/map control, composition, trajectory/risk validity, background scaling, ablations, and live-LLM robustness.
7. Qualitative analysis using the approved V3 four-panel figure.
8. Traffic-control-aware extension with three result placeholders only.
9. Limitations and conclusion.
10. References.

## Evidence Contract

Only claims traceable to `outputs/experiments/EXPERIMENT_INDEX.md` and `docs/paper/evidence_matrix.md` are quantitative results. The manuscript may report:

- 9 road-map configurations: 7 base road types and 2 Y-intersection variants;
- 29 representative cases and 29/29 predefined-constraint satisfaction under fixed inputs and mock-LLM;
- 182/182 author-curated structured fields;
- 13/13 target primitives with execution evidence;
- 21/21 tested interactions satisfying temporal semantics;
- controlled background scaling at 0/2/4/6 background actors;
- historical live-LLM success of 54/71 (76.06%).

The manuscript must not claim human-like realism, high-fidelity closed-loop validation, generalization to arbitrary prompts, or 100% live-LLM reliability.

## Figures And Tables

- Figure 1: three-layer RoadSceneAgent architecture.
- Figure 2: approved V3 four-panel progressive showcase from `outputs/paper_showcase/four_way_near_miss_v3/showcase_figure_300dpi.png`.
- Compact tables replace low-density result charts:
  - system representations and module responsibilities;
  - benchmark coverage and principal results;
  - internal baselines/ablations;
  - traffic-control-aware experiment placeholders.

## Traffic-Control Placeholder Contract

The main experiments are described as unsignalized priority control or pre-specified right-of-way. A separate extension subsection defines three planned experiments without reporting results:

1. red-light-running crossing near-miss;
2. permissive/unprotected left-turn conflict;
3. protected-left negative control.

Each row contains the exact label `RESULT PENDING` and empty metric cells. These experiments are excluded from the abstract, contribution claims, principal-results table, and conclusion.

## Verification

- Export the generated DOCX to PDF with Microsoft Word.
- Render every PDF page to PNG and inspect all pages.
- Confirm 6--10 manuscript pages, no clipped text or figures, no broken tables, readable captions, continuous reference numbering, and visible traffic-control placeholders.
- Confirm the V3 figure is used and the source template and existing Word drafts remain unchanged.

