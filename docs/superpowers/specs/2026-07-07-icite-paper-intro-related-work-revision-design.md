# ICITE Paper Introduction and Related-Work Revision Design

## Goal

Create a new ICITE Word draft using the approved title, expanded literature coverage, and revised introduction/related work while preserving the current figures, tables, experimental claims, and evidence boundaries. The rendered paper should remain approximately 10-11 pages.

## Title

`RoadSceneAgent: Interaction-Graph-Guided Trajectory-Level Scenario Generation for Autonomous Driving Testing`

## Content Strategy

- Replace the current introduction with a compressed six-paragraph version covering motivation, research landscape, execution-validity gap, RoadSceneAgent, fragment-reuse principle, and evidence-bounded evaluation.
- Keep the four contributions as a compact bullet list.
- Organize related work into four subsections: scenario specification and benchmarks; LLM-based scenario generation; controllable/adversarial traffic generation; language-guided traffic simulation and positioning.
- Integrate the proposed RoadSceneAgent positioning into the fourth subsection instead of retaining a separate fifth subsection.
- Expand the reference list from 10 to 18 entries and update all in-text numbering consistently.
- Remove repeated explanations from later methodology, qualitative analysis, and conclusion only where the same claim is already established in the revised introduction.

## Evidence Boundaries

- Retain the fixed-input mock-LLM result as 29/29 predefined-constraint satisfaction, not general parsing accuracy.
- Retain historical live-LLM performance as 54/71.
- Keep the three fixed-window signal-control experiments separate from the 29-case benchmark.
- Do not claim human-driving realism, high-fidelity closed-loop simulation, or independent-test generalization.

## Layout Contract

- Preserve the current system architecture figure, horizontal four-panel qualitative figure, compact S1-S3 signal figure, and four tables.
- Preserve the ICITE template and existing figure/table styling.
- Generate a new DOCX without overwriting previous drafts.
- Target 10-11 rendered pages. If the paper exceeds 11 pages, compress prose before reducing figure or table readability.

## Verification

- Render every page to PNG and visually inspect all pages.
- Confirm no clipping, overlap, orphaned captions, broken tables, or missing references.
- Confirm 18 references, three embedded figures, four tables, and no placeholder text.
- Confirm all citation numbers used in the body resolve to the final reference list.
