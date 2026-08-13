# ICITE Conference Draft Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Produce and visually verify an ICITE-formatted English RoadSceneAgent conference draft using the IOS Press template and the approved V3 showcase figure.

**Architecture:** A focused Python document builder copies the source template, removes sample content, inserts evidence-bounded manuscript text, tables, equations, and figures using existing IOS styles, and saves a new DOCX. Microsoft Word exports the DOCX to PDF; PyMuPDF renders the PDF for page-by-page visual QA.

**Tech Stack:** Python 3.11, python-docx, Microsoft Word COM automation, PyMuPDF, IOS Press DOCX template.

---

### Task 1: Freeze Manuscript Inputs

**Files:**
- Read: `D:/roadscnenagent/ICITE-cfp.pdf`
- Read: `D:/roadscnenagent/IOS-TEMPLATE.docx`
- Read: `docs/paper/roadsceneagent_zh_draft.md`
- Read: `docs/paper/evidence_matrix.md`
- Read: `outputs/experiments/EXPERIMENT_INDEX.md`
- Read: `outputs/paper_showcase/four_way_near_miss_v3/showcase_figure_300dpi.png`

- [x] Record template page geometry, styles, and required front matter.
- [x] Record all quantitative claims allowed by the evidence matrix.
- [x] Record the V3 figure path and verified risk metrics.

### Task 2: Build The ICITE Manuscript

**Files:**
- Create: `docs/paper/icite/build_icite_draft.py`
- Create: `docs/paper/icite/RoadSceneAgent_ICITE_2026_initial_draft.docx`

- [x] Copy the IOS template to the output path without altering the original.
- [x] Replace template examples with English title, author placeholders, abstract, keywords, numbered sections, tables, equations, figures, and references.
- [x] Insert `docs/paper/figures/system_architecture.png` as Figure 1.
- [x] Insert the approved V3 `showcase_figure_300dpi.png` as Figure 2.
- [x] Add a traffic-control-aware extension table with three `RESULT PENDING` rows and no invented results.
- [x] Save the new DOCX and report its paragraph, table, figure, and section counts.

### Task 3: Export And Render

**Files:**
- Create: `docs/paper/icite/rendered/RoadSceneAgent_ICITE_2026_initial_draft.pdf`
- Create: `docs/paper/icite/rendered/page_*.png`

- [x] Export the DOCX through Microsoft Word to PDF.
- [x] Render every PDF page at 150 DPI with PyMuPDF.
- [x] Count pages and confirm the result is within 6--10 pages.

### Task 4: Visual And Content QA

**Files:**
- Create: `docs/paper/icite/verification_report.json`

- [x] Inspect every rendered page for clipping, overlap, blank pages, broken tables, and unreadable figures.
- [x] Search extracted PDF text for all required evidence values and all prohibited overclaims.
- [x] Confirm the three traffic-control experiments are present only as pending placeholders.
- [x] Confirm the V3 four-panel caption and near-miss metrics match the frozen source.
- [x] Iterate the builder and repeat export/render until the layout passes.
