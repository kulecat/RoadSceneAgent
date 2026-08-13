# ICITE Paper Introduction and Related-Work Revision Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Produce a new 10-11 page ICITE Word draft with the approved title, compressed revised introduction and related work, 18 consistent references, and the current verified figures and tables.

**Architecture:** Continue using `build_icite_draft.py` as the single deterministic source of the DOCX. Replace only the title, introduction, related-work text, citation numbering, and reference list; preserve the current methodology, experiments, figures, tables, and template unless prose compression is required to meet the page target.

**Tech Stack:** Python, python-docx, OOXML table/header helpers, LibreOffice headless rendering, Poppler/PDF page rendering, pypdf.

---

### Task 1: Replace the title and front-matter prose

**Files:**
- Modify: `docs/paper/icite/build_icite_draft.py`

- [ ] **Step 1: Change the output path and title**

Set the output to `RoadSceneAgent_ICITE_2026_literature_revised_draft.docx` and use the approved title in both core properties and the visible Title paragraph.

- [ ] **Step 2: Replace the introduction**

Use a six-paragraph introduction covering motivation, prior directions, execution-validity gap, framework, fragment-reuse principle, and evidence-bounded evaluation. Retain the four contributions as compact bullets and keep the exact claims `29/29` and `54/71` qualified by their evaluation settings.

- [ ] **Step 3: Check front-matter terminology**

Run:

```powershell
Select-String docs\paper\icite\build_icite_draft.py -Pattern 'InteractionGraph-Driven Reusable|Interaction-Graph-Guided|29/29|54/71'
```

Expected: the old title is absent; the approved title and both bounded result strings are present.

### Task 2: Replace and compress related work

**Files:**
- Modify: `docs/paper/icite/build_icite_draft.py`

- [ ] **Step 1: Create four related-work subsections**

Use these headings: `Scenario specification and simulation benchmarks`, `LLM-based scenario generation`, `Controllable and adversarial traffic generation`, and `Language-guided traffic simulation and positioning`.

- [ ] **Step 2: Integrate RoadSceneAgent positioning**

Place the comparison with learned and language-guided traffic generation at the end of subsection 2.4. Do not create a standalone fifth positioning subsection.

- [ ] **Step 3: Remove duplicated claims**

Keep each cited method's role to one or two sentences and avoid repeating the full RoadSceneAgent pipeline already stated in the introduction.

### Task 3: Expand and validate references

**Files:**
- Modify: `docs/paper/icite/build_icite_draft.py`

- [ ] **Step 1: Replace the reference list with 18 entries**

Use the approved order: SafeBench, CARLA, Scenic, AdvSim, Learning to Collide, SceneGen, TrafficGen, RealGen, ProSim, ChatScene, Text2Scenario, LCTGen, CTG++, SUMO, OpenSCENARIO, CommonRoad, OmniTester, and Generating Critical Scenarios for Testing Automated Driving Systems.

- [ ] **Step 2: Validate citation coverage**

Build the DOCX and extract paragraph text. Confirm that every citation number from 1 through 18 appears in the body or reference list and that no citation exceeds 18.

- [ ] **Step 3: Validate reference count**

Inspect the generated document's `References` style paragraphs and require exactly 18 entries.

### Task 4: Build and compress to the page target

**Files:**
- Modify: `docs/paper/icite/build_icite_draft.py`
- Create: `docs/paper/icite/RoadSceneAgent_ICITE_2026_literature_revised_draft.docx`

- [ ] **Step 1: Build the new DOCX**

Run:

```powershell
& 'C:\Users\HP\.conda\envs\roadsceneagent\python.exe' docs\paper\icite\build_icite_draft.py
```

Expected: exit code 0, three inline figures, and four tables.

- [ ] **Step 2: Render the paper**

Render with `render_docx.py --emit_pdf` into `docs/paper/icite/rendered_literature_revised`.

- [ ] **Step 3: Check page count**

Use pypdf to count pages. Accept 10 or 11 pages. If the count exceeds 11, shorten repeated prose in the introduction, related work, qualitative discussion, and conclusion before changing image or table sizes.

### Task 5: Perform visual and structural QA

**Files:**
- Verify: `docs/paper/icite/RoadSceneAgent_ICITE_2026_literature_revised_draft.docx`
- Verify: `docs/paper/icite/rendered_literature_revised/page-*.png`

- [ ] **Step 1: Inspect every rendered page**

Check all pages for clipping, overlap, broken tables, orphaned captions, missing glyphs, and excessive white gaps.

- [ ] **Step 2: Verify embedded assets and structure**

Require three embedded figure hashes matching the source PNG files, four tables with repeated header rows, 18 references, one Figure 2 caption, one Figure 3 caption, and no `TBD`, `RESULT PENDING`, or `PLACEHOLDER` text.

- [ ] **Step 3: Verify evidence boundaries**

Search the final text and confirm it does not claim human-driving realism, high-fidelity closed-loop validation, independent-test generalization, or signal control for the original 29 cases.

- [ ] **Step 4: Deliver only the final DOCX**

Provide the new Word file without overwriting or linking the previous drafts or QA intermediates.
