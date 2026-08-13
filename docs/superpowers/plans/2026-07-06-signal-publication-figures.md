# Signal-Control Supplementary Publication Figures Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Generate three publication-ready traffic-signal experiment figures from the existing S1, S2, and S3 artifacts.

**Architecture:** Add an isolated native-SVG renderer that loads the signal experiment schemas, renders the shared BEV map and trajectories, and applies case-specific semantic and metric overlays. Export SVG, PDF, 300-DPI PNG, and reduced previews without changing experiment data or Word files.

**Tech Stack:** Python 3.11, native SVG, Pillow, Microsoft Edge headless export, existing RoadSceneAgent schemas, pytest.

---

### Task 1: Lock data and visual contracts

**Files:**
- Create: `tests/test_signal_publication_figures.py`
- Create: `roadscene_agent/paper_showcase/signal_publication_figures.py`

- [ ] Write failing tests for the three case IDs, authoritative metrics, fixed canvas size, stop lines, signal states, and case-specific labels.
- [ ] Run the tests and confirm failure because the renderer is absent.
- [ ] Add case loading and native SVG construction.
- [ ] Re-run tests and confirm the contracts pass.

### Task 2: Export and visual iteration

**Files:**
- Modify: `roadscene_agent/paper_showcase/signal_publication_figures.py`
- Generate: `outputs/paper_showcase/traffic_signal_supplement/*`

- [ ] Add failing export tests for SVG, PDF, 300-DPI PNG, and reduced preview.
- [ ] Implement deterministic export and verification reports.
- [ ] Inspect all full-size figures and previews, then adjust only styling and annotation placement.
- [ ] Run signal renderer tests and traffic-control regression tests.

