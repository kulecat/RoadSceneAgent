# Experiment Completion Audit Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build a machine-readable audit that proves which experiments in `deep-research-report.md` are complete, partial, or missing, and identifies the next highest-value experiments.

**Architecture:** Add a focused validator under `roadscene_agent.validation_benchmark` that checks the authoritative experiment folders rather than trusting narrative claims. It emits JSON, CSV, and Markdown outputs, and the paper package copies those outputs into its notes directory.

**Tech Stack:** Python, Pydantic, pathlib, csv, pytest.

---

### Task 1: Define Requirement-Level Completion Audit

**Files:**
- Create: `roadscene_agent/validation_benchmark/completion_audit.py`
- Modify: `roadscene_agent/validation_benchmark/__init__.py`
- Test: `tests/test_validation_benchmark.py`

- [ ] **Step 1: Write a failing test for complete, partial, and missing evidence states**

Create a temporary experiment tree containing a full benchmark, map ablation, evidence-only module sensitivity, and visual integrity audit. Assert that deterministic benchmark coverage is `complete`, strict module disable-run ablation is `partial`, and semantic human-label accuracy is `missing`.

- [ ] **Step 2: Run the focused test and verify it fails because the audit API does not exist**

Run: `python -m pytest tests/test_validation_benchmark.py -k completion_audit -q`

Expected: collection failure for the missing `completion_audit` module or missing symbols.

- [ ] **Step 3: Implement the requirement registry and evidence evaluators**

Define `ExperimentRequirement`, `ExperimentCompletionReport`, `audit_experiment_completion(...)`, and `write_experiment_completion_outputs(...)`. Every requirement records RQ, claim, required evidence, observed evidence, status, evidence strength, and recommended next action.

- [ ] **Step 4: Run the focused test and verify it passes**

Run: `python -m pytest tests/test_validation_benchmark.py -k completion_audit -q`

Expected: all completion-audit tests pass.

### Task 2: Archive the Audit with the Paper Package

**Files:**
- Modify: `roadscene_agent/validation_benchmark/paper_package.py`
- Test: `tests/test_validation_benchmark.py`

- [ ] **Step 1: Write a failing test for copying completion-audit outputs**

Extend the paper-package fixture with `completion_audit_root` and assert the generated manifest includes `completion_audit_notes`.

- [ ] **Step 2: Run the focused test and verify the manifest assertion fails**

Run: `python -m pytest tests/test_validation_benchmark.py -k paper_package -q`

Expected: failure because `completion_audit_root` is not accepted.

- [ ] **Step 3: Add optional completion-audit packaging**

Copy `experiment_completion_report.json`, `experiment_completion_matrix.csv`, and `experiment_completion_summary.md` into `notes/completion_audit/` and expose the path in the package manifest.

- [ ] **Step 4: Run the focused paper-package test**

Run: `python -m pytest tests/test_validation_benchmark.py -k paper_package -q`

Expected: pass.

### Task 3: Generate Current-State Audit and Update Documentation

**Files:**
- Create: `outputs/experiments/completion_audit_v1/*`
- Modify: `deep-research-report.md`
- Refresh: `outputs/experiments/paper_ready_v1/*`

- [ ] **Step 1: Run the audit against current authoritative experiment roots**

Use `full_mock_v3`, `ablation_v1`, `module_contribution_v1`, `module_sensitivity_v1`, `visual_audit_v1`, `failure_analysis_v1`, `figure_catalog_v1`, and `paper_charts_v1`.

- [ ] **Step 2: Inspect every partial/missing item and rank follow-up work**

The summary must distinguish strict rerun experiments from post-hoc artifact gates and automated image integrity checks from human readability assessment.

- [ ] **Step 3: Add the audited status and evidence paths to the research report**

Document achieved results and unresolved experiments without overstating completeness.

- [ ] **Step 4: Rebuild `paper_ready_v1` with completion-audit notes**

Ensure the package manifest points to the new audit outputs.

### Task 4: Verification

**Files:**
- Verify: `tests/test_validation_benchmark.py`
- Verify: relevant pipeline and trajectory tests

- [ ] **Step 1: Run validation-benchmark tests**

Run: `python -m pytest tests/test_validation_benchmark.py -q`

- [ ] **Step 2: Run the relevant project regression suite**

Run: `python -m pytest tests/test_llm_pipeline.py tests/test_validation_benchmark.py tests/test_semantic_trajectory_generation.py tests/test_synthetic_clean_maps.py -q`

- [ ] **Step 3: Inspect the generated audit files**

Confirm JSON/CSV/Markdown agree on counts and that no `partial` or `missing` requirement is described as complete.
