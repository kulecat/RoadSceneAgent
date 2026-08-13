# GitHub Map Gallery V2 Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Produce a richer 9-category map image gallery with prompt-driven geometric variation, especially for four-way intersections and Y-intersections.

**Architecture:** Keep the existing map generator and BEV renderer. Write a prompt bank artifact that records the intended map variation for each slot, generate or reuse map sources, render 45 website-ready PNG cards, and create per-category plus master contact sheets for review.

**Tech Stack:** Python, existing `scripts/generate_synthetic_clean_maps.py`, `roadscene_agent.map_builder.bev_renderer.render_bev`, PIL, JSON manifests.

---

### Task 1: Write Prompt Bank Artifact

**Files:**
- Create generated artifact: `outputs/github_map_gallery_v2/manifests/map_prompt_bank.json`

- [ ] **Step 1: Define nine categories**

Use these category keys:

```text
multi_lane_straight
freeway_mainline
freeway_ramp
four_way_intersection
t_intersection
curve_road
roundabout
y_intersection_120
y_intersection_asymmetric
```

- [ ] **Step 2: Define five prompt records per category**

Each prompt record contains:

```json
{
  "slot": 1,
  "prompt": "Standard orthogonal four-way intersection with balanced approaches.",
  "geometry_constraints": {
    "road_type": "four_way_intersection",
    "bearings_deg": [0, 90, 180, 270],
    "lanes_per_direction": 2,
    "naturalness": 0.05
  }
}
```

- [ ] **Step 3: Verify prompt bank shape**

Run a Python check that every category has exactly five prompts.

Expected: `categories=9`, `prompts=45`, `errors=[]`.

### Task 2: Generate Diverse Map Sources

**Files:**
- Create generated maps under: `outputs/github_map_gallery_v2/source_maps/`

- [ ] **Step 1: Reuse suitable existing maps for stable non-problem categories**

For `multi_lane_straight`, `freeway_mainline`, `freeway_ramp`, `curve_road`, and `roundabout`, use either existing generated maps or fresh generator calls when it improves visual variety.

- [ ] **Step 2: Generate distinct four-way intersections**

Use five different `--four-way-bearings` and lane/naturalness settings:

```text
0,90,180,270
0,82,178,265
5,96,185,278
0,76,190,285
12,104,198,286
```

- [ ] **Step 3: Generate distinct T-intersections**

Use five different `--t-angles` settings:

```text
180,0,90
185,5,112
170,350,72
0,95,205
15,180,285
```

- [ ] **Step 4: Generate distinct equal-angle Y-intersections**

Use five rotated or gently varied equal-angle configurations:

```text
0,120,240
20,140,260
40,160,280
60,180,300
90,210,330
```

- [ ] **Step 5: Generate distinct asymmetric Y-intersections**

Use five visibly different asymmetric angle sets:

```text
0,150,300
0,140,300
0,130,290
10,155,292
350,120,285
```

### Task 3: Render Cards and Contact Sheets

**Files:**
- Create: `outputs/github_map_gallery_v2/maps/<category>/*.png`
- Create: `outputs/github_map_gallery_v2/contact_sheets/*.png`
- Create: `outputs/github_map_gallery_v2/manifests/map_gallery_catalog.json`
- Create: `outputs/github_map_gallery_v2/review/review_index.md`

- [ ] **Step 1: Render raw BEV previews**

Call `render_bev` with:

```python
draw_centerlines=False
draw_lane_dividers=True
draw_direction_arrows=True
draw_medians=True
focus_mode="auto"
```

- [ ] **Step 2: Wrap each raw BEV in a 1920x1080 card**

Each card includes category title, prompt-derived slot label, map id, and road type.

- [ ] **Step 3: Build review contact sheets**

Create one master sheet and one sheet per category using raw BEV thumbnails.

### Task 4: Verify Gallery

**Files:**
- Read: `outputs/github_map_gallery_v2/manifests/map_gallery_catalog.json`
- Write if needed: `outputs/github_map_gallery_v2/manifests/verification_report.json`

- [ ] **Step 1: Verify counts**

Expected:

```text
9 categories
5 cards per category
45 total cards
9 category contact sheets
1 master contact sheet
```

- [ ] **Step 2: Verify image dimensions**

Every card must be `1920x1080`.

- [ ] **Step 3: Visually inspect master contact sheet**

Open `outputs/github_map_gallery_v2/contact_sheets/all_maps_contact_sheet.png` and check that four-way and Y-intersection rows are visibly more diverse than V1.
