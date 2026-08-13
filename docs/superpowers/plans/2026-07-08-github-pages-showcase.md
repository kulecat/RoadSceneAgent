# GitHub Pages Showcase Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build a static GitHub Pages-ready project homepage that presents RoadSceneAgent's framework figure, 45 generated terrain maps, and 18 selected scenario videos.

**Architecture:** Create a self-contained static site under `docs/github_pages/`. Copy already-generated assets into local `assets/` folders, generate lightweight manifests for terrain/video grouping, and implement a responsive `index.html` with CSS and minimal JavaScript for filtering video groups.

**Tech Stack:** HTML, CSS, vanilla JavaScript, existing PNG/MP4 assets, Python/PIL for copy-and-verify utilities.

---

### Task 1: Inventory Assets

**Files:**
- Read: `outputs/paper_showcase/framework_figure_v2/roadsceneagent_framework_figure.png`
- Read: `outputs/github_map_gallery_v2/maps/`
- Read: `outputs/github_showcase_dual/videos/`
- Read: `outputs/github_showcase_dual/posters/`
- Read: `outputs/github_showcase_dual/manifests/video_catalog.json`

- [ ] **Step 1: Verify framework figure exists**

Run:

```powershell
Test-Path outputs\paper_showcase\framework_figure_v2\roadsceneagent_framework_figure.png
```

Expected: `True`.

- [ ] **Step 2: Verify map count**

Run:

```powershell
Get-ChildItem outputs\github_map_gallery_v2\maps -Recurse -Filter *.png | Measure-Object
```

Expected: `Count = 45`.

- [ ] **Step 3: Verify selected video count**

Run:

```powershell
Get-ChildItem outputs\github_showcase_dual\videos -Recurse -Filter *.mp4 | Measure-Object
```

Expected: `Count = 18`.

### Task 2: Copy Assets

**Files:**
- Create: `docs/github_pages/assets/figures/`
- Create: `docs/github_pages/assets/maps/`
- Create: `docs/github_pages/assets/videos/`
- Create: `docs/github_pages/assets/posters/`
- Create: `docs/github_pages/assets/data/`

- [ ] **Step 1: Copy framework figure**

Copy `roadsceneagent_framework_figure.png` into `docs/github_pages/assets/figures/framework.png`.

- [ ] **Step 2: Copy maps preserving categories**

Copy `outputs/github_map_gallery_v2/maps/<category>/*.png` into `docs/github_pages/assets/maps/<category>/*.png`.

- [ ] **Step 3: Copy videos and posters preserving outcome groups**

Copy `outputs/github_showcase_dual/videos/{collision,near_miss}/*.mp4` into `docs/github_pages/assets/videos/{collision,near_miss}/`.
Copy `outputs/github_showcase_dual/posters/{collision,near_miss}/*.png` into `docs/github_pages/assets/posters/{collision,near_miss}/`.

- [ ] **Step 4: Copy manifests**

Copy `video_catalog.json` and map gallery catalog files into `docs/github_pages/assets/data/`.

### Task 3: Build Static Page

**Files:**
- Create: `docs/github_pages/index.html`
- Create: `docs/github_pages/assets/css/style.css`
- Create: `docs/github_pages/assets/js/main.js`

- [ ] **Step 1: Implement `index.html`**

Include hero, framework figure, video gallery with collision/near-miss groups, map gallery grouped by category, and footer.

- [ ] **Step 2: Implement responsive CSS**

Use a clean academic project-page style: white background, soft blue-gray accents, cards, responsive video/map grids.

- [ ] **Step 3: Implement small JS**

Support toggling video groups without needing external libraries.

### Task 4: Verify Site

**Files:**
- Create: `docs/github_pages/assets/data/site_verification.json`

- [ ] **Step 1: Verify copied file counts**

Expected:

```text
framework figures: >= 1
maps: 45
videos: 18
posters: 18
```

- [ ] **Step 2: Verify HTML references**

Parse `index.html` and check all local `src`/`href` asset paths exist.

- [ ] **Step 3: Save verification report**

Write `docs/github_pages/assets/data/site_verification.json` with counts and errors.
