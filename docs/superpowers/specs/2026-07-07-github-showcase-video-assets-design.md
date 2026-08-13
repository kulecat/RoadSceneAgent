# GitHub Showcase Video Assets Design

## Goal

Produce a first review batch of nine publication-style scenario videos, one for each RoadSceneAgent road-map configuration. The videos prioritize visual clarity and interaction readability while retaining basic motion and map plausibility. Website layout and the 45-image map gallery are deferred until the video style is approved.

## Scenario Set

1. Multi-lane straight: lane-change/overtake near-miss.
2. Freeway mainline: adjacent-vehicle cut-in.
3. Freeway ramp: ramp merge conflict.
4. Four-way intersection: left-turn versus opposing-through near-miss.
5. T-intersection: turning versus cross-traffic conflict.
6. Curve road: mild opposite-direction intrusion.
7. Roundabout: exit cut-in.
8. Equal-angle 120-degree Y-intersection: branch-turn crossing.
9. Asymmetric Y-intersection: oblique close interaction.

## Rendering Style

- Show only the final dynamic interaction; do not replay the four-stage generation pipeline.
- Reuse the four-panel figure's complete BEV road surface, lane-direction arrows, and restrained annotation style.
- Use blue for ego, red or deep orange-red for the core risk actor, and muted gray-green for background vehicles.
- Draw vehicle rectangles with heading, a short fading trajectory trail, and a small interaction marker where useful.
- Keep the map dominant. Place compact title and metric boxes in reserved margins so they do not cover the road.
- Display only measured values. If TTC or minimum distance is not appropriate, use a semantic event label instead of inventing a metric.
- Export approximately 10-12 second, 1920x1080, H.264 MP4 videos plus matching PNG posters.

## Candidate and Tuning Workflow

For each road configuration, reuse a strong existing benchmark case when available. Generate several deterministic presentation variants by adjusting only showcase-safe parameters such as initial spacing, start-time offset, speed profile, background timing, camera framing, and annotation density. Rank variants using trajectory smoothness, road utilization, interaction visibility, actor separation, and label occlusion. Select one candidate per configuration for the first review batch.

Manual or programmatic tuning is allowed. Every selected video records the source case, seed, changed parameters, measured risk values, and validation summary so that later revisions remain traceable.

## Minimum Plausibility Gate

The first review batch is visual showcase material rather than a new quantitative benchmark. It does not need to satisfy every strict benchmark threshold, but it must satisfy these minimum conditions:

- no reverse driving, wrong-way route traversal, teleportation, or discontinuous paths;
- trajectories remain visibly aligned with drivable road regions;
- actor initial positions and motion are not unnaturally synchronized;
- background actors use varied actions and do not obscure the core interaction;
- the highlighted interaction is clearly visible in the camera frame;
- displayed metrics are computed from the rendered timed trajectories;
- variants that do not pass the full benchmark are labeled `showcase_demo` in the manifest and are not used as quantitative paper evidence.

## Outputs

```text
outputs/github_showcase/
  videos/
    candidates/<road_configuration>/
    selected/
  posters/
  manifests/
    video_catalog.json
    selection_report.json
  review/
    contact_sheet.png
    review_index.md
```

Each selected video has a stable identifier, MP4 path, poster path, source scenario, map ID, actor roles, interaction type, duration, measured metrics, tuning parameters, and validation status.

## Review Loop

The first delivery contains nine selected MP4 files, nine posters, one contact sheet, and the manifest. The user reviews the videos and identifies weak cases. Only rejected cases are regenerated or retuned in the next iteration. The website and five-map-per-category gallery begin after this visual style is accepted.

## Acceptance Criteria

1. Nine MP4 videos exist and open successfully.
2. Every road-map configuration is represented exactly once.
3. All videos use the same color, typography, vehicle, trail, and annotation system.
4. No annotation box obscures the core road or interaction.
5. Minimum plausibility checks pass for all selected videos.
6. Every displayed numerical metric matches the corresponding manifest value.
7. Posters and the contact sheet make the nine cases easy to compare before website construction.
