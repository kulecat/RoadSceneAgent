# Module 2: InteractionGraph-driven Semantic Trajectory Generation

Module 2 is rebuilt around this principle:

```text
Full scenario = core dangerous SceneFragment + background SceneFragments
```

It no longer asks an LLM or a one-off skill to draw XY control points. The LLM
may describe roles and interactions, but deterministic code performs skill
retrieval, map binding, primitive execution, timing, validation, and export.

The pipeline uses two description passes. The first pass expands the user
request enough to retrieve or generate a suitable map. After a concrete map is
selected, the second pass sends the selected map summary, route candidates, and
conflict points back to the LLM/rule fallback. Module 2 uses this map-aware
description to build the actor roles and interaction graph.

## Default Pipeline

```text
User Query
-> LLM/rule initial scenario expansion
-> Map-RAG retrieval
-> LLM/rule map-aware scenario refinement
-> ActorRolePlan
-> InteractionGraph
-> SkillRetriever
-> SceneFragment draft planning
-> preliminary ResourceAllocator
-> MapBinding / AnchorPlan
-> Primitive Execution
-> Timing Calibration
-> Interaction-aware Refinement
-> final Resource Check
-> Global Validation
-> Export / Visualization
```

The first implementation supports one core dangerous fragment plus any number
of background fragments. Multiple dangerous fragments in the same scenario are
left for a later phase.

## Core Data

### ActorRolePlan

Separates actors into semantic roles:

- `ego`
- `risk_actor`
- `support_actor`
- `background_actor`
- `pedestrian`
- `cyclist`

This is the first step that prevents background traffic from being mixed into
the core dangerous interaction.

### InteractionGraph

Actors are nodes. Interactions are edges:

```json
{
  "edges": [
    {
      "actors": ["ego", "npc_attack"],
      "interaction_type": "left_turn_vs_straight_conflict",
      "priority": "dangerous",
      "target_ttc": 0.8,
      "target_min_distance": 0.6
    }
  ]
}
```

Skill reuse is driven by these interaction edges, not by road type alone.

### SkillMetadata

Every interaction skill is represented by metadata:

```json
{
  "skill_name": "left_turn_vs_straight_conflict",
  "skill_type": "dangerous_interaction",
  "actor_count": 2,
  "interaction_type": "left_turn_vs_straight_conflict",
  "required_map_conditions": {
    "has_intersection": true,
    "has_left_turn_route": true,
    "has_straight_route": true,
    "has_conflict_point": true
  },
  "required_primitives": ["turn_left", "fast_approach", "route_follow"],
  "status": "executable"
}
```

The `status` field is mandatory:

- `executable`: may generate trajectories.
- `metadata_only`: may be reported but cannot generate fake trajectories.
- `experimental`: available for controlled tests.
- `deprecated`: not used by the default pipeline.

### SceneFragment

A `SceneFragment` is an instantiated interaction skill. It records actors,
occupied region, primitive plan, and timing plan. It is the new reuse unit.

```text
FullScenario
= Dangerous SceneFragment
+ Background SceneFragment 1
+ Background SceneFragment 2
+ ResourceAllocator
+ GlobalValidator
```

## Skill Layers

### Primitive Layer

Primitives are minimal motion generators. They output lane-local/Frenet
motion skeletons or route-following samples, not final scenario logic.

Current primitive registry:

- `lane_keep`
- `route_follow`
- `follow`
- `lane_change`
- `turn_left`
- `turn_right`
- `fast_approach`
- `merge`
- `cut_in`
- `intrusion`
- `accelerate`
- `decelerate`
- `stop_or_yield`
- `recover_to_lane_center`
- `roundabout_enter`
- `roundabout_circulate`
- `roundabout_exit`

### Interaction Skill Layer

These are small reusable interaction fragments.

Executable dangerous skills:

- `left_turn_vs_straight_conflict`
- `turn_vs_straight_collision`
- `lane_change_overtake_risk`

Executable background skills:

- `route_follow_single`
- `safe_following_pair`
- `parallel_cruise_pair`
- `platoon_background`

Metadata-only skills:

- `cut_in_risk`
- `merge_conflict`
- `rear_end_risk`
- `opposite_intrusion`
- `roundabout_merge_conflict`

### Scene Composition Layer

This layer combines fragments into a full scenario:

- `ActorRoleDecomposer`
- `InteractionGraphBuilder`
- `SkillRetriever`
- `BackgroundSkillPlanner`
- `ResourceAllocator`
- `SceneFragmentComposer`
- `GlobalValidator`

## Resource Allocation

The core dangerous fragment reserves its conflict region first. Background
fragments must avoid that region or use a non-overlapping time window.

Reserved region example:

```json
{
  "owner": "frag_core",
  "priority": "core_dangerous",
  "lanes": ["lane_1", "lane_3"],
  "s_range": [20.0, 90.0],
  "time_range": [3.0, 7.0],
  "conflict_points": [[12.0, 8.0]]
}
```

The MVP allocator is conservative: background fragments are delayed or rejected
when they overlap the core dangerous area.

## Timing

Timing is based on interaction semantics:

- `cut_in`: risk actor arrives before ego.
- `lane_change_close_interaction`: risk actor arrives slightly before or near ego.
- `rear_end`: rear actor arrives after the front actor but with higher speed.
- `left_turn_conflict`: actors arrive nearly simultaneously.
- `merge_conflict`: actors overlap at merge point.
- `pedestrian_crossing`: pedestrian enters first, vehicle arrives later.

The optimizer aligns interaction arrival:

```text
t_risk - t_reference = delta_t
```

If any start time becomes negative, the whole scenario timeline is shifted
forward.

## Outputs

Each run writes these debug artifacts:

```text
actor_role_plan.json
map_aware_detailed_scenario_description.json
interaction_graph.json
skill_retrieval_report.json
scene_fragments.json
resource_allocation_report.json
composed_scenario_plan.json
scenario/primitive_composition_plan.json
scenario/AnchorPlan.json
scenario/FrenetPath.json
scenario/XYPath.json
scenario/interaction_timing_policy.json
scenario/trajectory.json
scenario/validation_report.json
scenario/visualization.png
```

These files are intentionally verbose. They show whether a failure comes from
role decomposition, graph construction, skill retrieval, resource allocation,
primitive execution, timing, or validation.

## Current MVP

The default interactive pipeline is already switched to the new architecture.

Implemented end-to-end:

- lane-change overtaking risk on generated clean multi-lane straight roads.
- T-intersection turn-vs-straight conflict with background vehicles through
  primitive composition.

Not yet implemented as executable skills:

- cut-in risk
- merge conflict
- rear-end risk
- opposite intrusion
- roundabout merge conflict

Those remain `metadata_only` until their map binding and primitive plans are
implemented.
