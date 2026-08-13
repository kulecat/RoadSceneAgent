# Deprecated Module 2 Notes

This document used to describe the old scenario-level skill demo pipeline.
That pipeline has been retired.

The active module-2 design is now:

```text
ActorRolePlan
-> InteractionGraph
-> SkillMetadata retrieval
-> SceneFragment planning
-> Resource allocation
-> Primitive execution
-> Timing / Validation / Export
```

Use the new document instead:

```text
docs/module2_semantic_trajectory_generation.md
```

The old dedicated scenario skills such as `opposite_curve_intrusion` and
`right_turn_rear_end_intersection` are no longer default generation routes.
Their useful low-level ideas should be reintroduced only as executable
Interaction Skill metadata plus primitive composition.
