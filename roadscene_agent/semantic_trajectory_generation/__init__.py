"""Semantic trajectory generation module.

The default module-2 pipeline is InteractionGraph -> SceneFragment ->
Primitive execution -> Timing -> Validation. Import concrete entrypoints from
``roadscene_agent.semantic_trajectory_generation.reuse`` to avoid package-level
circular imports with LLM schemas.
"""

__all__: list[str] = []
