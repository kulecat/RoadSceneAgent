"""Publication showcase generation for RoadSceneAgent."""

from .models import ShowcaseArtifacts, ShowcaseSearchConfig
from .pipeline import search_showcase_master


def render_publication_figure(*args, **kwargs):
    """Lazily load the optional publication renderer."""

    from .publication_figure import render_publication_figure as render

    return render(*args, **kwargs)

__all__ = [
    "ShowcaseArtifacts",
    "ShowcaseSearchConfig",
    "render_publication_figure",
    "search_showcase_master",
]
