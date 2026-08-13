"""Scoring helpers for road map retrieval."""

from __future__ import annotations

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from roadscene_agent.road_rag.map_database import MapRecord
from roadscene_agent.road_rag.schemas import RetrievalScore, ScenarioQuery


def ratio_score(matched: int, total: int) -> float:
    if total == 0:
        return 1.0
    return max(0.0, min(1.0, matched / total))


def tag_score(query: ScenarioQuery, record: MapRecord) -> float:
    required = set(query.required_tags)
    if not required:
        return 1.0
    available = set(record.map_info.tags)
    return ratio_score(len(required & available), len(required))


def topology_score(query: ScenarioQuery, record: MapRecord) -> float:
    if not query.required_topology:
        return 1.0
    matched = 0
    for key, expected in query.required_topology.items():
        if record.map_info.topology.get(key) == expected:
            matched += 1
    return ratio_score(matched, len(query.required_topology))


def semantic_score(query: ScenarioQuery, record: MapRecord) -> float:
    query_text = query.expanded_text()
    map_text = record.map_info.retrieval_text()
    if not query_text.strip() or not map_text.strip():
        return 0.0

    try:
        vectorizer = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 4))
        matrix = vectorizer.fit_transform([query_text, map_text])
        return float(cosine_similarity(matrix[0], matrix[1])[0, 0])
    except ValueError:
        return 0.0


def map_quality_score(record: MapRecord) -> float:
    lanes = record.map_info.lanes
    if not lanes:
        return 0.0

    with_centerline = sum(1 for lane in lanes if len(lane.centerline) >= 2)
    with_boundaries = sum(1 for lane in lanes if lane.boundary_left and lane.boundary_right)
    has_routes = 1 if record.map_info.route_templates else 0
    has_graph = 1 if record.map_info.lane_graph.nodes and record.map_info.lane_graph.edges else 0

    return (
        0.45 * ratio_score(with_centerline, len(lanes))
        + 0.25 * ratio_score(with_boundaries, len(lanes))
        + 0.15 * has_routes
        + 0.15 * has_graph
    )


def combined_score(
    query: ScenarioQuery,
    record: MapRecord,
    route_feasibility: float,
) -> RetrievalScore:
    topology = topology_score(query, record)
    tags = tag_score(query, record)
    semantic = semantic_score(query, record)
    quality = map_quality_score(record)
    total = (
        0.35 * topology
        + 0.25 * tags
        + 0.20 * semantic
        + 0.15 * route_feasibility
        + 0.05 * quality
    )
    return RetrievalScore(
        total=round(total, 6),
        topology=round(topology, 6),
        tags=round(tags, 6),
        semantic=round(semantic, 6),
        route_feasibility=round(route_feasibility, 6),
        map_quality=round(quality, 6),
    )
