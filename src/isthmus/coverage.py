"""Score lexical and semantic support for query requirements across retrieved chunks."""

from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping

from isthmus.embeddings import normalized_cosine_similarity
from isthmus.models import PARTIAL, Chunk, QueryPlan, QueryRequirement
from isthmus.query import terms


SUFFICIENT = 0.72
# Normalized cosine similarity is (cos + 1) / 2, so unrelated text already scores about 0.5.
SEMANTIC_FLOOR = 0.55
SEMANTIC_CEILING = 0.80


def requirement_score(
    requirement: QueryRequirement,
    chunk: Chunk,
    semantic_similarity: float | None = None,
    topic_terms: frozenset[str] = frozenset(),
) -> float:
    """Combine lexical and semantic evidence scores for one requirement and chunk."""
    if not requirement.terms:
        return 0.0
    content_terms = terms(chunk.content)
    matches = len(requirement.terms & content_terms)
    if requirement.id == "exceptions":
        lexical = float(matches > 0)
    else:
        lexical = matches / len(requirement.terms)
    if semantic_similarity is None:
        score = lexical
    else:
        semantic = (semantic_similarity - SEMANTIC_FLOOR) / (SEMANTIC_CEILING - SEMANTIC_FLOOR)
        score = 0.65 * max(0.0, min(1.0, semantic)) + 0.35 * lexical
    if requirement.id == "exceptions":
        topic_matches = len(topic_terms & content_terms)
        if matches == 0 or topic_matches < min(2, len(topic_terms)) or not topic_terms:
            return min(score, PARTIAL)
        return score
    # The caps and the paraphrase floor must never make more lexical matches score lower.
    if len(requirement.terms) >= 2 and matches <= 1:
        score = min(score, PARTIAL)
    if semantic_similarity is not None and semantic_similarity >= 0.90 and len(content_terms) >= 3:
        score = max(score, semantic_similarity * 0.85)
    return score


def aggregate_coverage(
    plan: QueryPlan,
    chunks: Iterable[Chunk],
    score_chunk: Callable[[Chunk], Mapping[str, float]],
) -> dict[str, float]:
    """Keep each requirement?s highest score across a set of chunks."""
    scores = {requirement.id: 0.0 for requirement in plan.requirements}
    for chunk in chunks:
        for requirement_id, score in score_chunk(chunk).items():
            scores[requirement_id] = max(scores[requirement_id], score)
    return scores


def semantic_scores(
    plan: QueryPlan,
    chunk: Chunk,
    vectors: Mapping[str, tuple[float, ...]],
) -> dict[str, float]:
    """Score a chunk against every query requirement using its embedding."""
    topic_terms = frozenset().union(
        *(requirement.terms for requirement in plan.requirements if requirement.id != "exceptions")
    )
    return {
        requirement.id: requirement_score(
            requirement,
            chunk,
            normalized_cosine_similarity(vectors[requirement.id], chunk.embedding),
            topic_terms,
        )
        for requirement in plan.requirements
    }


def coverage_status(score: float) -> str:
    """Map a numeric support score to sufficient, partial, or insufficient."""
    if score >= SUFFICIENT:
        return "sufficient"
    if score >= PARTIAL:
        return "partial"
    return "insufficient"
