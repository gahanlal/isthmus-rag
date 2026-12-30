"""Coordinate query planning, retrieval, graph expansion, evidence selection, and coverage."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass, replace
import logging
from typing import Literal

from isthmus.coverage import aggregate_coverage, coverage_status, semantic_scores
from isthmus.context import budget_neighborhoods
from isthmus.embeddings import count_tokens, embed_many, normalize_vector, split_to_token_limit, token_limit
from isthmus.graph import AdaptiveGraphRetriever, TraversalConfig
from isthmus.index import InMemoryIndex
from isthmus.models import (
    PARTIAL,
    Chunk,
    DocumentAssessment,
    EvidencePackage,
    QueryPlan,
    RetrievalResult,
    SearchHit,
)
from isthmus.query import QueryPlanner, planner_from_environment, understand_query
from isthmus.selection import (
    SectorSelector,
    discover_documents,
    diversify_hits,
    rerank_documents,
    score_sectors,
    select_sectors,
)
from openai import OpenAIError

logger = logging.getLogger(__name__)


@dataclass(frozen=True, slots=True)
class PipelineConfig:
    global_top_k: int = 30
    sector_threshold: float = 0.75
    fallback_sector_margin: float = 0.10
    candidate_document_pool: int = 5
    fallback_document_pool: int = 10
    target_documents: int = 3
    max_selected_documents: int = 5
    document_selection_policy: Literal[
        "fixed_target",
        "marginal_coverage",
        "retrieval_rank",
        "retrieval_evidence",
    ] = "marginal_coverage"
    minimum_marginal_coverage: float = 0.05
    document_relevance_margin: float | None = 0.03
    context_selection_policy: Literal[
        "marginal_gain",
        "marginal_gain_per_token",
    ] = "marginal_gain"
    global_token_budget: int = 4500
    traversal: TraversalConfig = TraversalConfig()
    retrieval_mode: Literal["hybrid", "vector"] = "hybrid"
    long_query_strategy: Literal["error", "segment"] = "error"
    document_diversity: bool = False
    context_packing_policy: Literal["neighborhood", "seed_first"] = "neighborhood"
    retrieval_strategy: Literal["graph", "document_first"] = "graph"


class Isthmus:
    """Orchestrates global retrieval through document-level evidence selection."""

    def __init__(
        self,
        index: InMemoryIndex,
        config: PipelineConfig | None = None,
        query_planner: QueryPlanner | None = None,
        sector_selector: SectorSelector | None = None,
    ) -> None:
        """Store the index, configuration, planner, and optional sector selector."""
        self.index = index
        self.config = config or PipelineConfig()
        self.query_planner = query_planner if query_planner is not None else planner_from_environment()
        self.sector_selector = sector_selector
        self._graph_retriever: AdaptiveGraphRetriever | None = None
        self._graph_index_version = -1

    def query(
        self,
        text: str,
        *,
        query_vector: tuple[float, ...] | None = None,
        global_hits: tuple[SearchHit, ...] | None = None,
        evidence_budget: int | None = None,
        evidence_token_count: Callable[[tuple[Chunk, ...]], int] | None = None,
    ) -> RetrievalResult:
        """Plan a query, retrieve and expand candidates, select evidence, and compute coverage."""
        if (evidence_budget is None) != (evidence_token_count is None):
            raise ValueError("Provide both evidence_budget and evidence_token_count, or neither.")
        if self.config.retrieval_strategy not in ("graph", "document_first"):
            raise ValueError(f"Unknown retrieval strategy: {self.config.retrieval_strategy}")
        plan = self.query_planner.plan(text) if self.query_planner else understand_query(text)
        if self.config.long_query_strategy not in ("error", "segment"):
            raise ValueError(f"Unknown long-query strategy: {self.config.long_query_strategy}")
        budget = token_limit(self.index.embedding_provider) if self.config.long_query_strategy == "segment" else None
        if self.config.long_query_strategy == "segment" and budget is None:
            raise ValueError("Segmented long-query handling requires a token-aware embedding provider.")
        query_segments: tuple[tuple[float, ...], ...] = ()
        if query_vector is None:
            if budget is not None and count_tokens(budget[0], text) > budget[1]:
                query_vector, query_segments = self._embed_segments(text, budget)
            else:
                query_vector = self.index.embed_query(text)
        requirement_vectors = {
            requirement.id: query_vector
            for requirement in plan.requirements
            if requirement.description == plan.original_query
        }
        additional = [
            requirement for requirement in plan.requirements
            if requirement.id not in requirement_vectors
        ]
        long_requirements = []
        if budget is not None:
            long_requirements = [
                requirement for requirement in additional
                if count_tokens(budget[0], requirement.description) > budget[1]
            ]
            long_ids = {requirement.id for requirement in long_requirements}
            additional = [requirement for requirement in additional if requirement.id not in long_ids]
        if additional:
            vectors = embed_many(
                self.index.embedding_provider,
                [requirement.description for requirement in additional],
            )
            requirement_vectors.update(
                (requirement.id, normalize_vector(vector))
                for requirement, vector in zip(additional, vectors)
            )
        for requirement in long_requirements:
            assert budget is not None
            requirement_vectors[requirement.id], _ = self._embed_segments(requirement.description, budget)
        hits = global_hits
        if hits is None:
            search_limit = self.config.global_top_k * (3 if self.config.document_diversity else 1)
            dense_hits = self._fuse_segment_hits(query_segments, query_vector, search_limit) if query_segments else None
            if self.config.retrieval_mode == "hybrid":
                if dense_hits is None:
                    hits = self.index.search_hybrid(text, limit=search_limit, query_vector=query_vector)
                else:
                    hits = self.index.search_hybrid(
                        text, limit=search_limit, query_vector=query_vector, dense_hits=dense_hits
                    )
            elif self.config.retrieval_mode == "vector":
                hits = dense_hits if dense_hits is not None else self.index.search_by_vector(
                    query_vector, limit=search_limit
                )
            else:
                raise ValueError(
                    f"Unknown retrieval mode: {self.config.retrieval_mode}"
                )
        if self.config.document_diversity:
            hits = diversify_hits(hits, self.config.global_top_k)
        if self.config.retrieval_strategy == "document_first":
            result = self._document_first(text, plan, hits, query_vector, query_segments, requirement_vectors)
            return self._apply_budget(result, requirement_vectors, evidence_budget, evidence_token_count)
        sector_scores = score_sectors(hits)
        heuristic_sectors = select_sectors(
            sector_scores,
            threshold=self.config.sector_threshold,
            fallback_margin=self.config.fallback_sector_margin,
        )
        selected_sectors = heuristic_sectors
        if self.sector_selector is not None:
            try:
                selected_sectors = self.sector_selector.select(
                    plan.original_query,
                    sector_scores,
                    heuristic_sectors,
                )
            except (ValueError, OpenAIError) as error:
                logger.warning(
                    "Sector selector failed; using similarity-based selection: %s",
                    type(error).__name__,
                )
        candidate_documents = discover_documents(
            hits,
            selected_sectors,
            limit=self.config.candidate_document_pool,
        )
        hit_groups: dict[str, list[SearchHit]] = {}
        for hit in hits:
            hit_groups.setdefault(hit.chunk.document_id, []).append(hit)

        graph_retriever = self._get_graph_retriever()
        similarity = lambda _query, chunk: self.index.similarity_to_vector(
            query_vector,
            chunk,
        )
        requirement_similarity = lambda chunk: semantic_scores(plan, chunk, requirement_vectors)
        expansion_order = []
        packages: list[EvidencePackage] = []
        for document_id in candidate_documents:
            expansion_order.append(document_id)
            packages.append(
                graph_retriever.retrieve(
                    document_id,
                    plan,
                    hit_groups[document_id],
                    similarity=similarity,
                    score_requirements=requirement_similarity,
                )
            )

        selected_documents, assessments = rerank_documents(
            packages,
            plan,
            target_documents=self.config.target_documents,
            max_documents=self.config.max_selected_documents,
            selection_policy=self.config.document_selection_policy,
            minimum_marginal_coverage=self.config.minimum_marginal_coverage,
            relevance_margin=self.config.document_relevance_margin,
        )
        context = self._assemble_context(selected_documents, packages, plan, requirement_similarity)
        coverage = self._coverage(plan, context, requirement_similarity)
        fallback_used = False
        if any(value != "sufficient" for value in coverage.values()):
            fallback_candidates = discover_documents(
                hits,
                selected_sectors,
                limit=max(self.config.candidate_document_pool, self.config.fallback_document_pool),
            )
            extra_documents = tuple(
                document_id for document_id in fallback_candidates
                if document_id not in candidate_documents
            )
            if extra_documents:
                fallback_used = True
                for document_id in extra_documents:
                    expansion_order.append(document_id)
                    packages.append(
                        graph_retriever.retrieve(
                            document_id,
                            plan,
                            hit_groups[document_id],
                            similarity=similarity,
                            score_requirements=requirement_similarity,
                        )
                    )
                candidate_documents += extra_documents
                selected_documents, assessments = rerank_documents(
                    packages,
                    plan,
                    target_documents=self.config.target_documents,
                    max_documents=self.config.max_selected_documents,
                    selection_policy=self.config.document_selection_policy,
                    minimum_marginal_coverage=self.config.minimum_marginal_coverage,
                    relevance_margin=self.config.document_relevance_margin,
                )
                context = self._assemble_context(selected_documents, packages, plan, requirement_similarity)
                coverage = self._coverage(plan, context, requirement_similarity)
        result = RetrievalResult(
            query_plan=plan,
            global_hits=hits,
            sector_scores=sector_scores,
            selected_sector_ids=selected_sectors,
            candidate_document_ids=candidate_documents,
            evidence_packages=tuple(packages),
            document_assessments=assessments,
            selected_document_ids=selected_documents,
            context=context,
            evidence_coverage=coverage,
            expansion_order=tuple(expansion_order),
            fallback_used=fallback_used,
        )
        return self._apply_budget(result, requirement_vectors, evidence_budget, evidence_token_count)

    def _document_first(
        self,
        text: str,
        plan: QueryPlan,
        hits: tuple[SearchHit, ...],
        query_vector: tuple[float, ...],
        query_segments: tuple[tuple[float, ...], ...],
        requirement_vectors: Mapping[str, tuple[float, ...]],
    ) -> RetrievalResult:
        """Choose documents by their best hit, then fill the context only from inside them.

        Sector routing and graph expansion are skipped. The returned global_hits are
        the within-document ranking, so that budgeting packs chunks in that order.
        """
        ordered = sorted(hits, key=lambda hit: hit.rank)
        documents = tuple(dict.fromkeys(hit.chunk.document_id for hit in ordered))[:self.config.target_documents]
        # Ranking the whole index is exact but grows with corpus size.
        limit = len(self.index.chunks)
        dense = self._fuse_segment_hits(query_segments, query_vector, limit) if query_segments else None
        if self.config.retrieval_mode == "vector":
            ranking = dense if dense is not None else self.index.search_by_vector(query_vector, limit=limit)
        elif self.config.retrieval_mode == "hybrid":
            ranking = self.index.search_hybrid(text, limit=limit, query_vector=query_vector, dense_hits=dense)
        else:
            raise ValueError(f"Unknown retrieval mode: {self.config.retrieval_mode}")
        chosen = set(documents)
        inside = tuple(
            replace(hit, rank=rank)
            for rank, hit in enumerate(
                [hit for hit in ranking if hit.chunk.document_id in chosen][:self.config.global_top_k],
                start=1,
            )
        )

        context: list[Chunk] = []
        used_tokens = 0
        for hit in inside:
            if used_tokens + hit.chunk.token_count <= self.config.global_token_budget:
                context.append(hit.chunk)
                used_tokens += hit.chunk.token_count

        scorer = lambda chunk: semantic_scores(plan, chunk, requirement_vectors)
        packages = []
        assessments = []
        for position, document_id in enumerate(documents, start=1):
            found = [hit for hit in inside if hit.chunk.document_id == document_id]
            ids = tuple(hit.chunk.id for hit in found)
            scores = aggregate_coverage(plan, tuple(hit.chunk for hit in found), scorer)
            supported = frozenset(key for key, score in scores.items() if score >= PARTIAL)
            relevance = max((hit.similarity for hit in found), default=0.0)
            packages.append(EvidencePackage(
                document_id=document_id,
                seed_chunk_ids=ids,
                visited_chunk_ids=ids,
                included_chunk_ids=ids,
                similarities={hit.chunk.id: hit.similarity for hit in found},
                paths=(),
                relationship_types_followed=(),
                supported_requirements=supported,
                token_count=sum(hit.chunk.token_count for hit in found),
                explanation="Ranked within a document chosen by its best hit.",
                requirement_scores=scores,
            ))
            assessments.append(DocumentAssessment(
                document_id=document_id,
                score=1.0 / position,
                relevance_score=relevance,
                coverage_score=sum(scores.values()) / max(1, len(scores)),
                supported_requirements=supported,
                selected=True,
                explanation=f"Best-hit document number {position}.",
            ))
        sectors = tuple(dict.fromkeys(hit.chunk.sector_id for hit in inside))
        return RetrievalResult(
            query_plan=plan,
            global_hits=inside,
            sector_scores=score_sectors(hits),
            selected_sector_ids=sectors,
            candidate_document_ids=documents,
            evidence_packages=tuple(packages),
            document_assessments=tuple(assessments),
            selected_document_ids=documents,
            context=tuple(context),
            evidence_coverage=self._coverage(plan, tuple(context), scorer),
            expansion_order=documents,
        )

    def _apply_budget(
        self,
        result: RetrievalResult,
        requirement_vectors: Mapping[str, tuple[float, ...]],
        evidence_budget: int | None,
        evidence_token_count: Callable[[tuple[Chunk, ...]], int] | None,
    ) -> RetrievalResult:
        """Trim a result to the caller's serialized evidence budget, when one is given."""
        plan = result.query_plan
        requirement_similarity = lambda chunk: semantic_scores(plan, chunk, requirement_vectors)
        if evidence_budget is not None and evidence_token_count is not None:
            if self.config.context_packing_policy not in ("neighborhood", "seed_first"):
                raise ValueError(f"Unknown context packing policy: {self.config.context_packing_policy}")
            context = budget_neighborhoods(
                result, evidence_budget, evidence_token_count,
                seed_first=self.config.context_packing_policy == "seed_first",
            )
            clipped = [chunk for chunk in context if not chunk.embedding]
            if clipped:
                vectors = embed_many(self.index.embedding_provider, [chunk.content for chunk in clipped])
                embeddings = {chunk.id: normalize_vector(vector) for chunk, vector in zip(clipped, vectors)}
                context = tuple(
                    replace(chunk, embedding=embeddings[chunk.id]) if chunk.id in embeddings else chunk
                    for chunk in context
                )
                if evidence_token_count(context) > evidence_budget:
                    raise ValueError("Re-embedded evidence exceeds the configured budget.")
            result = replace(
                result, context=context,
                evidence_coverage=self._coverage(plan, context, requirement_similarity),
            )
        return result

    def _embed_segments(
        self, text: str, budget: tuple[Callable[[str], int], int]
    ) -> tuple[tuple[float, ...], tuple[tuple[float, ...], ...]]:
        segments = split_to_token_limit(text, *budget)
        if len(segments) > 8:
            raise ValueError("Long query or requirement exceeds the limit of 8 embedding segments.")
        vectors = tuple(normalize_vector(vector) for vector in embed_many(self.index.embedding_provider, segments))
        if not vectors or not vectors[0] or any(len(vector) != len(vectors[0]) for vector in vectors):
            raise ValueError("Embedding provider returned empty or inconsistent segment vectors.")
        average = normalize_vector(tuple(sum(values) / len(vectors) for values in zip(*vectors)))
        return average, vectors

    def _fuse_segment_hits(
        self, segments: tuple[tuple[float, ...], ...], query_vector: tuple[float, ...], limit: int
    ) -> tuple[SearchHit, ...]:
        scores: dict[str, float] = {}
        chunks: dict[str, Chunk] = {}
        for vector in segments:
            for hit in self.index.search_by_vector(vector, limit=limit):
                chunks[hit.chunk.id] = hit.chunk
                scores[hit.chunk.id] = scores.get(hit.chunk.id, 0.0) + 1 / (60 + hit.rank)
        ranked = sorted(scores, key=lambda identifier: (-scores[identifier], identifier))[:limit]
        denominator = max(1, limit - 1)
        return tuple(
            SearchHit(
                chunk=chunks[identifier],
                similarity=self.index.similarity_to_vector(query_vector, chunks[identifier]),
                rank=rank,
                retrieval_score=1.0 - (rank - 1) / denominator,
            )
            for rank, identifier in enumerate(ranked, start=1)
        )

    def _get_graph_retriever(self) -> AdaptiveGraphRetriever:
        """Reuse the graph retriever until the index version changes."""
        if (
            self._graph_retriever is None
            or self._graph_index_version != self.index.version
        ):
            self._graph_retriever = AdaptiveGraphRetriever(
                chunks=self.index.chunks.values(),
                relationships=self.index.relationships,
                similarity=self.index.similarity,
                config=self.config.traversal,
            )
            self._graph_index_version = self.index.version
        return self._graph_retriever

    def _assemble_context(
        self,
        selected_document_ids: tuple[str, ...],
        packages: list[EvidencePackage],
        plan: QueryPlan,
        score_requirements: Callable[[Chunk], Mapping[str, float]],
    ) -> tuple[Chunk, ...]:
        """Choose deduplicated chunks by marginal coverage and configured token policy."""
        if self.config.context_selection_policy not in {
            "marginal_gain",
            "marginal_gain_per_token",
        }:
            raise ValueError(
                f"Unknown context selection policy: "
                f"{self.config.context_selection_policy}"
            )
        package_by_id = {package.document_id: package for package in packages}
        candidates = []
        seen: set[tuple[str, str]] = set()
        for document_id in selected_document_ids:
            package = package_by_id[document_id]
            for chunk_id in package.included_chunk_ids:
                chunk = self.index.chunks[chunk_id]
                key = (chunk.document_id, chunk.content_hash or chunk.content)
                if key in seen:
                    continue
                seen.add(key)
                candidates.append((chunk, score_requirements(chunk)))
        coverage = {requirement.id: 0.0 for requirement in plan.requirements}
        selected: set[str] = set()
        used_tokens = 0
        while True:
            eligible = [
                (position, chunk, scores)
                for position, (chunk, scores) in enumerate(candidates)
                if chunk.id not in selected
                and used_tokens + chunk.token_count <= self.config.global_token_budget
            ]
            if not eligible:
                break
            def priority(
                item: tuple[int, Chunk, Mapping[str, float]],
            ) -> tuple[float, float, int]:
                """Rank a chunk by marginal gain, optionally normalized by token cost."""
                position, candidate, candidate_scores = item
                gain = sum(
                    max(0.0, candidate_scores.get(key, 0.0) - value)
                    for key, value in coverage.items()
                )
                if self.config.context_selection_policy == "marginal_gain_per_token":
                    return (
                        gain / max(1, candidate.token_count),
                        gain,
                        -position,
                    )
                return gain, gain, -position

            _, chunk, scores = max(eligible, key=priority)
            marginal_gain = sum(
                max(0.0, scores.get(key, 0.0) - value)
                for key, value in coverage.items()
            )
            if (
                self.config.context_selection_policy == "marginal_gain_per_token"
                and marginal_gain <= 0
            ):
                break
            selected.add(chunk.id)
            used_tokens += chunk.token_count
            for key in coverage:
                coverage[key] = max(coverage[key], scores.get(key, 0.0))
        return tuple(chunk for chunk, _ in candidates if chunk.id in selected)

    @staticmethod
    def _coverage(plan, context: tuple[Chunk, ...], scorer) -> dict[str, str]:
        """Return the aggregate support status for every planned requirement."""
        scores = aggregate_coverage(plan, context, scorer)
        return {key: coverage_status(score) for key, score in scores.items()}
