"""Run retrieval baselines and collect their contexts and latency measurements."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field, replace
from time import perf_counter
from typing import Callable

from isthmus.graph import AdaptiveGraphRetriever, TraversalConfig
from isthmus.index import InMemoryIndex
from isthmus.models import Chunk, EvidencePackage, QueryPlan, SearchHit
from isthmus.pipeline import Isthmus, PipelineConfig
from isthmus.query import understand_query
from isthmus.selection import (
    discover_documents,
    score_sectors,
    select_sectors,
)

BASELINE_NAMES = (
    "A: top-k",
    "B: fixed window",
    "C: adaptive graph",
    "D: sector + graph",
    "E: document reranking",
    "F: hybrid BM25 + vector",
    "G: single-seed BFS",
    "H: multi-seed BFS without QUALIFIES",
)


@dataclass(frozen=True, slots=True)
class BaselineResult:
    name: str
    chunks: tuple[Chunk, ...]
    document_ids: tuple[str, ...]
    latency_ms: float
    stage_latency_ms: dict[str, float] = field(default_factory=dict)


def run_baselines(
    index: InMemoryIndex,
    query: str,
    config: PipelineConfig | None = None,
    pipeline: Isthmus | None = None,
) -> tuple[BaselineResult, ...]:
    """Run dense, hybrid, graph, sector-routing, and document-selection baselines."""
    config = config or PipelineConfig()
    pipeline = pipeline or Isthmus(index, config)
    embedding_started = perf_counter()
    query_vector = index.embed_query(query)
    query_embedding_ms = (perf_counter() - embedding_started) * 1000
    dense_search_started = perf_counter()
    hits = index.search_by_vector(query_vector, limit=config.global_top_k)
    dense_search_ms = (perf_counter() - dense_search_started) * 1000
    shared_latency_ms = query_embedding_ms + dense_search_ms
    shared_stage_latency_ms = {
        "query_embedding_ms": query_embedding_ms,
        "dense_search_ms": dense_search_ms,
    }

    results = []

    def add_result(
        name: str,
        chunks: tuple[Chunk, ...],
        started: float,
        extra_latency_ms: float = 0.0,
        stage_latency_ms: dict[str, float] | None = None,
        local_stage_name: str | None = None,
    ) -> None:
        """Record one baseline?s context, document IDs, and shared-plus-local latency."""
        local_latency_ms = (perf_counter() - started) * 1000
        measured_stages = {
            **shared_stage_latency_ms,
            **(stage_latency_ms or {}),
        }
        if local_stage_name:
            measured_stages[local_stage_name] = local_latency_ms
        results.append(
            BaselineResult(
                name=name,
                chunks=chunks,
                document_ids=_document_ids(chunks),
                latency_ms=(
                    shared_latency_ms
                    + extra_latency_ms
                    + local_latency_ms
                ),
                stage_latency_ms=measured_stages,
            )
        )

    started = perf_counter()
    add_result("A: top-k", tuple(hit.chunk for hit in hits), started)

    hybrid_started = perf_counter()
    hybrid_hits = index.search_hybrid(
        query,
        limit=config.global_top_k,
        query_vector=query_vector,
        dense_hits=hits,
    )
    hybrid_search_ms = (perf_counter() - hybrid_started) * 1000
    add_result(
        "F: hybrid BM25 + vector",
        tuple(hit.chunk for hit in hybrid_hits),
        hybrid_started,
        stage_latency_ms={"hybrid_fusion_ms": hybrid_search_ms},
        local_stage_name="hybrid_fusion_ms",
    )

    started = perf_counter()
    fixed_window = _fixed_window(index, hits)
    add_result(
        "B: fixed window",
        fixed_window,
        started,
        local_stage_name="fixed_window_expansion_ms",
    )

    plan = understand_query(query)
    sector_scores = score_sectors(hits)
    all_sectors = tuple(sector_scores)
    unfiltered_documents = discover_documents(
        hits,
        all_sectors,
        limit=config.candidate_document_pool,
    )
    selected_sectors = select_sectors(
        sector_scores,
        threshold=config.sector_threshold,
        fallback_margin=config.fallback_sector_margin,
    )
    routed_documents = discover_documents(
        hits,
        selected_sectors,
        limit=config.candidate_document_pool,
    )

    graph_started = perf_counter()
    retriever = pipeline._get_graph_retriever()
    graph_setup_ms = (perf_counter() - graph_started) * 1000
    seed_groups = _group_hits(hits)
    graph_similarity = lambda _query, chunk: index.similarity_to_vector(
        query_vector,
        chunk,
    )

    started = perf_counter()
    adaptive_chunks = _expand(
        retriever,
        plan,
        unfiltered_documents,
        seed_groups,
        {},
        graph_similarity,
        index,
    )
    add_result(
        "C: adaptive graph",
        adaptive_chunks,
        started,
        stage_latency_ms={"graph_setup_ms": graph_setup_ms},
        local_stage_name="graph_expansion_ms",
    )

    started = perf_counter()
    routed_chunks = _expand(
        retriever,
        plan,
        routed_documents,
        seed_groups,
        {},
        graph_similarity,
        index,
    )
    add_result(
        "D: sector + graph",
        routed_chunks,
        started,
        stage_latency_ms={"graph_setup_ms": graph_setup_ms},
        local_stage_name="graph_expansion_ms",
    )

    started = perf_counter()
    single_seed_chunks = _expand(
        retriever,
        plan,
        unfiltered_documents,
        seed_groups,
        {},
        graph_similarity,
        index,
        traversal_config=replace(
            config.traversal,
            max_seeds_per_document=1,
            use_qualifies=False,
        ),
    )
    add_result(
        "G: single-seed BFS",
        single_seed_chunks,
        started,
        stage_latency_ms={"graph_setup_ms": graph_setup_ms},
        local_stage_name="graph_expansion_ms",
    )

    started = perf_counter()
    multi_seed_chunks = _expand(
        retriever,
        plan,
        unfiltered_documents,
        seed_groups,
        {},
        graph_similarity,
        index,
        traversal_config=replace(config.traversal, use_qualifies=False),
    )
    add_result(
        "H: multi-seed BFS without QUALIFIES",
        multi_seed_chunks,
        started,
        stage_latency_ms={"graph_setup_ms": graph_setup_ms},
        local_stage_name="graph_expansion_ms",
    )

    started = perf_counter()
    pipeline_hits = (
        hybrid_hits
        if pipeline.config.retrieval_mode == "hybrid"
        else hits
    )
    final_result = pipeline.query(
        query,
        query_vector=query_vector,
        global_hits=pipeline_hits,
    )
    add_result(
        "E: document reranking",
        final_result.context,
        started,
        hybrid_search_ms if pipeline.config.retrieval_mode == "hybrid" else 0,
        stage_latency_ms={
            "graph_setup_ms": graph_setup_ms,
            **(
                {"hybrid_fusion_ms": hybrid_search_ms}
                if pipeline.config.retrieval_mode == "hybrid"
                else {}
            ),
        },
        local_stage_name="pipeline_plan_expansion_selection_ms",
    )
    return tuple(results)


def _fixed_window(
    index: InMemoryIndex,
    hits: tuple[SearchHit, ...],
    window: int = 1,
) -> tuple[Chunk, ...]:
    """Select each hit?s neighboring chunks within its document sequence."""
    by_document: dict[str, list[Chunk]] = defaultdict(list)
    for chunk in index.chunks.values():
        by_document[chunk.document_id].append(chunk)
    positions = {}
    for document_chunks in by_document.values():
        document_chunks.sort(key=lambda chunk: chunk.sequence_number)
        positions.update(
            (chunk.id, (document_chunks, position))
            for position, chunk in enumerate(document_chunks)
        )

    selected: dict[str, Chunk] = {}
    for hit in hits:
        document_chunks, position = positions[hit.chunk.id]
        start = max(0, position - window)
        stop = min(len(document_chunks), position + window + 1)
        for chunk in document_chunks[start:stop]:
            selected.setdefault(chunk.id, chunk)
    return tuple(selected.values())


def _group_hits(hits: tuple[SearchHit, ...]) -> dict[str, list[SearchHit]]:
    """Group search hits by their document identifier."""
    grouped: dict[str, list[SearchHit]] = defaultdict(list)
    for hit in hits:
        grouped[hit.chunk.document_id].append(hit)
    return grouped


def _expand(
    retriever: AdaptiveGraphRetriever,
    plan: QueryPlan,
    document_ids: tuple[str, ...],
    seed_groups: dict[str, list[SearchHit]],
    package_cache: dict[str, EvidencePackage],
    similarity: Callable[[str, Chunk], float],
    index: InMemoryIndex,
    traversal_config: TraversalConfig | None = None,
) -> tuple[Chunk, ...]:
    """Retrieve and cache graph evidence packages for the requested documents."""
    selected = {}
    original_config = retriever.config
    if traversal_config is not None:
        retriever.config = traversal_config
    try:
        for document_id in document_ids:
            package = package_cache.get(document_id)
            if package is None:
                package = retriever.retrieve(
                    document_id,
                    plan,
                    seed_groups.get(document_id, ()),
                    similarity=similarity,
                )
                package_cache[document_id] = package
            for chunk_id in package.included_chunk_ids:
                selected.setdefault(chunk_id, index.chunks[chunk_id])
    finally:
        retriever.config = original_config
    return tuple(selected.values())


def _document_ids(chunks: tuple[Chunk, ...]) -> tuple[str, ...]:
    """Return unique document IDs in the order they appear in the chunks."""
    return tuple(dict.fromkeys(chunk.document_id for chunk in chunks))
