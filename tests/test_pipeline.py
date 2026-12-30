"""Test end-to-end retrieval orchestration, caching, selection, and context assembly."""

import pytest

from conftest import FakeEmbeddingProvider
from isthmus.index import InMemoryIndex
from isthmus.models import Chunk, Document, EvidencePackage, QueryPlan, QueryRequirement, Relationship, RelationshipType, SearchHit
from isthmus.pipeline import Isthmus, PipelineConfig


class CountingEmbeddingProvider:
    def __init__(self):
        """Initialize the embedding fixture and its call counter."""
        self.calls = 0

    def embed(self, _text):
        """Count the request and return a deterministic embedding."""
        self.calls += 1
        return (1.0, 0.0)


def test_pipeline_expands_every_candidate_before_returning_document_scores():
    """Verify that pipeline expands every candidate before returning document scores."""
    embeddings = FakeEmbeddingProvider()
    index = InMemoryIndex(embeddings)
    for doc_id, sector, content in [
        ("a", "finance", "travel reimbursement and exceptions policy"),
        ("b", "legal", "travel reimbursement rules with legal exceptions"),
    ]:
        chunks = [
            Chunk(f"{doc_id}-1", doc_id, sector, content, 1, section_id="rules"),
            Chunk(f"{doc_id}-2", doc_id, sector, "exceptions require manager approval", 2, section_id="exceptions"),
        ]
        index.add_document(Document(doc_id, doc_id, sector), chunks)
        index.add_relationship(Relationship(f"{doc_id}-1", f"{doc_id}-2", RelationshipType.NEXT))
    result = Isthmus(
        index,
        PipelineConfig(sector_threshold=0.0, global_top_k=10, target_documents=1),
    ).query("What are the travel reimbursement rules and exceptions?")
    assert result.expansion_order == result.candidate_document_ids
    assert {package.document_id for package in result.evidence_packages} == set(result.candidate_document_ids)
    assert len(result.document_assessments) == len(result.evidence_packages)


def test_pipeline_embeds_query_once_for_search_and_graph_expansion():
    """Verify that pipeline embeds query once for search and graph expansion."""
    embeddings = CountingEmbeddingProvider()
    index = InMemoryIndex(embeddings)
    document = Document("doc", "Document", "sector")
    chunks = [
        Chunk("one", "doc", "sector", "first policy chunk", 1),
        Chunk("two", "doc", "sector", "second policy chunk", 2),
    ]
    index.add_document(document, chunks)
    index.add_relationship(
        Relationship("one", "two", RelationshipType.NEXT)
    )
    embeddings.calls = 0

    Isthmus(
        index,
        PipelineConfig(sector_threshold=0.0, global_top_k=10),
    ).query("policy")

    assert embeddings.calls == 1


def test_document_first_fills_context_only_from_the_best_hit_documents():
    class RankedIndex(InMemoryIndex):
        def search_hybrid(self, query, limit=30, **kwargs):
            return self.hits[:limit]

    index = RankedIndex(CountingEmbeddingProvider())
    for document_id in ("a", "b", "c"):
        index.add_document(Document(document_id, document_id, "sector"), [
            Chunk(f"{document_id}-{n}", document_id, "sector", "policy text here", n, embedding=(1.0, 0.0))
            for n in range(3)
        ])
    # "c" has two strong hits but its best one ranks after "a" and "b"; "a-2" is outside the top 3.
    order = ("b-0", "a-0", "c-0", "c-1", "b-1", "a-2")
    index.hits = tuple(
        SearchHit(index.chunks[chunk_id], 1.0, rank) for rank, chunk_id in enumerate(order, start=1)
    )
    config = PipelineConfig(retrieval_strategy="document_first", target_documents=2, global_top_k=3)

    result = Isthmus(index, config).query(
        "policy",
        evidence_budget=6,
        evidence_token_count=lambda chunks: sum(len(chunk.content.split()) for chunk in chunks),
    )

    assert result.selected_document_ids == ("b", "a")
    assert result.candidate_document_ids == ("b", "a")
    assert [chunk.id for chunk in result.context] == ["b-0", "a-0"]
    assert [hit.chunk.id for hit in result.global_hits] == ["b-0", "a-0", "b-1"]


def test_unknown_retrieval_strategy_is_rejected():
    index = InMemoryIndex(CountingEmbeddingProvider())

    with pytest.raises(ValueError, match="retrieval strategy"):
        Isthmus(index, PipelineConfig(retrieval_strategy="other")).query("policy")


def test_opt_in_document_diversity_overfetches_and_keeps_original_ranks():
    class RankedIndex(InMemoryIndex):
        def search_hybrid(self, query, limit=30, **kwargs):
            self.search_limit = limit
            return self.hits[:limit]

    index = RankedIndex(CountingEmbeddingProvider())
    for doc, count in (("a", 4), ("b", 1), ("c", 1)):
        index.add_document(Document(doc, doc, "sector"), [
            Chunk(f"{doc}-{n}", doc, "sector", "policy", n, embedding=(1.0, 0.0))
            for n in range(count)
        ])
    index.hits = tuple(
        SearchHit(index.chunks[identifier], 1.0, rank, 1.0 - rank / 10)
        for rank, identifier in enumerate(("a-0", "a-1", "a-2", "a-3", "b-0", "c-0"), 1)
    )
    config = PipelineConfig(global_top_k=4, document_diversity=True, sector_threshold=0.0)
    result = Isthmus(index, config).query("policy")
    assert index.search_limit == 12
    assert [hit.rank for hit in result.global_hits] == [1, 2, 5, 6]
    assert set(result.candidate_document_ids) == {"a", "b", "c"}

    default = Isthmus(index, PipelineConfig(global_top_k=4)).query("policy")
    assert index.search_limit == 4
    assert [hit.rank for hit in default.global_hits] == [1, 2, 3, 4]


def test_pipeline_seed_first_packing_preserves_another_selected_document():
    index = InMemoryIndex(CountingEmbeddingProvider())
    chunks = (
        Chunk("a1", "a", "sector", "policy alpha", 1, embedding=(1.0, 0.0)),
        Chunk("a2", "a", "sector", "policy extra", 2, embedding=(1.0, 0.0)),
        Chunk("b1", "b", "sector", "policy beta", 1, embedding=(1.0, 0.0)),
    )
    index.add_document(Document("a", "A", "sector"), chunks[:2])
    index.add_document(Document("b", "B", "sector"), chunks[2:])
    hits = tuple(SearchHit(chunk, 1.0, rank) for rank, chunk in enumerate(chunks, 1))
    result = Isthmus(index, PipelineConfig(
        document_selection_policy="retrieval_evidence",
        context_packing_policy="seed_first",
        target_documents=2,
    )).query(
        "policy", global_hits=hits, evidence_budget=2,
        evidence_token_count=lambda items: len(items),
    )
    assert {chunk.document_id for chunk in result.context} == {"a", "b"}


def test_query_opt_in_evidence_budget_recomputes_coverage():
    index = InMemoryIndex(CountingEmbeddingProvider())
    index.add_document(Document("doc", "Document", "sector"), [
        Chunk("one", "doc", "sector", "one policy", 1, embedding=(1.0, 0.0)),
        Chunk("two", "doc", "sector", "two policy", 2, embedding=(1.0, 0.0)),
    ])
    pipeline = Isthmus(index)
    with pytest.raises(ValueError, match="both evidence_budget"):
        pipeline.query("policy", evidence_budget=1)
    result = pipeline.query("policy", evidence_budget=0, evidence_token_count=lambda chunks: len(chunks))
    assert result.context == ()
    assert all(status != "sufficient" for status in result.evidence_coverage.values())


def test_query_reembeds_clipped_evidence_instead_of_using_full_chunk_vector():
    class RecordingProvider(CountingEmbeddingProvider):
        def __init__(self):
            super().__init__()
            self.inputs = []

        def embed(self, text):
            self.inputs.append(text)
            return super().embed(text)

    provider = RecordingProvider()
    index = InMemoryIndex(provider)
    chunk = Chunk("one", "doc", "sector", "one two three", 1, embedding=(1.0, 0.0))
    index.add_document(Document("doc", "Document", "sector"), [chunk])
    result = Isthmus(index).query(
        "one", query_vector=(1.0, 0.0), global_hits=(SearchHit(chunk, 0.9, 1),),
        evidence_budget=1, evidence_token_count=lambda chunks: sum(len(c.content.split()) for c in chunks),
    )
    assert result.context[0].content == "one"
    assert provider.inputs == ["one"]
    assert result.context[0].embedding == (1.0, 0.0)


def test_opt_in_long_query_segments_query_and_requirements_and_keeps_lexical_text():
    class TokenProvider:
        max_input_tokens = 4

        def __init__(self):
            self.inputs = []

        def count_tokens(self, text):
            return len(text.split())

        def embed(self, text):
            self.inputs.append(text)
            return (0.0, 1.0) if "tailneedle" in text else (1.0, 0.0)

    class RecordingIndex(InMemoryIndex):
        def search_hybrid(self, query, *args, **kwargs):
            self.lexical_query = query
            return super().search_hybrid(query, *args, **kwargs)

    provider = TokenProvider()
    index = RecordingIndex(provider)
    index.add_document(Document("doc", "Document", "sector"), [
        Chunk("head", "doc", "sector", "head", 1, embedding=(1.0, 0.0)),
        Chunk("tail", "doc", "sector", "tailneedle", 2, embedding=(0.0, 1.0)),
    ])
    text = "head alpha beta gamma delta epsilon exceptions tailneedle"
    with pytest.raises(ValueError, match="exceeding the provider limit"):
        Isthmus(index).query(text)

    provider.inputs.clear()
    result = Isthmus(index, PipelineConfig(long_query_strategy="segment")).query(text)

    assert index.lexical_query == text
    assert all(provider.count_tokens(item) <= provider.max_input_tokens for item in provider.inputs)
    assert any("tailneedle" in item for item in provider.inputs)
    assert any("Exceptions and qualifications" in item for item in provider.inputs)
    assert {hit.chunk.id for hit in result.global_hits} == {"head", "tail"}


def test_opt_in_long_query_preserves_short_query_embedding_calls():
    class TokenProvider(CountingEmbeddingProvider):
        max_input_tokens = 4

        def count_tokens(self, text):
            return len(text.split())

    provider = TokenProvider()
    index = InMemoryIndex(provider)
    index.add_document(Document("doc", "Document", "sector"), [
        Chunk("one", "doc", "sector", "policy", 1, embedding=(1.0, 0.0))
    ])
    Isthmus(index, PipelineConfig(long_query_strategy="segment")).query("policy")
    assert provider.calls == 1


def test_segmented_long_queries_require_a_token_aware_provider():
    pipeline = Isthmus(InMemoryIndex(CountingEmbeddingProvider()), PipelineConfig(long_query_strategy="segment"))
    with pytest.raises(ValueError, match="token-aware"):
        pipeline.query("policy")


def test_segmented_vector_search_fuses_each_segment_and_caps_work():
    class TokenProvider:
        max_input_tokens = 1

        def count_tokens(self, text):
            return len(text.split())

        def embed(self, text):
            return (0.0, 1.0) if text == "tail" else (1.0, 0.0)

    class RecordingIndex(InMemoryIndex):
        def __init__(self, provider):
            super().__init__(provider)
            self.searched_vectors = []
            self.search_limits = []

        def search_by_vector(self, query_vector, limit=30):
            self.searched_vectors.append(query_vector)
            self.search_limits.append(limit)
            return super().search_by_vector(query_vector, limit)

    index = RecordingIndex(TokenProvider())
    index.add_document(Document("doc", "Document", "sector"), [
        Chunk("a", "doc", "sector", "head", 1, embedding=(1.0, 0.0)),
        Chunk("b", "doc", "sector", "tail", 2, embedding=(0.0, 1.0)),
    ])
    pipeline = Isthmus(index, PipelineConfig(long_query_strategy="segment", retrieval_mode="vector", global_top_k=1))
    result = pipeline.query("head tail")
    assert result.global_hits[0].chunk.id == "a"
    assert index.searched_vectors == [(1.0, 0.0), (0.0, 1.0)]
    assert index.search_limits == [1, 1]
    index.searched_vectors.clear()
    index.search_limits.clear()
    diverse = Isthmus(index, PipelineConfig(
        long_query_strategy="segment", retrieval_mode="vector", global_top_k=1,
        document_diversity=True,
    ))
    assert diverse.query("head tail").global_hits[0].chunk.id == "a"
    assert index.search_limits == [3, 3]
    with pytest.raises(ValueError, match="limit of 8"):
        pipeline.query(" ".join(["head"] * 9))


def test_pipeline_defaults_to_hybrid_retrieval_and_keeps_vector_mode_available():
    """Verify that lexical candidates affect default search but not vector mode."""
    index = InMemoryIndex(CountingEmbeddingProvider())
    index.add_document(
        Document("a", "General", "sector"),
        [
            Chunk(
                "z-general",
                "a",
                "sector",
                "unrelated material",
                1,
                embedding=(1.0, 0.0),
            )
        ],
    )
    index.add_document(
        Document("z", "Specific", "sector"),
        [
            Chunk(
                "a-lexical",
                "z",
                "sector",
                "needle subject",
                1,
                embedding=(0.0, 1.0),
            )
        ],
    )

    hybrid = Isthmus(index, PipelineConfig(global_top_k=1)).query("needle subject")
    vector = Isthmus(
        index,
        PipelineConfig(global_top_k=1, retrieval_mode="vector"),
    ).query("needle subject")

    assert hybrid.global_hits[0].chunk.id == "a-lexical"
    assert vector.global_hits[0].chunk.id == "z-general"


def test_pipeline_uses_llm_sector_choice_alongside_semantic_scores():
    """Verify that pipeline uses llm sector choice alongside semantic scores."""
    index = InMemoryIndex(CountingEmbeddingProvider())
    index.add_document(
        Document("finance-doc", "Finance policy", "finance"),
        [Chunk("finance-chunk", "finance-doc", "finance", "expense policy", 1)],
    )
    index.add_document(
        Document("legal-doc", "Legal policy", "legal"),
        [Chunk("legal-chunk", "legal-doc", "legal", "contract policy", 1)],
    )
    observed = {}

    class Selector:
        def select(self, query, scores, heuristic_sectors):
            """Return the test selector?s configured sector choice."""
            observed.update(
                query=query,
                scores=scores,
                heuristic_sectors=heuristic_sectors,
            )
            return ("legal",)

    result = Isthmus(
        index,
        PipelineConfig(sector_threshold=0.0, global_top_k=10),
        sector_selector=Selector(),
    ).query("contract policy")

    assert result.selected_sector_ids == ("legal",)
    assert result.candidate_document_ids == ("legal-doc",)
    assert observed["query"] == "contract policy"
    assert set(observed["scores"]) == {"finance", "legal"}
    assert set(observed["heuristic_sectors"]) == {"finance", "legal"}


def test_pipeline_reuses_graph_structure_until_index_changes():
    """Verify that pipeline reuses graph structure until index changes."""
    index = InMemoryIndex(CountingEmbeddingProvider())
    pipeline = Isthmus(index)

    original = pipeline._get_graph_retriever()
    assert pipeline._get_graph_retriever() is original

    document = Document("new", "New document", "sector")
    index.add_document(
        document,
        [Chunk("new-chunk", "new", "sector", "new content", 1)],
    )

    assert pipeline._get_graph_retriever() is not original


def test_pipeline_expands_bounded_fallback_candidates_when_evidence_is_incomplete():
    """Verify that pipeline expands bounded fallback candidates when evidence is incomplete."""
    index = InMemoryIndex(CountingEmbeddingProvider())
    main = Chunk("main", "a", "sector", "travel reimbursement policy", 1)
    exception = Chunk("exception", "b", "sector", "travel reimbursement exceptions require approval", 1)
    index.add_document(Document("a", "Policy", "sector"), [main])
    index.add_document(Document("b", "Exceptions", "sector"), [exception])
    hits = (
        SearchHit(index.chunks["main"], 0.9, 1),
        SearchHit(index.chunks["exception"], 0.8, 2),
    )
    result = Isthmus(index, PipelineConfig(
        sector_threshold=0.0, candidate_document_pool=1, fallback_document_pool=2,
    )).query("travel reimbursement and exceptions", query_vector=(1.0, 0.0), global_hits=hits)

    assert result.fallback_used
    assert result.expansion_order == ("a", "b")
    assert result.evidence_coverage["exceptions"] == "sufficient"


def test_low_similarity_qualifier_survives_through_final_context():
    """Verify that low similarity qualifier survives through final context."""
    index = InMemoryIndex(FakeEmbeddingProvider())
    query = "What does this policy cover?"
    rule = Chunk(
        "rule",
        "policy",
        "sector",
        "The policy covers ordinary travel.",
        1,
        embedding=(1.0, 0.0),
    )
    qualifier = Chunk(
        "qualifier",
        "policy",
        "sector",
        "An exception to policy applies to urgent travel.",
        2,
        embedding=(0.0, 1.0),
    )
    index.add_document(
        Document("policy", "Policy", "sector"),
        [rule, qualifier],
        [Relationship("rule", "qualifier", RelationshipType.QUALIFIES)],
    )

    class Planner:
        def plan(self, _query):
            """Return a query plan for the supplied question."""
            return QueryPlan(
                query,
                "factual",
                (
                    QueryRequirement("main", query, frozenset({"policy", "travel"})),
                    QueryRequirement("exceptions", query, frozenset({"exception"})),
                ),
                True,
                True,
            )

    result = Isthmus(index, query_planner=Planner()).query(
        query,
        query_vector=(1.0, 0.0),
        global_hits=(SearchHit(rule, 1.0, 1),),
    )

    assert result.evidence_packages[0].similarities["qualifier"] == 0.5
    assert result.evidence_packages[0].requirement_scores["exceptions"] < 0.72
    assert "exceptions" not in result.evidence_packages[0].supported_requirements
    assert "qualifier" in result.evidence_packages[0].included_chunk_ids
    assert "qualifier" in {chunk.id for chunk in result.context}


def test_pipeline_does_not_treat_one_term_as_complete_evidence():
    """Verify that pipeline does not treat one term as complete evidence."""
    index = InMemoryIndex(CountingEmbeddingProvider())
    index.add_document(
        Document("doc", "Policy", "sector"),
        [Chunk("contractor", "doc", "sector", "The contractor attended.", 1)],
    )
    result = Isthmus(index).query("contractor reimbursement")
    assert result.evidence_coverage["main"] == "partial"
    assert "main" not in result.evidence_packages[0].supported_requirements


def test_context_budget_prioritizes_unique_requirement_evidence():
    """Verify that context budget prioritizes unique requirement evidence."""
    index = InMemoryIndex(CountingEmbeddingProvider())
    chunks = [
        Chunk("main", "a", "sector", "main", 1, token_count=5),
        Chunk("redundant", "a", "sector", "redundant", 2, token_count=5),
        Chunk("exception", "b", "sector", "exception", 1, token_count=5),
    ]
    index.add_document(Document("a", "A", "sector"), chunks[:2])
    index.add_document(Document("b", "B", "sector"), chunks[2:])
    def package(doc_id, ids):
        """Build an evidence package for the supplied document and requirement scores."""
        return EvidencePackage(doc_id, (), (), ids, {}, (), (), frozenset(), 0, "")
    plan = QueryPlan("question", "factual", (
        QueryRequirement("main", "main", frozenset({"main"})),
        QueryRequirement("exceptions", "exceptions", frozenset({"exceptions"})),
    ), True, True)
    scores = {
        "main": {"main": 0.95},
        "redundant": {"main": 0.9},
        "exception": {"exceptions": 0.8},
    }
    pipeline = Isthmus(index, PipelineConfig(global_token_budget=10))
    context = pipeline._assemble_context(
        ("a", "b"), [package("a", ("main", "redundant")), package("b", ("exception",))],
        plan, lambda chunk: scores[chunk.id],
    )
    assert tuple(chunk.id for chunk in context) == ("main", "exception")


def test_context_selection_can_normalize_marginal_gain_by_token_cost():
    """Choose broader evidence coverage when marginal gain is normalized by tokens."""
    index = InMemoryIndex(CountingEmbeddingProvider())
    chunks = [
        Chunk("large", "doc", "sector", "large evidence", 1, token_count=900),
        Chunk("small-main", "doc", "sector", "main evidence", 2, token_count=200),
        Chunk("small-exception", "doc", "sector", "exception evidence", 3, token_count=100),
    ]
    index.add_document(Document("doc", "Document", "sector"), chunks)
    package = EvidencePackage(
        "doc",
        (),
        (),
        tuple(chunk.id for chunk in chunks),
        {},
        (),
        (),
        frozenset(),
        0,
        "",
    )
    plan = QueryPlan(
        "question",
        "factual",
        (
            QueryRequirement("main", "main", frozenset({"main"})),
            QueryRequirement("exceptions", "exception", frozenset({"exception"})),
        ),
        False,
        False,
    )
    scores = {
        "large": {"main": 0.30},
        "small-main": {"main": 0.20},
        "small-exception": {"exceptions": 0.15},
    }

    standard = Isthmus(
        index,
        PipelineConfig(global_token_budget=900),
    )._assemble_context(
        ("doc",),
        [package],
        plan,
        lambda chunk: scores[chunk.id],
    )
    token_normalized = Isthmus(
        index,
        PipelineConfig(
            global_token_budget=900,
            context_selection_policy="marginal_gain_per_token",
        ),
    )._assemble_context(
        ("doc",),
        [package],
        plan,
        lambda chunk: scores[chunk.id],
    )

    assert tuple(chunk.id for chunk in standard) == ("large",)
    assert tuple(chunk.id for chunk in token_normalized) == (
        "small-main",
        "small-exception",
    )
