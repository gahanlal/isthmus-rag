import math
from types import SimpleNamespace

import pytest

import evaluation.beir_benchmark as benchmark
from evaluation.beir_benchmark import BoundedPlanner, document_metrics, embedding_prefix, index_corpus, paired_bootstrap
from isthmus.index import InMemoryIndex
from isthmus.models import Chunk, Document, SearchHit
from isthmus.pipeline import Isthmus


class SmallProvider:
    provider_id = "beir-test"
    max_input_tokens = 3

    def count_tokens(self, text):
        return len(text.split())

    def embed_many(self, texts):
        return tuple((1.0, 0.0) for _ in texts)

    def embed(self, text):
        return (1.0, 0.0)


def test_document_metrics_deduplicates_and_uses_graded_relevance():
    metrics = document_metrics(["irrelevant", "a", "a", "b"], {"a": 2, "b": 1, "c": 1}, 3)
    assert metrics["hit"] == 1
    assert metrics["recall"] == pytest.approx(2 / 3)
    assert metrics["mrr"] == 0.5
    assert metrics["ndcg"] == pytest.approx(
        (2 / math.log2(3) + 1 / math.log2(4))
        / (2 + 1 / math.log2(3) + 1 / math.log2(4))
    )


def test_document_metrics_rejects_missing_positive_judgments():
    with pytest.raises(ValueError, match="positive relevance"):
        document_metrics(["a"], {"a": 0}, 5)


def test_paired_bootstrap_uses_per_case_differences():
    def arm(value):
        return {"10": {metric: value for metric in ("hit", "recall", "mrr", "ndcg")}}

    rows = [{"arms": {"hybrid": arm(0.25), "isthmus_selected": arm(0.75), "isthmus_context": arm(0.0)}}]
    comparison = paired_bootstrap(rows, samples=10)["comparisons"]
    assert comparison["isthmus_selected"]["hit"] == {"mean_delta": 0.5, "ci95": [0.5, 0.5]}
    assert comparison["isthmus_context"]["hit"]["mean_delta"] == -0.25


def test_index_corpus_handles_token_aware_provider_and_reuses_revision():
    provider = SmallProvider()
    index = InMemoryIndex(provider)
    corpus = {"doc": {"title": "Title", "text": "one two three four"}}
    index_corpus(index, corpus, "test", provider)
    original_revision = index.documents["test:doc"].revision_id
    assert len(index.chunks) == 2
    index_corpus(index, corpus, "test", provider)
    assert index.documents["test:doc"].revision_id == original_revision
    with pytest.raises(ValueError, match="different revision"):
        index_corpus(index, {"doc": {"text": "changed"}}, "test", provider)


def test_evaluate_overfetches_all_chunks_of_self_document(monkeypatch):
    sample_chunks = [
        Chunk(str(i), doc, "x", "text", i)
        for i, doc in enumerate(("x:q", "x:q", "x:a", "x:b", "x:c"), 1)
    ]
    hits = tuple(SearchHit(chunk, 0.9, i) for i, chunk in enumerate(sample_chunks, 1))

    class Index:
        documents = {doc: None for doc in ("x:q", "x:a", "x:b", "x:c")}
        chunks = dict(enumerate(sample_chunks))
        embedding_provider = SmallProvider()

        def embed_query(self, query):
            return (1.0,)

        def search_by_vector(self, vector, limit):
            return hits[:limit]

        def search_hybrid(self, query, limit, query_vector, dense_hits):
            assert limit == 5
            assert len(dense_hits) == 5
            return hits[:limit]

    class Pipeline:
        def __init__(self, *args, **kwargs):
            pass

        def query(self, query, query_vector, global_hits):
            assert [hit.chunk.document_id for hit in global_hits] == ["x:a", "x:b", "x:c"]
            assert [hit.rank for hit in global_hits] == [1, 2, 3]
            assert [hit.retrieval_score for hit in global_hits] == [1, 0.5, 0]
            return SimpleNamespace(selected_document_ids=("x:a",), context=())

    monkeypatch.setattr(benchmark, "PipelineConfig", lambda: SimpleNamespace(global_top_k=3))
    monkeypatch.setattr(benchmark, "Isthmus", Pipeline)
    rows = benchmark.evaluate(Index(), {"q": {"text": "question"}}, {"q": {"c": 1, "z": 1}}, "x")
    assert rows[0]["arms"]["hybrid"]["5"]["hit"] == 1
    assert rows[0]["arms"]["hybrid"]["5"]["recall"] == 0.5
    assert rows[0]["absent_qrel_documents"] == ["x:z"]


def test_long_queries_and_requirements_are_bounded_for_embeddings():
    provider = SmallProvider()
    query = "what are rules and what exceptions apply to this policy"
    prefix, truncated = embedding_prefix(query, provider)
    assert truncated and prefix == "what are rules"
    index = InMemoryIndex(provider)
    index.add_document(Document("doc", "Title", "sector"), [Chunk("c", "doc", "sector", "rules apply", 1)])
    vector = index.embed_query(prefix)
    planner = BoundedPlanner(provider)
    result = Isthmus(index, query_planner=planner).query(query, query_vector=vector)
    assert result.query_plan.original_query == query
    assert planner.truncated_requirements > 0
    assert all(
        req.description == query or provider.count_tokens(req.description) <= provider.max_input_tokens
        for req in result.query_plan.requirements
    )
