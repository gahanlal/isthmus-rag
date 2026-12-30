"""Test sector routing and document evidence selection policies."""

import json
import os
from dataclasses import replace
from types import SimpleNamespace

import pytest

from isthmus.models import Chunk, EvidencePackage, QueryPlan, QueryRequirement, SearchHit
from isthmus.query import sector_selector_from_environment
from isthmus.selection import LLMSectorSelector, diversify_hits, rerank_documents


def package(document_id, score, supported, sections=()):
    """Build and return the evidence package used by the selection test."""
    chunk_id = f"{document_id}-chunk"
    return EvidencePackage(
        document_id=document_id,
        seed_chunk_ids=(),
        visited_chunk_ids=(chunk_id,),
        included_chunk_ids=(chunk_id,),
        similarities={chunk_id: score},
        paths=(),
        relationship_types_followed=(),
        supported_requirements=frozenset(supported),
        token_count=0,
        explanation="",
    )


def plan(requirement_ids):
    """Build and return the query plan used by the selection test."""
    return QueryPlan(
        "question",
        "factual",
        tuple(
            QueryRequirement(item, item, frozenset({item}))
            for item in requirement_ids
        ),
        False,
        False,
    )


def test_llm_sector_selector_uses_query_scores_and_heuristic_shortlist():
    """Verify that llm sector selector uses query scores and heuristic shortlist."""
    prompts = []
    selector = LLMSectorSelector(lambda prompt: prompts.append(prompt) or '{"selected_sectors":["legal"]}')

    selected = selector.select(
        "contract termination",
        {"finance": 0.62, "legal": 0.81},
        ("legal",),
    )

    payload = json.loads(prompts[0].split("\n", 1)[1])
    assert selected == ("legal",)
    assert payload["query"] == "contract termination"
    assert payload["sectors"] == [
        {"id": "finance", "retrieval_score": 0.62, "heuristic_selected": False},
        {"id": "legal", "retrieval_score": 0.81, "heuristic_selected": True},
    ]


def test_llm_sector_selector_rejects_unknown_sectors():
    """Verify that llm sector selector rejects unknown sectors."""
    selector = LLMSectorSelector(lambda _prompt: '{"selected_sectors":["unknown"]}')

    with pytest.raises(ValueError, match="invalid sector IDs"):
        selector.select("question", {"legal": 0.8}, ("legal",))


def test_llm_sector_selector_is_disabled_by_default(monkeypatch):
    """Verify that llm sector selector is disabled by default."""
    monkeypatch.delenv("ISTHMUS_LLM_SECTOR_SELECTION", raising=False)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)

    assert sector_selector_from_environment() is None


@pytest.mark.parametrize(
    ("setting", "enabled"),
    [("true", None), ("false", True)],
)
def test_llm_sector_selector_can_be_opted_in(monkeypatch, setting, enabled):
    """Verify that llm sector selector can be opted in."""
    requests = []

    class Client:
        def __init__(self, **_kwargs):
            """Initialize the test double and its configured state."""
            self.responses = self

        def create(self, **kwargs):
            """Return a configured fake response for the test request."""
            requests.append(kwargs)
            return SimpleNamespace(output_text='{"selected_sectors":["finance"]}')

    monkeypatch.setattr("isthmus.query.OpenAI", Client)
    monkeypatch.setenv("OPENAI_API_KEY", "test-key")
    monkeypatch.setenv("ISTHMUS_LLM_SECTOR_SELECTION", setting)
    selector = sector_selector_from_environment(enabled=enabled)

    assert selector is not None
    assert selector.select("travel costs", {"finance": 0.8}, ("finance",)) == ("finance",)
    assert requests[0]["model"] == "gpt-4o-mini"


def test_llm_sector_selector_rejects_invalid_opt_in_value(monkeypatch):
    """Verify that llm sector selector rejects invalid opt in value."""
    monkeypatch.setenv("ISTHMUS_LLM_SECTOR_SELECTION", "sometimes")

    with pytest.raises(RuntimeError, match="must be true or false"):
        sector_selector_from_environment()


def test_complete_single_document_is_sufficient():
    """Verify that complete single document is sufficient."""
    selected, assessments = rerank_documents(
        [package("complete", 0.9, {"main", "exception"}), package("redundant", 0.95, {"main"})],
        plan(("main", "exception")),
        target_documents=1,
    )
    assert selected == ("complete",)
    assert [item.document_id for item in assessments if item.selected] == ["complete"]


def test_marginal_policy_stops_redundant_documents_before_the_target():
    """Verify that marginal policy stops redundant documents before the target."""
    selected, _ = rerank_documents(
        [package("a", 0.95, {"main"}), package("b", 0.7, {"main"}), package("c", 0.1, {"main"})],
        plan(("main",)),
        target_documents=3,
    )
    assert selected == ("a",)


def test_marginal_policy_keeps_near_best_documents_up_to_the_target():
    evidence = [
        package("a", 0.9, {"main"}), package("b", 0.89, {"main"}),
        package("c", 0.88, {"main"}), package("unsupported", 0.9, set()),
        package("far", 0.5, {"main"}),
    ]
    assert rerank_documents(evidence, plan(("main",)), target_documents=2)[0] == ("a", "b")
    assert rerank_documents(evidence, plan(("main",)), target_documents=5)[0] == ("a", "b", "c")
    assert rerank_documents(evidence, plan(("main",)), relevance_margin=None)[0] == ("a",)


def test_fixed_target_policy_can_be_compared_with_marginal_policy():
    """Verify that fixed target policy can be compared with marginal policy."""
    evidence = [
        package("a", 0.95, {"main"}),
        package("b", 0.9, {"main"}),
        package("c", 0.1, {"main"}),
    ]

    selected, _ = rerank_documents(
        evidence,
        plan(("main",)),
        target_documents=3,
        selection_policy="fixed_target",
    )

    assert selected == ("a", "b")


def test_retrieval_rank_policy_preserves_candidate_order():
    """Choose candidates in retrieval order even when their package scores differ."""
    evidence = [
        package("first-candidate", 0.1, {"main"}),
        package("second-candidate", 0.95, {"main"}),
    ]

    selected, _ = rerank_documents(
        evidence,
        plan(("main",)),
        max_documents=1,
        selection_policy="retrieval_rank",
    )

    assert selected == ("first-candidate",)


def test_diverse_hits_limit_repeated_documents_before_filling_remaining_slots():
    hits = tuple(
        SearchHit(Chunk(str(rank), doc, "sector", doc, rank), 0.9, rank)
        for rank, doc in enumerate(("a", "a", "a", "a", "b", "c"), 1)
    )
    assert [hit.rank for hit in diversify_hits(hits, 4)] == [1, 2, 5, 6]
    assert [hit.rank for hit in diversify_hits(hits[:4], 3)] == [1, 2, 3]
    assert diversify_hits(hits, 0) == ()


def test_retrieval_evidence_policy_combines_retrieval_order_and_package_scores():
    evidence = [
        package("first", 0.1, {"main"}),
        package("second", 0.9, {"main"}),
        package("third", 0.7, {"main"}),
    ]
    selected, assessments = rerank_documents(
        evidence, plan(("main",)), target_documents=2, max_documents=3,
        selection_policy="retrieval_evidence",
    )
    assert selected == ("second", "first")
    assert [item.document_id for item in assessments if item.selected] == ["first", "second"]
    assert "retrieval" in assessments[0].explanation.lower()
    assert assessments[2].score == pytest.approx(0.65 * 0.45 * 0.7 + 0.35 / 3)


def test_retrieval_evidence_policy_rejects_empty_packages():
    empty = replace(package("empty", 0.9, {"main"}), included_chunk_ids=())
    selected, _ = rerank_documents(
        [empty, package("useful", 0.5, {"main"})], plan(("main",)),
        selection_policy="retrieval_evidence",
    )
    assert selected == ("useful",)


def test_unique_exception_evidence_outranks_a_redundant_document():
    """Verify that unique exception evidence outranks a redundant document."""
    selected, _ = rerank_documents(
        [
            package("policy", 0.92, {"main"}),
            package("duplicate", 0.95, {"main"}),
            package("qualification", 0.70, {"exception"}),
        ],
        plan(("main", "exception")),
        target_documents=1,
        max_documents=3,
    )
    assert selected == ("duplicate", "qualification")


def test_more_than_target_documents_can_cover_distinct_requirements():
    """Verify that more than target documents can cover distinct requirements."""
    evidence = [
        package(f"doc-{number}", score, {f"r{number}"})
        for number, score in enumerate((0.95, 0.8, 0.6, 0.3), start=1)
    ]
    selected, _ = rerank_documents(
        evidence,
        plan(("r1", "r2", "r3", "r4")),
        target_documents=3,
        max_documents=5,
    )
    assert selected == ("doc-1", "doc-2", "doc-3", "doc-4")


def test_marginal_policy_stops_redundant_documents_when_coverage_is_incomplete():
    """Verify that marginal policy stops redundant documents when coverage is incomplete."""
    evidence = [
        package("a", 0.9, {"main"}),
        package("b", 0.8, {"main"}),
        package("c", 0.7, {"main"}),
    ]
    selected, _ = rerank_documents(evidence, plan(("main", "missing")), target_documents=2)
    assert selected == ("a",)


def test_near_ties_use_score_then_id_not_input_order():
    """Verify that near ties use score then id not input order."""
    evidence = [package("z", 0.9, {"main"}), package("a", 0.9, {"main"})]
    assert rerank_documents(evidence, plan(("main",)), target_documents=1)[0] == ("a",)
    assert rerank_documents(list(reversed(evidence)), plan(("main",)), target_documents=1)[0] == ("a",)


def test_document_relevance_ignores_traversal_only_chunks():
    """Rank documents by included evidence rather than excluded navigation chunks."""
    traversal_biased = replace(
        package("a", 0.9, {"main"}),
        visited_chunk_ids=("navigation", "evidence-a"),
        included_chunk_ids=("evidence-a",),
        similarities={"navigation": 0.99, "evidence-a": 0.2},
    )
    evidence_relevant = package("b", 0.8, {"main"})

    selected, assessments = rerank_documents(
        [traversal_biased, evidence_relevant],
        plan(("main",)),
        target_documents=1,
        max_documents=1,
    )

    assert selected == ("b",)
    relevance = {item.document_id: item.relevance_score for item in assessments}
    assert relevance == {"a": pytest.approx(0.2), "b": pytest.approx(0.8)}


def test_marginal_partial_coverage_is_selected_before_complete_evidence():
    """Verify that marginal partial coverage is selected before complete evidence."""
    evidence = [
        replace(package("first", 0.9, {"r1"}), requirement_scores={"r1": 1.0}),
        replace(package("partial", 1.0, set()), requirement_scores={"r2": 0.71}),
        replace(package("complete", 0.0, {"r2"}), requirement_scores={"r2": 0.72}),
    ]
    selected, _ = rerank_documents(evidence, plan(("r1", "r2")), target_documents=1)
    assert selected == ("first", "partial", "complete")
