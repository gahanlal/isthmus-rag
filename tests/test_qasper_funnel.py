from isthmus.models import Chunk, EvidencePackage, QueryPlan, RetrievalResult, SearchHit

from evaluation.qasper_funnel import funnel_chunks, hybrid_first


def test_hybrid_first_reserves_top_hit_without_duplicate_chunks():
    first = Chunk("first", "a", "sector", "top", 1)
    second = Chunk("second", "b", "sector", "other", 1)
    hits = (SearchHit(first, 0.9, 1),)

    assert hybrid_first(hits, (second, first)) == (first, second)
    assert hybrid_first((), (second,)) == (second,)


def test_funnel_distinguishes_visited_included_selected_and_context():
    a = Chunk("a", "doc-a", "one", "seed", 1)
    b = Chunk("b", "doc-a", "one", "visited only", 2)
    c = Chunk("c", "doc-b", "two", "other sector", 1)
    package = EvidencePackage(
        document_id="doc-a",
        seed_chunk_ids=("a",),
        visited_chunk_ids=("a", "b"),
        included_chunk_ids=("a",),
        similarities={"a": 0.9, "b": 0.1},
        paths=(),
        relationship_types_followed=(),
        supported_requirements=frozenset(),
        token_count=1,
        explanation="",
    )
    result = RetrievalResult(
        query_plan=QueryPlan("q", "factual", (), False, False),
        global_hits=(SearchHit(a, 0.9, 1), SearchHit(c, 0.8, 2)),
        sector_scores={"one": 0.9, "two": 0.5},
        selected_sector_ids=("one",),
        candidate_document_ids=("doc-a",),
        evidence_packages=(package,),
        document_assessments=(),
        selected_document_ids=("doc-a",),
        context=(a,),
        evidence_coverage={},
        expansion_order=("doc-a",),
    )

    stages = funnel_chunks(result, {chunk.id: chunk for chunk in (a, b, c)})
    assert stages["hybrid_hits"] == (a, c)
    assert stages["sector_eligible_hits"] == stages["candidate_hits"] == (a,)
    assert stages["graph_visited"] == (a, b)
    assert stages["graph_included"] == stages["selected_packages"] == stages["final_context"] == (a,)
