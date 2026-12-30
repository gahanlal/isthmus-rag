from dataclasses import replace

import pytest

from conftest import FakeEmbeddingProvider
from isthmus.context import budget_neighborhoods
from isthmus.demo import build_demo
from isthmus.models import Chunk, SearchHit


def test_budgeted_neighborhood_keeps_top_seed_and_orders_its_neighbors():
    result = build_demo(FakeEmbeddingProvider()).query("travel")
    chunks = tuple(Chunk(str(i), "doc", "sector", str(i), i) for i in range(1, 7))
    result = replace(
        result,
        context=chunks,
        global_hits=(SearchHit(chunks[4], 0.9, 1), SearchHit(chunks[0], 0.8, 2)),
    )
    count = lambda items: 1 + len(items) * 2
    selected = budget_neighborhoods(result, 7, count)
    assert [chunk.id for chunk in selected] == ["4", "5", "6"]
    assert count(selected) <= 7


def test_seed_first_budget_preserves_multiple_documents_before_neighbors():
    result = build_demo(FakeEmbeddingProvider()).query("travel")
    chunks = (
        Chunk("a1", "a", "sector", "seed a", 1),
        Chunk("a2", "a", "sector", "neighbor a", 2),
        Chunk("b1", "b", "sector", "seed b", 1),
    )
    result = replace(result, context=chunks, global_hits=(
        SearchHit(chunks[0], 0.9, 1), SearchHit(chunks[2], 0.8, 2),
    ))
    count = lambda items: len(items)
    assert [c.id for c in budget_neighborhoods(result, 2, count)] == ["a1", "a2"]
    assert [c.id for c in budget_neighborhoods(result, 2, count, seed_first=True)] == ["a1", "b1"]


def test_budget_counts_serialized_cost_and_skips_oversized_chunks():
    result = build_demo(FakeEmbeddingProvider()).query("travel")
    chunks = (
        Chunk("one", "doc", "sector", "large", 1),
        Chunk("two", "doc", "sector", "small", 2),
    )
    result = replace(result, context=chunks, global_hits=(SearchHit(chunks[0], 0.9, 1),))
    count = lambda items: 2 + sum(100 if chunk.id == "one" else 3 for chunk in items)
    assert budget_neighborhoods(result, 5, count) == (chunks[1],)
    with pytest.raises(ValueError, match="empty context"):
        budget_neighborhoods(result, 1, count)


def test_budgeted_neighborhood_can_clip_top_seed_and_recalculate_metadata():
    result = build_demo(FakeEmbeddingProvider()).query("travel")
    chunk = Chunk("one", "doc", "sector", "one two three four", 1, embedding=(1.0,), content_hash="old")
    result = replace(result, context=(chunk,), global_hits=(SearchHit(chunk, 0.9, 1),))
    selected = budget_neighborhoods(result, 3, lambda items: 1 + sum(len(c.content.split()) for c in items))
    assert selected[0].content == "one two"
    assert selected[0].token_count == 2
    assert selected[0].content_hash == ""
    assert selected[0].embedding == ()


@pytest.mark.parametrize("value", [-1, 1.5, True])
def test_budgeted_neighborhood_rejects_invalid_token_counts(value):
    result = build_demo(FakeEmbeddingProvider()).query("travel")
    with pytest.raises(ValueError, match="token counter"):
        budget_neighborhoods(result, 10, lambda _: value)
