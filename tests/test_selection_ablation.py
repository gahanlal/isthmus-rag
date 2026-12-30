import json

import pytest

from evaluation.selection_ablation import cross_encoder_hits, technical_corpus
from isthmus.models import Chunk, SearchHit


def test_cross_encoder_ranking_preserves_similarity_and_replaces_rank():
    first = Chunk("first", "a", "sector", "first", 1)
    second = Chunk("second", "b", "sector", "second", 1)
    hits = (SearchHit(first, 0.3, 1, 1.0), SearchHit(second, 0.7, 2, 0.0))

    reordered = cross_encoder_hits(hits, (second, first))
    assert [(hit.chunk.id, hit.rank, hit.retrieval_score, hit.similarity) for hit in reordered] == [
        ("second", 1, 1.0, 0.7), ("first", 2, 0.0, 0.3),
    ]
    with pytest.raises(ValueError, match="permutation"):
        cross_encoder_hits(hits, (first, first))


def test_technical_corpus_includes_unlabeled_source_notes(tmp_path):
    source = tmp_path / "source.json"
    source.write_text(json.dumps([
        {"contexts": [{"filename": "labeled", "text": "first"}]},
        {"contexts": [{"filename": "unlabeled", "text": "second"}], "is_impossible": True},
    ]), encoding="utf-8")

    assert technical_corpus(source) == [
        {"document_id": "labeled", "text": "first"},
        {"document_id": "unlabeled", "text": "second"},
    ]
