import tiktoken

from evaluation.evidence_discovery import score_context
from isthmus.models import Chunk, Document


def test_open_corpus_scoring_counts_only_gold_document_evidence():
    record = {"document_id": "gold", "text": "alpha gold beta", "spans": [(6, 10)]}
    gold = Chunk("g", "gold", "evidence", "alpha gold beta", 1)
    other = Chunk("o", "other", "evidence", "gold extra", 1)
    documents = {name: Document(name, name, "evidence") for name in ("gold", "other")}
    encoding = tiktoken.get_encoding("cl100k_base")

    measured = score_context(record, (gold, other), {"g": (0, 15)}, documents, encoding)
    assert measured["document_hit"] == 1
    assert measured["span_recall"] == 1
    assert measured["unannotated_word_fraction"] == 0.8

    missing = score_context(record, (other,), {"g": (0, 15)}, documents, encoding)
    assert missing["document_hit"] == 0
    assert missing["span_recall"] == 0
    assert missing["unannotated_word_fraction"] == 1
