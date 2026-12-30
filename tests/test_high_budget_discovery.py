from types import SimpleNamespace

import pytest

from evaluation.high_budget_discovery import ranked_document_prefixes, report_cases
from isthmus.models import Chunk, SearchHit


def test_report_cases_preserves_order_and_checks_document_identity():
    records = [
        {"id": "q1", "document_id": "a"},
        {"id": "q2", "document_id": "b"},
    ]
    report = {
        "data_sha256": "hash", "sample_size": 2,
        "per_case": [{"case_id": "q2", "document_id": "b"}, {"case_id": "q1", "document_id": "a"}],
    }
    assert [row["id"] for row in report_cases(records, report, "hash")] == ["q2", "q1"]
    report["per_case"][0]["document_id"] = "a"
    with pytest.raises(ValueError, match="invalid or duplicate"):
        report_cases(records, report, "hash")


def test_document_prefix_baseline_uses_unique_ranked_documents_in_source_order():
    chunks = [
        Chunk("a2", "a", "sector", "a2", 2),
        Chunk("a1", "a", "sector", "a1", 1),
        Chunk("b1", "b", "sector", "b1", 1),
        Chunk("c1", "c", "sector", "c1", 1),
    ]
    index = SimpleNamespace(chunks={chunk.id: chunk for chunk in chunks})
    hits = (SearchHit(chunks[2], 0.9, 1), SearchHit(chunks[1], 0.8, 2), SearchHit(chunks[0], 0.7, 3))

    assert [chunk.id for chunk in ranked_document_prefixes(index, hits, 2)] == ["b1", "a1", "a2"]
