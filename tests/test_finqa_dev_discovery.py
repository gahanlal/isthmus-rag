import pytest

from evaluation.finqa_dev_discovery import choose_cases


def test_choose_cases_samples_distinct_pages_reproducibly():
    records = [
        {"id": "a1", "document_id": "a", "query": "first question"},
        {"id": "a2", "document_id": "a", "query": "second question"},
        {"id": "b1", "document_id": "b", "query": "third question"},
        {"id": "c1", "document_id": "c", "query": "oversized"},
    ]
    count = lambda text: 257 if "oversized" in text else 10
    result = choose_cases(records, count, 2)

    assert result == choose_cases(records, count, 2)
    assert {record["document_id"] for record in result} == {"a", "b"}
    with pytest.raises(ValueError, match="Not enough eligible"):
        choose_cases(records, count, 3)
