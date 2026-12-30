import json

import pytest

from evaluation.selection_target_sweep import excluded_documents


def test_exclude_reports_deduplicates_source_documents_and_rejects_bad_rows(tmp_path):
    report = tmp_path / "report.json"
    report.write_text(json.dumps({"per_case": [
        {"document_id": "a"}, {"document_id": "b"}, {"document_id": "a"},
    ]}), encoding="utf-8")
    assert excluded_documents([report]) == {"a", "b"}

    report.write_text(json.dumps({"per_case": [{"document_id": ""}]}), encoding="utf-8")
    with pytest.raises(ValueError, match="Invalid document ID"):
        excluded_documents([report])
