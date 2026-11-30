import csv
import hashlib
import json
from collections import Counter
import zipfile

import pytest
import tiktoken

from evaluation import evidence_domains as domains
from evaluation.contract_context_benchmark import MODEL, build_chunks, evidence_coverage
from evaluation.contract_context_improved import annotation_overlap
from evaluation.qasper_rag_comparison import sources
from isthmus.models import Document


def test_privacy_records_preserve_sentence_offsets_and_sampling(tmp_path):
    path = tmp_path / "privacy.tsv"
    fields = ["SentID", "DocID", "Segment", "QueryID", "Query", "Any_Relevant"]
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, delimiter="\t")
        writer.writeheader()
        for doc in range(8):
            for query in range(11):
                for position, text in enumerate(("First sentence.", "Relevant sentence.")):
                    writer.writerow({
                        "SentID": f"d{doc}_{position}", "DocID": f"d{doc}", "Segment": text,
                        "QueryID": f"q{doc}-{query}", "Query": "What?", "Any_Relevant":
                            "Relevant" if position == 1 else "Not Relevant",
                    })
    records = domains.privacy_records(path)
    sample = domains.sample_records(records, "privacy", lambda text: len(text.split()))
    assert Counter(row["document_id"] for row in sample) == {f"d{i}": 10 for i in range(8)}
    for row in sample:
        start, end = row["spans"][0]
        assert row["text"][start:end] == "Relevant sentence."


def test_sampling_excludes_oversized_generated_requirements(monkeypatch):
    monkeypatch.setattr(domains, "SAMPLE_SIZE", 1)
    records = [
        {"id": "too-long", "document_id": "a", "query": "unless " + "word " * 250},
        {"id": "valid", "document_id": "b", "query": "What happened?"},
    ]
    assert domains.sample_records(records, "technical", lambda text: len(text.split()))[0]["id"] == "valid"


def test_finance_evidence_includes_table_header_and_validates_original_text(tmp_path):
    path = tmp_path / "finance.json"
    row = {
        "id": "id", "filename": "page", "pre_text": ["Before."], "post_text": ["After."],
        "table": [["Year", "Value"], ["2020", "50"]],
        "qa": {"question": "How much?", "gold_inds": {"table_1": "2020 50", "text_1": "After."}},
    }
    path.write_text(json.dumps([row]), encoding="utf-8")
    record = domains.finance_records(path)[0]
    assert [record["text"][a:b] for a, b in record["spans"]] == [
        "Year | Value | 2020 | 50", "After."
    ]
    row["qa"]["gold_inds"]["text_1"] = "Different."
    path.write_text(json.dumps([row]), encoding="utf-8")
    with pytest.raises(ValueError, match="differs"):
        domains.finance_records(path)


def test_technical_records_require_one_exact_normalized_answer(tmp_path):
    path = tmp_path / "technical.json"
    row = {
        "id": "id", "is_impossible": False, "question": "What?", "answer": "Fix issue",
        "contexts": [{"filename": "note", "text": "Try FIX\nissue now."}],
    }
    path.write_text(json.dumps([row]), encoding="utf-8")
    record = domains.technical_records(path)[0]
    start, end = record["spans"][0]
    assert record["text"][start:end] == "FIX\nissue"
    row["contexts"][0]["text"] += " fix issue"
    path.write_text(json.dumps([row]), encoding="utf-8")
    assert not domains.technical_records(path)


def test_regulatory_records_use_original_passages_and_exclude_cross_document(monkeypatch, tmp_path):
    archive_path = tmp_path / "documents.zip"
    passages = [
        {"ID": "a", "Passage": "A first rule."},
        {"ID": "b", "Passage": "A second rule."},
    ]
    with zipfile.ZipFile(archive_path, "w") as archive:
        archive.writestr("StructuredRegulatoryDocuments/1.json", json.dumps(passages))
    monkeypatch.setattr(domains, "REGULATORY_DOCUMENTS_SHA256", hashlib.sha256(archive_path.read_bytes()).hexdigest())
    labeled = [{**passage, "DocumentID": 1} for passage in passages]
    row = {"QuestionID": "q", "Question": "Which rules?", "Passages": labeled}
    path = tmp_path / "questions.json"
    path.write_text(json.dumps([row]), encoding="utf-8")
    record = domains.regulatory_records(path, archive_path)[0]
    assert [record["text"][a:b] for a, b in record["spans"]] == ["A first rule.", "A second rule."]
    row["Passages"][1]["DocumentID"] = 2
    path.write_text(json.dumps([row]), encoding="utf-8")
    assert not domains.regulatory_records(path, archive_path)
    row["Passages"][1]["DocumentID"] = 1
    row["Passages"][1]["Passage"] = "Different."
    path.write_text(json.dumps([row]), encoding="utf-8")
    with pytest.raises(ValueError, match="differs"):
        domains.regulatory_records(path, archive_path)


def test_medical_records_construct_faq_and_answer_offsets(tmp_path):
    path = tmp_path / "medical.zip"
    xml = """<Document id="1"><QAPairs>
    <QAPair><Question qid="1-1">First question?</Question><Answer>First answer.</Answer></QAPair>
    <QAPair><Question qid="1-2">Second question?</Question><Answer>Second answer.</Answer></QAPair>
    </QAPairs></Document>"""
    with zipfile.ZipFile(path, "w") as archive:
        archive.writestr("MedQuAD-master/5_NIDDK_QA/1.xml", xml)
    records = domains.medical_records(path)
    assert len(records) == 2
    start, end = records[1]["spans"][0]
    assert records[1]["text"][start:end] == "Second answer."
    assert "First question?" in records[1]["text"]


def test_verify_rejects_tampered_source_and_token_count(monkeypatch):
    monkeypatch.setattr(domains, "SAMPLE_SIZE", 1)
    monkeypatch.setattr(domains, "MODES", {"cap": 256})
    monkeypatch.setattr(domains, "ARMS", ("single",))
    monkeypatch.setattr(domains, "summarize", lambda report: {})
    record = {"id": "q", "document_id": "doc", "query": "What?", "text": "One two three", "spans": [(4, 7)]}
    count = lambda text: len(text.split())
    chunks, offsets = build_chunks(record["text"], "doc", count)
    evidence = sources(chunks, {"doc": Document("doc", "doc", "evidence")})
    payload = json.dumps(evidence, ensure_ascii=False)
    item = {
        "sources": evidence, "context_sha256": hashlib.sha256(payload.encode()).hexdigest(),
        "evidence_tokens": len(tiktoken.encoding_for_model(MODEL).encode(payload)),
        "retrieval": evidence_coverage(record["text"], record["spans"], [0], chunks, offsets),
        "annotation_overlap": annotation_overlap(record["text"], record["spans"], [0], chunks, offsets),
    }
    report = {"config": {"domain": "privacy"}, "summary": {}, "cases": {"q": {
        "document_id": "doc", "query": "What?",
        "document_sha256": hashlib.sha256(record["text"].encode()).hexdigest(),
        "gold_spans": [[4, 7]], "arms": {"cap": {"single": item}},
    }}}
    assert domains.verify(report, [record], count)["contexts"] == 1
    item["evidence_tokens"] += 1
    with pytest.raises(ValueError, match="token cap"):
        domains.verify(report, [record], count)
    item["evidence_tokens"] -= 1
    evidence[0]["content"] = "One wrong"
    payload = json.dumps(evidence, ensure_ascii=False)
    item["context_sha256"] = hashlib.sha256(payload.encode()).hexdigest()
    item["evidence_tokens"] = len(tiktoken.encoding_for_model(MODEL).encode(payload))
    with pytest.raises(ValueError, match="Source differs"):
        domains.verify(report, [record], count)
