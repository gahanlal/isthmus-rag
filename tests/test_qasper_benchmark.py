"""Test QASPER evidence mapping, paragraph chunking, and retrieval metrics."""

from evaluation.qasper_benchmark import (
    QasperQuestion,
    _normalize_text,
    _paired_bootstrap,
    _question_audit,
    _score_result,
    build_questions,
    prepare_document,
)
from isthmus.evaluation.baselines import BaselineResult
from isthmus.models import Chunk


class SmallTokenProvider:
    provider_id = "test-qasper"
    max_input_tokens = 3

    def count_tokens(self, text):
        return len(text.split())

    def embed_many(self, texts):
        return tuple((1.0, 0.0) for _ in texts)

    def embed(self, text):
        return self.embed_many([text])[0]


def _record():
    return {
        "id": "paper-1",
        "title": "A test paper",
        "abstract": "A short abstract.",
        "full_text": {
            "section_name": ["Method", "Results"],
            "paragraphs": [
                ["First paragraph has several words for splitting."],
                ["Another evidence paragraph."],
            ],
        },
        "qas": {
            "question": ["What does the method do?"],
            "question_id": ["q-1"],
            "answers": [{
                "answer": [
                    {
                        "unanswerable": False,
                        "evidence": ["First paragraph has several words for splitting."],
                    },
                    {
                        "unanswerable": True,
                        "evidence": [],
                    },
                ],
            }],
        },
    }


def test_normalized_evidence_maps_to_paragraph_without_using_answer_text():
    question = build_questions(_record())[0]

    assert question.answerability == "mixed"
    assert len(question.evidence_items) == 1
    assert question.evidence_items[0].paragraph_ids == frozenset({(0, 0)})
    assert question.unmapped_evidence_items == 0
    assert _normalize_text(" A  Test\nPAPER ") == "a test paper"


def test_prepare_document_preserves_paragraph_identity_and_sequential_edges():
    document, chunks, relationships = prepare_document(_record(), SmallTokenProvider())
    paragraph_chunks = [
        chunk for chunk in chunks
        if chunk.chunk_type == "paragraph"
    ]

    assert document.id == "qasper:paper-1"
    assert len(paragraph_chunks) == 4
    assert {
        chunk.source_location for chunk in paragraph_chunks
    } == {
        "section:0:paragraph:0",
        "section:1:paragraph:0",
    }
    assert all(
        chunk.source_location == "section:0:paragraph:0"
        for chunk in paragraph_chunks[:3]
    )
    assert all(
        len(chunk.content.split()) <= SmallTokenProvider.max_input_tokens
        for chunk in chunks
    )
    assert len(relationships) >= 2 * (len(chunks) - 1)


def test_audit_counts_questions_with_no_exactly_mapped_evidence():
    record = _record()
    record["qas"]["answers"] = [{
        "answer": [{
            "unanswerable": False,
            "evidence": ["evidence text absent from the source"],
        }],
    }]
    question = build_questions(record)[0]

    audit = _question_audit((question,))

    assert question.evidence_items == ()
    assert question.unmapped_evidence_items == 1
    assert audit["answerable_without_mapped_evidence"] == 1
    assert audit["unmapped_evidence_references"] == 1


def test_paired_bootstrap_uses_matching_question_ids():
    rows = [
        {"baseline": "left", "question_id": "q-1", "metric": 2.0},
        {"baseline": "left", "question_id": "q-2", "metric": 3.0},
        {"baseline": "right", "question_id": "q-1", "metric": 1.0},
        {"baseline": "right", "question_id": "q-2", "metric": 2.0},
    ]

    comparison = _paired_bootstrap(
        rows,
        "left",
        "right",
        ("metric",),
        resamples=100,
    )

    assert comparison["paired_questions"] == 2
    assert comparison["metrics"]["metric"]["paired_cases"] == 2
    assert comparison["metrics"]["metric"]["mean_delta"] == 1.0
    assert comparison["metrics"]["metric"]["ci95"] == [1.0, 1.0]


def test_empty_paragraphs_do_not_shift_evidence_coordinates():
    record = _record()
    record["full_text"]["paragraphs"][0].insert(0, "")
    question = build_questions(record)[0]
    _, chunks, _ = prepare_document(record, SmallTokenProvider())

    assert question.evidence_items[0].paragraph_ids == frozenset({(0, 1)})
    assert {
        chunk.source_location
        for chunk in chunks
        if chunk.chunk_type == "paragraph"
    } == {
        "section:0:paragraph:1",
        "section:1:paragraph:0",
    }


def test_evidence_metrics_require_the_whole_normalized_evidence_text():
    question = QasperQuestion(
        question_id="q-1",
        document_id="qasper:paper-1",
        query="What is the evidence?",
        answerability="answerable",
        evidence_items=build_questions(_record())[0].evidence_items,
        unmapped_evidence_items=0,
    )
    first = Chunk(
        "qasper:paper-1:c1",
        "qasper:paper-1",
        "qasper",
        "First paragraph has several words",
        1,
        source_location="section:0:paragraph:0",
    )
    second = Chunk(
        "qasper:paper-1:c2",
        "qasper:paper-1",
        "qasper",
        "for splitting.",
        2,
        source_location="section:0:paragraph:0",
    )
    partial_result = BaselineResult(
        "test",
        (first,),
        ("qasper:paper-1",),
        1.0,
    )
    metrics = _score_result(
        question=question,
        result=partial_result,
        paragraph_chunk_ids={(0, 0): frozenset({first.id, second.id})},
        context_size_matched=False,
    )

    assert metrics["evidence_item_recall"] == 0
    assert metrics["complete_evidence_set"] == 0
    assert metrics["evidence_paragraph_hit_recall"] == 1
    assert metrics["complete_evidence_paragraph_recall"] == 0
