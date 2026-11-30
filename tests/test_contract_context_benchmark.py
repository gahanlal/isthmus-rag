import pytest

from evaluation.contract_context_analysis import paired
from evaluation.contract_context_benchmark import (
    build_chunks,
    evidence_coverage,
    is_neighbor_case,
    validate_answer,
)
from evaluation.contract_context_improved import annotation_overlap, safe_decision


def test_adjacent_evidence_crosses_chunk_boundaries():
    text = " ".join(f"w{i}" for i in range(220))
    chunks, offsets = build_chunks(text, "doc", lambda value: len(value.split()))
    first = text.index("w98")
    second = text.index("w101")
    spans = [(first, first + len("w98")), (second, second + len("w101"))]

    assert is_neighbor_case({"spans": [0, 1]}, spans, offsets)
    assert evidence_coverage(text, spans, [0, 1], chunks[:1], offsets)["span_recall"] == 0.5
    result = evidence_coverage(text, spans, [0, 1], chunks[:2], offsets)
    assert result["span_recall"] == 1
    assert not result["complete_document"]


def test_clipped_chunk_cannot_claim_full_span_or_document():
    from dataclasses import replace

    text = "one two three four"
    chunks, offsets = build_chunks(text, "doc", lambda value: len(value.split()))
    clipped = (replace(chunks[0], content="one two"),)

    result = evidence_coverage(text, [(0, len(text))], [0], clipped, offsets)
    assert result["span_recall"] == 0
    assert not result["complete_document"]
    assert evidence_coverage(text, [], [], chunks, offsets)["complete_document"]


def test_model_response_rejects_bad_schema_and_flags_unknown_citations():
    answer = validate_answer('{"decision":"Entailment","citations":["S2"],"reason":"Text."}', {"S1"})
    assert not answer["citation_format_valid"]
    with pytest.raises(ValueError, match="Invalid NLI decision"):
        validate_answer('{"decision":"yes","citations":[],"reason":"Text."}', set())


def test_paired_comparison_preserves_question_pairing():
    result = paired([1, 0, 1, 0], [0, 1, 1, 0])
    assert (result["wins"], result["losses"], result["ties"]) == (1, 1, 2)
    assert result["mean_difference"] == 0
    with pytest.raises(ValueError, match="equally sized"):
        paired([1], [1, 0])


def test_safe_decision_rejects_invalid_citations_and_partial_absence():
    decisive = {"decision": "Contradiction", "citation_format_valid": True}
    assert safe_decision(decisive, False) == "Contradiction"
    assert safe_decision({**decisive, "citation_format_valid": False}, True) == "Unknown"
    absence = {"decision": "NotMentioned", "citation_format_valid": False}
    assert safe_decision(absence, False) == "Unknown"
    assert safe_decision(absence, True) == "NotMentioned"


def test_annotation_overlap_counts_words_and_handles_no_gold_spans():
    from dataclasses import replace

    text = "one two three four"
    chunks, offsets = build_chunks(text, "doc", lambda value: len(value.split()))
    overlap = annotation_overlap(text, [(4, 13)], [0], chunks, offsets)
    assert overlap == {"retrieved_words": 4, "annotated_overlap_words": 2, "unannotated_word_fraction": 0.5}
    assert annotation_overlap(text, [], [], chunks, offsets)["unannotated_word_fraction"] is None
    clipped = (replace(chunks[0], content="one two"),)
    assert annotation_overlap(text, [(4, 13), (4, 7)], [0, 1], clipped, offsets) == {
        "retrieved_words": 2, "annotated_overlap_words": 1, "unannotated_word_fraction": 0.5,
    }
