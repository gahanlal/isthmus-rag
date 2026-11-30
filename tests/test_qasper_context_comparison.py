import pytest

from evaluation.qasper_context_comparison import ARMS, analyze


def _case(identifier, answerability, evidence):
    return {
        "question_id": identifier,
        "gold_document_id": f"paper-{identifier}",
        "answerability": answerability,
        "arms": {
            arm: {"retrieval": {
                "question_id": identifier,
                "baseline": arm,
                "context_words": 100,
                "context_size_matched": True,
                "document_hit": 1.0,
                "document_precision": 0.5,
                "evidence_item_recall": evidence if arm == "isthmus" else 0.0,
                "complete_evidence_set": evidence if arm == "isthmus" else 0.0,
                "gold_evidence_word_precision": evidence if arm == "isthmus" else 0.0,
            }}
            for arm in ARMS
        },
    }


def test_comparison_counts_paired_outcomes_and_excludes_unanswerable_evidence():
    cases = [_case("a", "answerable", 1.0), _case("b", "unanswerable", 1.0)]

    report = analyze(cases, resamples=20)

    metric = report["isthmus_minus"]["hybrid"]["metrics"]["evidence_item_recall"]
    assert (metric["paired_cases"], metric["wins"], metric["ties"], metric["losses"]) == (1, 1, 0, 0)
    assert metric["mean_delta"] == 1.0
    assert report["arms"]["isthmus"]["document_hit"]["cases"] == 2
    assert report["arms"]["isthmus"]["evidence_item_recall"]["cases"] == 1


def test_comparison_rejects_mismatched_contexts():
    case = _case("a", "answerable", 1.0)
    case["arms"]["hybrid"]["retrieval"]["context_words"] = 99

    with pytest.raises(ValueError, match="matched word"):
        analyze([case], resamples=20)
