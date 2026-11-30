import pytest

from evaluation.qasper_controlled_review import LABELS, select_reviews, summarize


def test_review_summary_uses_frozen_blind_order_and_excludes_unanswerable_pairs():
    cases = {identifier: {"answerability": category} for identifier, category in (
        ("a", "answerable"), ("b", "answerable"), ("m", "mixed"), ("u", "unanswerable")
    )}
    reviews = {"cases": [
        {
            "question_id": identifier, "mode": mode,
            "labels": {
                label: {
                    "correctness": "indeterminate" if cases[identifier]["answerability"] == "unanswerable" else "correct",
                    "support": "supported", "reason": "Evidence matches.",
                }
                for label in LABELS
            },
        }
        for identifier, mode in select_reviews(cases)
    ]}

    summary = summarize({"cases": cases}, reviews)

    assert summary["counts"]["matched"]["isthmus"]["correctness"]["correct"] == 3
    assert summary["isthmus_vs_other_full_correctness"]["matched"]["hybrid"]["tie"] == 3
    reviews["cases"][0]["labels"]["A"]["correctness"] = "invented"
    with pytest.raises(ValueError, match="Invalid review label"):
        summarize({"cases": cases}, reviews)
