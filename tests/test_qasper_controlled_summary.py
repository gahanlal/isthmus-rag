import pytest

from evaluation.qasper_controlled_qa import ARMS, MODES
from evaluation.qasper_controlled_summary import summarize


def test_summary_checks_cost_model_and_context_caps():
    item = {
        "answer": "answer", "model": "gpt-4o-mini-2024-07-18",
        "evidence_tokens": 40, "retrieval": {"evidence_item_recall": 0.5, "document_hit": 1.0},
        "citation": {"format_valid": True}, "generation_ms": 10,
        "usage": {"input_tokens": 100, "output_tokens": 10}, "estimated_usd": 0.01,
    }
    report = {
        "config": {"question_ids": ["one"]}, "estimated_usd": 0.08,
        "cases": {"one": {
            "answerability": "answerable", "matched_token_cap": 40,
            "arms": {mode: {arm: dict(item) for arm in ARMS} for mode in MODES},
        }},
    }

    summary = summarize(report)

    assert summary["model_requests"]["gpt-4o-mini-2024-07-18"] == 8
    assert summary["contexts"]["matched"]["hybrid"]["mean_evidence_recall"] == 0.5
    report["cases"]["one"]["arms"]["matched"]["hybrid"]["evidence_tokens"] = 41
    with pytest.raises(ValueError, match="exceed"):
        summarize(report)
