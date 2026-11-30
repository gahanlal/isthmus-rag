"""Test evaluation dataset loading, baseline execution, and index-label validation."""

from io import StringIO
import json

import pytest

from isthmus.evaluation.dataset import load_dataset_stream
from isthmus.evaluation.runner import evaluate_dataset
from isthmus.evaluation.sample import build_sample_evaluation
from conftest import FakeEmbeddingProvider


def test_dataset_loader_parses_evidence_and_requirement_labels():
    """Verify that dataset loader parses evidence and requirement labels."""
    dataset = load_dataset_stream(
        StringIO(
            json.dumps(
                {
                    "id": "q1",
                    "query": "What exception applies?",
                    "evidence_chunk_ids": ["chunk-a"],
                    "exception_chunk_ids": ["chunk-a"],
                    "supporting_document_ids": ["doc-a"],
                    "requirement_chunk_ids": {"exception": ["chunk-a"]},
                }
            )
        )
    )

    assert dataset[0].evidence_chunk_ids == frozenset({"chunk-a"})
    assert dataset[0].exception_chunk_ids == frozenset({"chunk-a"})
    assert dataset[0].requirement_chunk_ids == {
        "exception": frozenset({"chunk-a"})
    }


def test_evaluation_runs_all_eight_retrieval_baselines():
    """Verify that evaluation runs every baseline and ablation arm."""
    index, cases = build_sample_evaluation(FakeEmbeddingProvider())

    report = evaluate_dataset(index, cases)

    assert report.case_count == 3
    assert len(report.per_case) == 24
    assert set(report.summary) == {
        "A: top-k",
        "B: fixed window",
        "C: adaptive graph",
        "D: sector + graph",
        "E: document reranking",
        "F: hybrid BM25 + vector",
        "G: single-seed BFS",
        "H: multi-seed BFS without QUALIFIES",
    }
    assert report.summary["E: document reranking"]["evidence_recall"] == 1.0
    assert 0.0 <= report.summary["E: document reranking"][
        "gold_evidence_token_precision"
    ] <= 1.0
    assert report.summary["E: document reranking"][
        "gold_evidence_tokens_per_1000_context_tokens"
    ] >= 0.0
    hybrid_case = next(
        case for case in report.per_case
        if case.baseline == "F: hybrid BM25 + vector"
    )
    assert "hybrid_fusion_ms" in hybrid_case.stage_latency_ms
    assert "mean_query_embedding_ms" in report.summary["A: top-k"]


def test_dataset_loader_rejects_missing_gold_evidence():
    """Verify that dataset loader rejects missing gold evidence."""
    with pytest.raises(ValueError, match="evidence_chunk_ids"):
        load_dataset_stream(
            StringIO(
                json.dumps(
                    {
                        "id": "q1",
                        "query": "What happened?",
                        "evidence_chunk_ids": [],
                    }
                )
            )
        )


def test_evaluation_rejects_labels_not_in_index():
    """Verify that evaluation rejects labels not in index."""
    index, cases = build_sample_evaluation(FakeEmbeddingProvider())
    from dataclasses import replace

    invalid_case = replace(cases[0], evidence_chunk_ids=frozenset({"missing"}))
    with pytest.raises(ValueError, match="unknown chunk IDs"):
        evaluate_dataset(index, (invalid_case,))
