"""Test RepLiQA answerability labels, passage metrics, answer QA, and progress persistence."""

import csv
import json
import os

import pytest

from isthmus.index import SQLiteIndex
from isthmus.models import Chunk, Document
from evaluation.docugami_benchmark import (
    TokenAwareOpenAIEmbeddingProvider,
    TransformersMiniLM,
)
from evaluation.repliqa_answer_qa import (
    _answerability_counts,
    _apply_cost_estimates,
    _configure_huggingface_token,
    _correct_report_answerability,
    _citation_integrity,
    _is_answerable,
    _looks_like_abstention,
    _paired_bootstrap_differences,
    _paired_qa_bootstrap,
    _passage_metrics,
    _safe_answer_record,
    _write_answer_progress,
    _write_human_review_csv,
    index_corpus,
    stratified_sample,
    validate_rows,
)


def _row(question_id, topic, answer):
    """Create a RepLiQA fixture row with the supplied question and labels."""
    return {
        "document_id": f"doc-{topic}",
        "document_topic": topic,
        "document_path": f"pdfs/{topic}.pdf",
        "document_extracted": "The answer is in this source passage.",
        "question_id": question_id,
        "question": f"Question {question_id}?",
        "answer": answer,
        "long_answer": (
            "The answer is in this source passage."
            if answer != "UNANSWERABLE"
            else "NA"
        ),
    }


def test_openai_embedding_provider_uses_cl100k_chunk_budget(monkeypatch):
    """Keep OpenAI embedding inputs on a token-aware chunk budget."""
    import tiktoken

    class FakeTokenizer:
        @staticmethod
        def encode(text):
            return text.split()

    monkeypatch.setattr(tiktoken, "get_encoding", lambda name: FakeTokenizer())
    monkeypatch.setattr("isthmus.embeddings.OpenAI", lambda **kwargs: object())

    provider = TokenAwareOpenAIEmbeddingProvider(
        "text-embedding-3-small",
        api_key="test",
    )

    assert provider.max_input_tokens == 256
    assert provider.count_tokens("one two three") == 3
    assert provider.provider_id.endswith(":chunk-256-cl100k")


def test_transformers_minilm_mean_pools_and_normalizes(monkeypatch):
    """Verify local MiniLM embeddings are mean-pooled and unit-normalized."""
    import sys
    from types import ModuleType, SimpleNamespace

    import torch

    class FakeTokenizer:
        def encode(self, text, add_special_tokens=True):
            return text.split()

        def __call__(self, texts, **kwargs):
            return {
                "input_ids": torch.tensor([[1, 2] for _ in texts]),
                "attention_mask": torch.tensor([[1, 1] for _ in texts]),
            }

    class FakeModel:
        def to(self, device):
            return self

        def eval(self):
            return self

        def __call__(self, input_ids, attention_mask):
            values = input_ids.to(dtype=torch.float32)
            return SimpleNamespace(
                last_hidden_state=torch.stack((values, values + 1), dim=-1),
            )

    fake_transformers = ModuleType("transformers")
    fake_transformers.AutoTokenizer = SimpleNamespace(
        from_pretrained=lambda model_name: FakeTokenizer()
    )
    fake_transformers.AutoModel = SimpleNamespace(
        from_pretrained=lambda model_name: FakeModel()
    )
    monkeypatch.setitem(sys.modules, "transformers", fake_transformers)

    provider = TransformersMiniLM("fake/model")
    embedding = provider.embed("one two")

    assert len(embedding) == 2
    assert sum(value * value for value in embedding) == pytest.approx(1.0)
    assert provider.count_tokens("one two") == 2
    assert provider.embed_many([]) == ()


def test_index_corpus_persists_checkpoints_and_resumes_without_reembedding(
    monkeypatch,
    tmp_path,
):
    """Keep earlier document embeddings when a later checkpoint fails."""
    records = {
        f"source-{number:02}": {
            "topic": "policy",
            "path": f"source-{number:02}.txt",
            "text": f"document text {number}",
        }
        for number in range(26)
    }

    def prepare(split, source_id, record, _provider):
        index_id = f"repliqa:{split}:{source_id}"
        document = Document(
            index_id,
            source_id,
            record["topic"],
        )
        chunk = Chunk(
            f"{index_id}:c1",
            index_id,
            record["topic"],
            record["text"],
            1,
            token_count=1,
        )
        return document, (chunk,), ()

    monkeypatch.setattr(
        "evaluation.repliqa_answer_qa._prepare_document",
        prepare,
    )

    class CheckpointEmbeddingProvider:
        provider_id = "test:checkpoint-embedding"

        def __init__(self):
            self.calls = 0
            self.batches = []
            self.fail_on_second_call = True

        def embed_many(self, texts):
            if not texts:
                return ()
            self.calls += 1
            self.batches.append(tuple(texts))
            if self.calls == 2 and self.fail_on_second_call:
                self.fail_on_second_call = False
                raise RuntimeError("simulated interruption")
            return tuple((1.0, 0.0) for _ in texts)

        def embed(self, _text):
            return (1.0, 0.0)

    provider = CheckpointEmbeddingProvider()
    database = tmp_path / "repliqa.sqlite"
    with SQLiteIndex(provider, database) as index:
        with pytest.raises(RuntimeError, match="simulated interruption"):
            index_corpus(index, "test", records, provider)
        assert len(provider.batches[0]) == 25
        assert provider.batches[1] == ("document text 25",)
        assert len(index.documents) == 25

    with SQLiteIndex(provider, database) as index:
        index_corpus(index, "test", records, provider)
        assert len(index.documents) == len(records)
        assert provider.calls == 3


def test_stratified_sample_is_deterministic_and_preserves_topic_answerability():
    """Verify that stratified sample is deterministic and preserves topic answerability."""
    rows = [
        _row(f"{topic}-{answerable}-{number}", topic, "Answer" if answerable else "UNANSWERABLE")
        for topic in ("policy", "news")
        for answerable in (True, False)
        for number in range(2)
    ]

    sample = stratified_sample(rows, 4, seed=7)

    assert sample == stratified_sample(rows, 4, seed=7)
    assert {
        (row["document_topic"], row["answer"] == "UNANSWERABLE")
        for row in sample
    } == {
        ("policy", False),
        ("policy", True),
        ("news", False),
        ("news", True),
    }


def test_stratified_sample_uses_long_answer_na_for_unanswerable_labels():
    """Verify that stratified sample uses long answer na for unanswerable labels."""
    rows = []
    for topic in ("policy", "news"):
        for answerable in (True, False):
            for number in range(10):
                row = _row(f"{topic}-{answerable}-{number}", topic, "Answer")
                if not answerable:
                    row["long_answer"] = "NA"
                rows.append(row)

    sample = stratified_sample(rows, 8, seed=7)

    assert {
        (row["document_topic"], _is_answerable(row))
        for row in sample
    } == {
        ("policy", False),
        ("policy", True),
        ("news", False),
        ("news", True),
    }


def test_stratified_sample_balances_exception_wording():
    """Verify that answerable cases with and without exception wording are sampled."""
    rows = []
    for exception in (False, True):
        for number in range(10):
            row = _row(f"q-{exception}-{number}", "policy", "Answer")
            row["question"] = (
                "What exception applies?"
                if exception
                else "What rule applies?"
            )
            rows.append(row)

    sample = stratified_sample(rows, 4, seed=13)

    assert sum("exception" in row["question"].casefold() for row in sample) == 2


def test_huggingface_token_uses_hf_api_without_overwriting_hf_token(monkeypatch):
    """Verify that huggingface token uses hf api without overwriting hf token."""
    monkeypatch.setenv("HF_API", "inference-token")
    monkeypatch.delenv("HF_TOKEN", raising=False)

    _configure_huggingface_token()

    assert os.environ["HF_TOKEN"] == "inference-token"
    monkeypatch.setenv("HF_TOKEN", "explicit-token")
    _configure_huggingface_token()
    assert os.environ["HF_TOKEN"] == "explicit-token"


def test_answerability_counts_use_dataset_rows():
    """Verify that answerability counts use dataset rows."""
    rows = [
        _row("q1", "policy", "Expected answer"),
        _row("q2", "policy", "UNANSWERABLE"),
    ]

    assert _answerability_counts(rows) == {
        "answerable_cases": 1,
        "unanswerable_cases": 1,
    }


def test_long_answer_na_marks_the_replica_question_unanswerable():
    """Verify that long answer na marks the replica question unanswerable."""
    row = _row("q1", "policy", "UNANSWERABLE")
    row["answer"] = "Dataset answer value"
    row["long_answer"] = "NA"

    assert not _is_answerable(row)


def test_report_correction_excludes_invalid_unanswerable_judgments():
    """Verify that report correction excludes invalid unanswerable judgments."""
    row = _row("q1", "policy", "Dataset answer value")
    row["long_answer"] = "NA"
    answer = {
        "text": "The document does not say.",
        "citations": [],
        "cited_evidence": [],
        "citation_format_valid": False,
        "unknown_citations": [],
        "error": None,
    }
    scores = {
        "correctness": 4,
        "completeness": 4,
        "citation_support": 4,
    }
    report = {
        "per_case_retrieval": [{
            "question_id": "q1",
            "answerable": True,
            "arms": {
                "top_k": {
                    "gold_document_hit": True,
                    "source_passage_valid": None,
                    "passage_exact_hit": None,
                    "passage_token_recall": None,
                    "context_words": 1,
                    "context_documents": 1,
                    "latency_ms": 1,
                },
            },
        }],
        "answer_qa": {
            "cases": [{
                "question_id": "q1",
                "document_topic": "policy",
                "answerable": True,
                "answers": {
                    arm: dict(answer)
                    for arm in (
                        "top_k",
                        "hybrid",
                        "adaptive_graph",
                        "fixed_target",
                        "marginal_coverage",
                    )
                },
                "judge_scores": {
                    arm: dict(scores)
                    for arm in (
                        "top_k",
                        "hybrid",
                        "adaptive_graph",
                        "fixed_target",
                        "marginal_coverage",
                    )
                },
                "judge_error": None,
            }],
        },
    }

    _correct_report_answerability(report, [row])

    case = report["answer_qa"]["cases"][0]
    assert case["answerable"] is False
    assert case["expected_answer"] == "UNANSWERABLE"
    assert case["judge_scores"] is None
    assert case["answers"]["top_k"]["citation_format_valid"] is True
    assert report["answer_qa"]["summary"]["unanswerable_cases"] == 1
    assert report["answer_qa"]["summary"]["judged_cases"] == 0
    assert report["retrieval_summary"]["top_k"]["answerable_questions"] == 0


def test_validate_rows_requires_five_questions_per_consistent_document():
    """Verify that validate rows requires five questions per consistent document."""
    rows = [_row(f"q{number}", "policy", "Answer") for number in range(5)]

    assert validate_rows(rows)["doc-policy"]["topic"] == "policy"
    with pytest.raises(ValueError, match="Expected 5 questions per document"):
        validate_rows(rows[:-1])


def test_passage_metrics_recognize_evidence_split_across_chunks():
    """Verify that passage metrics recognize evidence split across chunks."""
    row = _row("q1", "policy", "Answer")
    chunks = (
        Chunk("c1", "doc", "policy", "The answer is in this", 1),
        Chunk("c2", "doc", "policy", "source passage.", 2),
    )

    metrics = _passage_metrics(row, chunks, row["document_extracted"])

    assert metrics == {
        "source_passage_valid": True,
        "passage_exact_hit": True,
        "passage_token_recall": 1.0,
        "passage_token_precision": 1.0,
        "passage_tokens_recovered_per_1000_context_tokens": 1000.0,
    }


def test_passage_efficiency_uses_all_context_as_its_denominator():
    """Verify that evidence precision penalizes irrelevant context tokens."""
    row = _row("q1", "policy", "Answer")
    gold_chunk = Chunk("gold", "doc", "policy", row["long_answer"], 1)
    distractor = Chunk("other", "other-doc", "other", "irrelevant filler", 1)

    metrics = _passage_metrics(
        row,
        (gold_chunk,),
        row["document_extracted"],
        (gold_chunk, distractor),
    )

    assert metrics["passage_token_recall"] == 1.0
    assert metrics["passage_token_precision"] == pytest.approx(7 / 9)
    assert metrics["passage_tokens_recovered_per_1000_context_tokens"] == pytest.approx(
        7 / 9 * 1000
    )


def test_citation_integrity_checks_retrieval_and_source_text():
    """Verify that citations must resolve to retrieved chunks and source text."""
    chunk = Chunk("chunk-1", "doc-1", "policy", "A policy rule applies.", 1)
    answer = {
        "cited_evidence": [{
            "chunk_id": "chunk-1",
            "document_id": "doc-1",
            "content": "A policy rule applies.",
        }],
    }

    checks = _citation_integrity(
        answer,
        (chunk,),
        {"chunk-1": chunk},
        {"doc-1": "Intro. A policy rule applies. More text."},
    )

    assert checks["all_cited_chunks_exist"]
    assert checks["all_cited_chunks_in_retrieved_context"]
    assert checks["all_cited_text_matches_retrieved_chunk"]
    assert checks["all_cited_text_matches_source_document"]

    mismatched_source = _citation_integrity(
        answer,
        (chunk,),
        {"chunk-1": chunk},
        {"doc-1": "A different source passage."},
    )
    assert not mismatched_source["all_cited_text_matches_source_document"]


def test_api_cost_estimate_uses_reported_usage_and_supplied_rates():
    """Verify that reported input and output tokens determine estimated cost."""
    summary = {
        "arms": {
            arm: {"input_tokens": 100, "output_tokens": 50}
            for arm in (
                "top_k",
                "hybrid",
                "adaptive_graph",
                "fixed_target",
                "marginal_coverage",
            )
        },
        "judge_input_tokens": 10,
        "judge_output_tokens": 5,
    }

    _apply_cost_estimates(summary, input_rate=1.0, output_rate=2.0)

    assert summary["arms"]["top_k"]["estimated_generation_cost_usd"] == pytest.approx(
        0.0002
    )
    assert summary["estimated_judge_cost_usd"] == pytest.approx(0.00002)
    assert summary["estimated_total_api_cost_usd"] == pytest.approx(0.00102)


def test_paired_bootstrap_reports_reproducible_arm_differences():
    """Verify that paired bootstrap intervals use stable question pairs and seeds."""
    per_case = [
        {
            "arms": {
                "top_k": {"context_words": 10, "gold_document_hit": 1.0},
                "hybrid": {"context_words": 6, "gold_document_hit": 1.0},
            },
        },
        {
            "arms": {
                "top_k": {"context_words": 10, "gold_document_hit": 0.0},
                "hybrid": {"context_words": 6, "gold_document_hit": 1.0},
            },
        },
    ]

    first = _paired_bootstrap_differences(per_case, ("top_k", "hybrid"), 11, 100)
    second = _paired_bootstrap_differences(per_case, ("top_k", "hybrid"), 11, 100)

    assert first == second
    assert first["hybrid"]["context_words"]["mean_difference"] == -4.0
    assert first["hybrid"]["gold_document_hit"]["mean_difference"] == 0.5


def test_paired_answer_quality_bootstrap_uses_judged_cases():
    """Verify that QA bootstrap intervals compare each arm on shared judged cases."""
    scores = {
        arm: {
            "correctness": (2 if arm == "top_k" else 3),
            "completeness": 2,
            "citation_support": 2,
        }
        for arm in (
            "top_k",
            "hybrid",
            "adaptive_graph",
            "fixed_target",
            "marginal_coverage",
        )
    }

    report = _paired_qa_bootstrap(
        [{"judge_scores": scores}],
        seed=3,
        replicates=100,
    )

    assert report["hybrid"]["correctness"]["mean_difference"] == 1
    assert report["hybrid"]["correctness"]["confidence_interval_95"] == [1, 1]


def test_invalid_passage_label_is_not_scored_as_retrieval_miss():
    """Verify that invalid passage label is not scored as retrieval miss."""
    row = _row("q1", "policy", "Answer")

    metrics = _passage_metrics(row, (), "Different source text.")

    assert metrics["source_passage_valid"] is False
    assert metrics["passage_exact_hit"] is None
    assert metrics["passage_token_recall"] is None


def test_unanswerable_reference_and_sanitized_citations():
    """Verify that unanswerable reference and sanitized citations."""
    answer = {
        "text": "The document does not say.",
        "cited_evidence": [{
            "source_id": "S1",
            "document": "source.pdf",
            "location": "line 3",
            "content": "private context text",
        }],
        "citations": [],
        "citation_format_valid": True,
        "unknown_citations": [],
        "error": None,
    }

    assert _looks_like_abstention(answer["text"])
    assert "content" not in _safe_answer_record(answer)["cited_evidence"][0]


def test_human_review_csv_pairs_generated_and_expected_answers(tmp_path):
    """Verify that human review csv pairs generated and expected answers."""
    row = _row("q1", "policy", "Expected answer")
    answer = {
        "text": "Generated answer",
        "citations": ["S1"],
        "cited_evidence": [{"source_id": "S1", "document": "source.pdf", "location": "line 3"}],
        "error": None,
    }
    case = {
        "question_id": "q1",
        "document_topic": "policy",
        "answerable": True,
        "answers": {"top_k": answer},
        "judge_scores": {
            "top_k": {
                "correctness": 4,
                "completeness": 3,
                "citation_support": 4,
            },
        },
        "judge_error": None,
    }
    report_path = tmp_path / "review.csv"

    _write_human_review_csv(report_path, [case], [row], "gpt-4o-mini", "gpt-4o-mini")

    with report_path.open(encoding="utf-8-sig", newline="") as review_file:
        review_rows = list(csv.DictReader(review_file))
    assert len(review_rows) == 1
    assert review_rows[0]["question"] == row["question"]
    assert review_rows[0]["expected_answer"] == "Expected answer"
    assert review_rows[0]["generated_answer"] == "Generated answer"
    assert review_rows[0]["answer_model"] == "gpt-4o-mini"
    assert review_rows[0]["correctness"] == "4"


def test_answer_progress_persists_partial_arm_results(tmp_path):
    """Verify that answer progress persists partial arm results."""
    row = _row("q1", "policy", "Expected answer")
    in_progress = {
        "question_id": "q1",
        "expected_answer": "Expected answer",
        "answers": {"top_k": {"text": "Generated answer"}},
    }
    progress_path = tmp_path / "results" / "answer-progress.json"

    _write_answer_progress(
        progress_path,
        [],
        in_progress,
        [row],
        "gpt-4o-mini",
        "gpt-4o-mini",
    )

    progress = json.loads(progress_path.read_text(encoding="utf-8"))
    assert progress["in_progress"]["answers"]["top_k"]["text"] == "Generated answer"
    assert progress["in_progress"]["expected_answer"] == "Expected answer"
