"""Evaluate Isthmus retrieval and answer quality on the RepLiQA benchmark."""

from __future__ import annotations

import argparse
import csv

from collections import Counter, defaultdict
from dataclasses import replace
from datetime import date
import hashlib
import json
import os
from pathlib import Path
import random
import re
import statistics
import time

from dotenv import load_dotenv
from huggingface_hub import HfApi
from openai import OpenAIError

from evaluation.docugami_answer_qa import _generate_qa_answer, _judge_answers
from evaluation.docugami_benchmark import (
    TokenAwareMiniLM,
    TokenAwareOpenAIEmbeddingProvider,
    TransformersMiniLM,
    match_context_words_many,
)
from isthmus.document_parsing import parse_document_bytes
from isthmus.embeddings import EmbeddingProvider, embed_many
from isthmus.evaluation.baselines import run_baselines
from isthmus.generation import OpenAIAnswerProvider
from isthmus.index import SQLiteIndex
from isthmus.models import Chunk, Document, Relationship
from isthmus.pipeline import Isthmus, PipelineConfig


DATASET_ID = "ServiceNow/repliqa"
DEFAULT_SPLIT = "repliqa_4"
SPLITS = ("repliqa_0", "repliqa_1", "repliqa_2", "repliqa_3", "repliqa_4")
EXPECTED_QUESTIONS_PER_DOCUMENT = 5
BASELINE_NAMES = {
    "top_k": "A: top-k",
    "fixed_window": "B: fixed window",
    "adaptive_graph": "C: adaptive graph",
    "sector_graph": "D: sector + graph",
    "fixed_target": "E: document reranking",
    "hybrid": "F: hybrid BM25 + vector",
    "single_seed_graph": "G: single-seed BFS",
    "multi_seed_without_qualifies": "H: multi-seed BFS without QUALIFIES",
}
QA_ARMS = (
    "top_k",
    "hybrid",
    "adaptive_graph",
    "fixed_target",
    "marginal_coverage",
)
_TOKEN_PATTERN = re.compile(r"\w+")
_ABSTENTION_PATTERN = re.compile(
    r"\b(?:cannot|can't|unable to|not enough|insufficient|not provided|"
    r"not specified|not stated|unanswerable|does not contain|doesn't contain|does not say)\b",
    re.IGNORECASE,
)
_EXCEPTION_QUESTION_PATTERN = re.compile(
    r"\b(?:exception|except|unless|qualif(?:y|ies|ication))\b",
    re.IGNORECASE,
)


def _is_answerable(row: dict) -> bool:
    """Classify a RepLiQA row from its answer and long-answer labels."""
    answer = str(row["answer"]).strip().casefold()
    long_answer = str(row.get("long_answer", "")).strip().casefold()
    return answer != "unanswerable" and long_answer != "na"


def _answerability_counts(rows: list[dict]) -> dict[str, int]:
    """Count answerable and unanswerable rows in a sample."""
    answerable = sum(_is_answerable(row) for row in rows)
    return {
        "answerable_cases": answerable,
        "unanswerable_cases": len(rows) - answerable,
    }


def _configure_huggingface_token() -> None:
    """Set HF_TOKEN from HF_API only when HF_TOKEN is not already set."""
    if os.getenv("HF_API") and not os.getenv("HF_TOKEN"):
        os.environ["HF_TOKEN"] = os.environ["HF_API"]


def _normalized_tokens(text: str) -> tuple[str, ...]:
    """Tokenize text case-insensitively into normalized word tokens."""
    return tuple(_TOKEN_PATTERN.findall(text.casefold()))


def _stable_rank(seed: int, question_id: str) -> str:
    """Create a deterministic hash rank for a seed and question identifier."""
    return hashlib.sha256(f"{seed}:{question_id}".encode("utf-8")).hexdigest()


def stratified_sample(rows: list[dict], sample_size: int, seed: int) -> list[dict]:
    """Select a deterministic sample balanced across topic, answerability, and exception wording."""
    if sample_size < 0:
        raise ValueError("Sample size must not be negative.")
    if sample_size > len(rows):
        raise ValueError(f"Sample size {sample_size} exceeds the {len(rows)} available rows.")
    if sample_size == 0:
        return []
    if sample_size == len(rows):
        return sorted(rows, key=lambda row: row["question_id"])

    strata: dict[tuple[str, bool, bool], list[dict]] = defaultdict(list)
    for row in rows:
        asks_exception = bool(
            _EXCEPTION_QUESTION_PATTERN.search(row["question"])
        )
        strata[
            (row["document_topic"], _is_answerable(row), asks_exception)
        ].append(row)

    sizes = {key: len(group) for key, group in strata.items()}
    exact_quotas = {
        key: sample_size * size / len(rows)
        for key, size in sizes.items()
    }
    quotas = {key: int(exact) for key, exact in exact_quotas.items()}
    remainder = sample_size - sum(quotas.values())
    remainder_order = sorted(
        strata,
        key=lambda key: (-(exact_quotas[key] - quotas[key]), key),
    )
    for key in remainder_order[:remainder]:
        quotas[key] += 1

    selected = []
    for key, group in strata.items():
        ordered = sorted(
            group,
            key=lambda row: _stable_rank(seed, row["question_id"]),
        )
        selected.extend(ordered[:quotas[key]])
    return sorted(selected, key=lambda row: row["question_id"])


def load_repliqa(split: str) -> tuple[list[dict], str]:
    """Load a pinned RepLiQA split and return its rows and dataset revision."""
    try:
        from datasets import load_dataset
    except ImportError as error:
        raise RuntimeError(
            'Install evaluation dependencies with `py -3.14 -m pip install -e ".[evaluation]"`.'
        ) from error

    info = HfApi().dataset_info(DATASET_ID)
    revision = info.sha
    dataset = load_dataset(
        DATASET_ID,
        split=split,
        revision=revision,
    )
    rows = [dict(row) for row in dataset]
    if not rows:
        raise ValueError(f"RepLiQA split {split} contained no rows.")
    return rows, revision


def validate_rows(rows: list[dict]) -> dict[str, dict]:
    """Validate RepLiQA fields, document consistency, unique IDs, and question counts."""
    required_fields = {
        "document_id",
        "document_topic",
        "document_path",
        "document_extracted",
        "question_id",
        "question",
        "answer",
        "long_answer",
    }
    documents: dict[str, dict] = {}
    question_ids = set()
    questions_per_document: Counter[str] = Counter()
    for row in rows:
        missing = required_fields - row.keys()
        if missing:
            raise ValueError(f"RepLiQA row is missing fields: {sorted(missing)}")
        if row["question_id"] in question_ids:
            raise ValueError(f"Duplicate RepLiQA question id: {row['question_id']}")
        question_ids.add(row["question_id"])
        if not row["question"].strip() or not row["document_extracted"].strip():
            raise ValueError(f"RepLiQA row {row['question_id']} has empty question or document text.")

        document_id = row["document_id"]
        record = {
            "topic": row["document_topic"],
            "path": row["document_path"],
            "text": row["document_extracted"],
        }
        existing = documents.setdefault(document_id, record)
        if existing != record:
            raise ValueError(f"RepLiQA document fields disagree for {document_id}.")
        questions_per_document[document_id] += 1

    invalid_counts = {
        document_id: count
        for document_id, count in questions_per_document.items()
        if count != EXPECTED_QUESTIONS_PER_DOCUMENT
    }
    if invalid_counts:
        raise ValueError(
            f"Expected {EXPECTED_QUESTIONS_PER_DOCUMENT} questions per document; "
            f"found mismatches for {len(invalid_counts)} documents."
        )
    return documents


def _prepare_document(
    split: str,
    source_id: str,
    record: dict,
    provider: EmbeddingProvider,
) -> tuple[Document, tuple[Chunk, ...], tuple[Relationship, ...]]:
    """Parse one source document and remap its document, chunk, and relationship IDs."""
    document, chunks, relationships = parse_document_bytes(
        record["text"].encode("utf-8"),
        f"{source_id}.txt",
        record["topic"],
        max_words_per_chunk=300,
        embedding_provider=provider,
    )
    index_id = f"repliqa:{split}:{source_id}"
    chunk_ids = {
        chunk.id: f"{index_id}:c{chunk.sequence_number}"
        for chunk in chunks
    }
    document = replace(
        document,
        id=index_id,
        title=Path(record["path"]).stem,
        sector_id=record["topic"],
    )
    chunks = tuple(
        replace(
            chunk,
            id=chunk_ids[chunk.id],
            document_id=index_id,
            sector_id=record["topic"],
        )
        for chunk in chunks
    )
    relationships = tuple(
        replace(
            edge,
            source_chunk_id=chunk_ids[edge.source_chunk_id],
            target_chunk_id=chunk_ids[edge.target_chunk_id],
        )
        for edge in relationships
    )
    return document, chunks, relationships


def index_corpus(
    index: SQLiteIndex,
    split: str,
    records: dict[str, dict],
    provider: EmbeddingProvider,
) -> dict[str, str]:
    """Index missing documents in one RepLiQA split and return source-to-index IDs."""
    expected_ids = {
        f"repliqa:{split}:{source_id}": source_id
        for source_id in records
    }
    extras = set(index.documents) - set(expected_ids)
    if extras:
        raise ValueError(
            "The database contains documents outside this RepLiQA split; "
            "use a dedicated database."
        )

    pending = []
    indexed_documents = 0
    total_new_documents = len(expected_ids) - len(index.documents)

    def persist_pending() -> None:
        """Embed and persist one checkpoint group so completed vectors survive restarts."""
        nonlocal indexed_documents
        if not pending:
            return
        flat_chunks = [chunk for _, chunks, _ in pending for chunk in chunks]
        print(
            f"Embedding {len(flat_chunks)} chunks for {len(pending)} documents",
            flush=True,
        )
        for start in range(0, len(flat_chunks), 64):
            batch = flat_chunks[start:start + 64]
            embeddings = embed_many(provider, [chunk.content for chunk in batch])
            for position, embedding in enumerate(embeddings, start=start):
                flat_chunks[position] = replace(batch[position - start], embedding=embedding)
        embedded_by_id = {chunk.id: chunk for chunk in flat_chunks}
        for document, chunks, relationships in pending:
            index.add_document(
                document,
                tuple(embedded_by_id[chunk.id] for chunk in chunks),
                relationships,
            )
            indexed_documents += 1
            if (
                indexed_documents % 250 == 0
                or indexed_documents == total_new_documents
            ):
                print(
                    f"Persisted {indexed_documents}/{total_new_documents} new RepLiQA documents",
                    flush=True,
                )
        pending.clear()

    for number, (index_id, source_id) in enumerate(expected_ids.items(), start=1):
        record = records[source_id]
        if index_id in index.documents:
            stored = index.documents[index_id]
            if stored.title != Path(record["path"]).stem or stored.sector_id != record["topic"]:
                raise ValueError(f"Stored RepLiQA metadata differs for {source_id}.")
            continue
        pending.append(_prepare_document(split, source_id, record, provider))
        if number % 250 == 0:
            print(f"Prepared {number}/{len(records)} RepLiQA documents", flush=True)
        if len(pending) >= 25:
            persist_pending()
    persist_pending()

    if set(index.documents) != set(expected_ids):
        raise ValueError("The indexed document set does not match the selected RepLiQA split.")
    return {source_id: index_id for index_id, source_id in expected_ids.items()}


def _passage_metrics(
    row: dict,
    retrieved_chunks: tuple[Chunk, ...],
    document_text: str,
    context_chunks: tuple[Chunk, ...] | None = None,
) -> dict:
    """Measure reference-passage overlap and its share of the complete context."""
    passage = row["long_answer"].strip()
    if not _is_answerable(row) or passage.casefold() == "na":
        return {
            "source_passage_valid": None,
            "passage_exact_hit": None,
            "passage_token_recall": None,
            "passage_token_precision": None,
            "passage_tokens_recovered_per_1000_context_tokens": None,
        }

    reference = _normalized_tokens(passage)
    source_tokens = _normalized_tokens(document_text)
    source_valid = bool(reference) and _contains_tokens(source_tokens, reference)
    if not source_valid:
        return {
            "source_passage_valid": False,
            "passage_exact_hit": None,
            "passage_token_recall": None,
            "passage_token_precision": None,
            "passage_tokens_recovered_per_1000_context_tokens": None,
        }

    retrieved_text = " ".join(
        chunk.content
        for chunk in sorted(retrieved_chunks, key=lambda chunk: (
            chunk.document_id,
            chunk.sequence_number,
        ))
    )
    retrieved = _normalized_tokens(retrieved_text)
    retrieved_counts = Counter(retrieved)
    recovered_tokens = sum(
        min(count, retrieved_counts[token])
        for token, count in Counter(reference).items()
    )
    context = retrieved_chunks if context_chunks is None else context_chunks
    context_tokens = _normalized_tokens(
        " ".join(chunk.content for chunk in context)
    )
    return {
        "source_passage_valid": True,
        "passage_exact_hit": _contains_tokens(retrieved, reference),
        "passage_token_recall": recovered_tokens / len(reference),
        "passage_token_precision": (
            recovered_tokens / len(context_tokens) if context_tokens else None
        ),
        "passage_tokens_recovered_per_1000_context_tokens": (
            recovered_tokens / len(context_tokens) * 1000 if context_tokens else None
        ),
    }


def _contains_tokens(haystack: tuple[str, ...], needle: tuple[str, ...]) -> bool:
    """Check whether one token sequence occurs contiguously in another."""
    if not needle or len(needle) > len(haystack):
        return False
    width = len(needle)
    return any(haystack[start:start + width] == needle for start in range(len(haystack) - width + 1))


def _retrieval_summary(per_case: list[dict], arm_names: tuple[str, ...]) -> dict:
    """Summarize document hits, valid labels, passage recall, context size, and latency."""
    answerable = [case for case in per_case if case["answerable"]]
    summary = {}
    for arm in arm_names:
        rows = [case["arms"][arm] for case in per_case]
        valid_passages = [
            row for row in answerable
            if row["arms"][arm]["source_passage_valid"] is True
        ]
        summary[arm] = {
            "questions": len(rows),
            "answerable_questions": len(answerable),
            "gold_document_hit_rate": statistics.mean(
                row["arms"][arm]["gold_document_hit"] for row in answerable
            ) if answerable else None,
            "source_passage_valid_rate": (
                sum(row["arms"][arm]["source_passage_valid"] is True for row in answerable)
                / len(answerable)
            ) if answerable else None,
            "passage_exact_hit_rate_on_valid_labels": statistics.mean(
                row["arms"][arm]["passage_exact_hit"] for row in valid_passages
            ) if valid_passages else None,
            "mean_passage_token_recall_on_valid_labels": statistics.mean(
                row["arms"][arm]["passage_token_recall"] for row in valid_passages
            ) if valid_passages else None,
            "mean_passage_token_precision_on_valid_labels": _mean_optional(
                row["arms"][arm].get("passage_token_precision")
                for row in valid_passages
            ),
            "mean_passage_tokens_recovered_per_1000_context_tokens": _mean_optional(
                row["arms"][arm].get(
                    "passage_tokens_recovered_per_1000_context_tokens"
                )
                for row in valid_passages
            ),
            "mean_context_words": statistics.mean(row["context_words"] for row in rows) if rows else None,
            "mean_context_documents": statistics.mean(row["context_documents"] for row in rows) if rows else None,
            "median_latency_ms": statistics.median(row["latency_ms"] for row in rows) if rows else None,
            "mean_stage_latency_ms": {
                stage: statistics.mean(
                    row.get("stage_latency_ms", {})[stage]
                    for row in rows
                    if stage in row.get("stage_latency_ms", {})
                )
                for stage in dict.fromkeys(
                    stage
                    for row in rows
                    for stage in row.get("stage_latency_ms", {})
                )
            },
        }
    return summary


def _mean_optional(values) -> float | None:
    """Average available numeric values or return None when none are available."""
    available = [value for value in values if value is not None]
    return statistics.mean(available) if available else None


def _bootstrap_difference_summary(
    differences: list[float],
    seed: int,
    arm: str,
    metric: str,
    replicates: int,
) -> dict:
    """Return a mean paired difference and deterministic percentile interval."""
    if not differences:
        return {
            "paired_cases": 0,
            "mean_difference": None,
            "confidence_interval_95": None,
        }
    digest = hashlib.sha256(f"{seed}:{arm}:{metric}".encode()).digest()
    rng = random.Random(seed + int.from_bytes(digest[:4], "big"))
    samples = sorted(
        statistics.mean(
            differences[rng.randrange(len(differences))]
            for _ in differences
        )
        for _ in range(replicates)
    )
    return {
        "paired_cases": len(differences),
        "mean_difference": statistics.mean(differences),
        "confidence_interval_95": [
            samples[int((replicates - 1) * 0.025)],
            samples[int((replicates - 1) * 0.975)],
        ],
    }


def _paired_bootstrap_differences(
    per_case: list[dict],
    arm_names: tuple[str, ...],
    seed: int,
    replicates: int,
) -> dict:
    """Estimate paired 95% bootstrap intervals against dense top-k."""
    reference = "top_k"
    metrics = (
        "gold_document_hit",
        "passage_token_recall",
        "passage_token_precision",
        "passage_tokens_recovered_per_1000_context_tokens",
        "context_words",
        "latency_ms",
    )
    report = {}
    for arm in arm_names:
        if arm == reference:
            continue
        arm_report = {}
        for metric in metrics:
            paired = [
                (
                    float(case["arms"][arm][metric]),
                    float(case["arms"][reference][metric]),
                )
                for case in per_case
                if case["arms"][arm].get(metric) is not None
                and case["arms"][reference].get(metric) is not None
            ]
            arm_report[metric] = _bootstrap_difference_summary(
                [left - right for left, right in paired],
                seed,
                arm,
                metric,
                replicates,
            )
        report[arm] = arm_report
    return report


def _paired_qa_bootstrap(
    cases: list[dict],
    seed: int,
    replicates: int,
) -> dict:
    """Estimate paired answer-quality differences and bootstrap intervals versus top-k."""
    reference = "top_k"
    report = {}
    for arm in QA_ARMS:
        if arm == reference:
            continue
        arm_report = {}
        for metric in ("correctness", "completeness", "citation_support"):
            differences = [
                case["judge_scores"][arm][metric]
                - case["judge_scores"][reference][metric]
                for case in cases
                if case.get("judge_scores") is not None
            ]
            arm_report[metric] = _bootstrap_difference_summary(
                differences,
                seed,
                arm,
                metric,
                replicates,
            )
        report[arm] = arm_report
    return report


def _correct_report_answerability(report: dict, rows: list[dict]) -> dict:
    """Apply source answerability labels and recompute affected report metrics."""
    rows_by_id = {row["question_id"]: row for row in rows}
    for case in report["per_case_retrieval"]:
        case["answerable"] = _is_answerable(rows_by_id[case["question_id"]])
    report["retrieval_summary"] = _retrieval_summary(
        report["per_case_retrieval"],
        tuple(report["per_case_retrieval"][0]["arms"]),
    )
    answerable_rows = [
        rows_by_id[case["question_id"]]
        for case in report["per_case_retrieval"]
        if case["answerable"]
    ]
    report["valid_gold_passage_rate"] = (
        sum(
            _passage_metrics(row, (), row["document_extracted"])[
                "source_passage_valid"
            ] is True
            for row in answerable_rows
        ) / len(answerable_rows)
        if answerable_rows else None
    )
    for case in report["answer_qa"]["cases"]:
        row = rows_by_id[case["question_id"]]
        answerable = _is_answerable(row)
        case["question"] = row["question"]
        case["answerable"] = answerable
        case["expected_answer"] = row["answer"] if answerable else "UNANSWERABLE"
        case["reference_passage"] = (
            row["long_answer"]
            if answerable and row["long_answer"].strip().casefold() != "na"
            else None
        )
        if not answerable:
            case["judge_scores"] = None
            case["judge_error"] = {
                "type": "excluded_after_label_correction",
                "message": "The previous judge score used an answerable reference and was excluded.",
            }
        for answer in case["answers"].values():
            if (
                not answerable
                and answer["error"] is None
                and _looks_like_abstention(answer["text"])
                and not answer["unknown_citations"]
            ):
                answer["citation_format_valid"] = True
    report["answerability_rule"] = (
        "A row is unanswerable when answer is UNANSWERABLE or long_answer is NA; "
        "the RepLiQA dataset card states long_answer is NA iff the answer is UNANSWERABLE."
    )
    report["answer_qa"]["summary"] = _answer_qa_summary(
        report["answer_qa"]["cases"]
    )
    report["answer_qa"]["label_correction_note"] = (
        "Unanswerable cases were reclassified from the source long_answer marker. "
        "Their previous judge scores were excluded; generated answers were retained "
        "and are scored for abstention separately."
    )
    return report


def _looks_like_abstention(text: str) -> bool:
    """Return whether an answer contains a recognized abstention phrase."""
    return bool(_ABSTENTION_PATTERN.search(text))


def _safe_answer_record(answer: dict) -> dict:
    """Remove full cited passage text while retaining citation metadata."""
    result = {
        key: value
        for key, value in answer.items()
        if key not in ("cited_evidence",)
    }
    result["cited_evidence"] = [
        {
            key: citation[key]
            for key in (
                "source_id",
                "chunk_id",
                "document_id",
                "document",
                "location",
            )
            if key in citation
        }
        for citation in answer["cited_evidence"]
    ]
    return result


def _citation_integrity(
    answer: dict,
    context_chunks: tuple[Chunk, ...],
    indexed_chunks: dict[str, Chunk],
    source_texts: dict[str, str],
) -> dict:
    """Verify that every cited chunk is retrieved and its text matches indexed source text."""
    citations = answer["cited_evidence"]
    if not citations:
        return {
            "citation_count": 0,
            "all_cited_chunks_exist": None,
            "all_cited_chunks_in_retrieved_context": None,
            "all_cited_text_matches_retrieved_chunk": None,
            "all_cited_text_matches_source_document": None,
        }

    retrieved_by_id = {chunk.id: chunk for chunk in context_chunks}
    checks = []
    for citation in citations:
        chunk_id = citation["chunk_id"]
        indexed_chunk = indexed_chunks.get(chunk_id)
        retrieved_chunk = retrieved_by_id.get(chunk_id)
        chunk_exists = indexed_chunk is not None
        in_context = retrieved_chunk is not None
        retrieved_text_matches = (
            in_context and citation["content"] == retrieved_chunk.content
        )
        source_text_matches = False
        if chunk_exists and in_context and indexed_chunk.document_id == citation["document_id"]:
            cited_tokens = _normalized_tokens(citation["content"])
            source_tokens = _normalized_tokens(
                source_texts.get(indexed_chunk.document_id, "")
            )
            source_text_matches = bool(cited_tokens) and _contains_tokens(
                source_tokens,
                cited_tokens,
            )
        checks.append((
            chunk_exists,
            in_context,
            retrieved_text_matches,
            source_text_matches,
        ))
    return {
        "citation_count": len(checks),
        "all_cited_chunks_exist": all(item[0] for item in checks),
        "all_cited_chunks_in_retrieved_context": all(item[1] for item in checks),
        "all_cited_text_matches_retrieved_chunk": all(item[2] for item in checks),
        "all_cited_text_matches_source_document": all(item[3] for item in checks),
    }


def _write_human_review_csv(
    path: Path,
    cases: list[dict],
    rows: list[dict],
    answer_model: str,
    judge_model: str,
) -> None:
    """Write answer, reference, citation, and judge fields for manual review."""
    rows_by_id = {row["question_id"]: row for row in rows}
    fieldnames = (
        "question_id",
        "document_topic",
        "answerable",
        "question",
        "expected_answer",
        "reference_passage",
        "answer_model",
        "arm",
        "generated_answer",
        "citations",
        "cited_evidence",
        "citation_integrity",
        "input_tokens",
        "output_tokens",
        "retrieval_latency_ms",
        "generation_latency_ms",
        "end_to_end_latency_ms",
        "correctness",
        "completeness",
        "citation_support",
        "answer_error",
        "judge_error",
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8-sig", newline="") as output:
        writer = csv.DictWriter(output, fieldnames=fieldnames)
        writer.writeheader()
        for case in cases:
            row = rows_by_id[case["question_id"]]
            answerable = _is_answerable(row)
            for arm, answer in case["answers"].items():
                scores = (case["judge_scores"] or {}).get(arm, {})
                writer.writerow({
                    "question_id": case["question_id"],
                    "document_topic": case["document_topic"],
                    "answerable": answerable,
                    "question": row["question"],
                    "expected_answer": (
                        row["answer"] if answerable else "UNANSWERABLE"
                    ),
                    "reference_passage": (
                        row["long_answer"]
                        if answerable and row["long_answer"].strip().casefold() != "na"
                        else ""
                    ),
                    "answer_model": answer_model,
                    "arm": arm,
                    "generated_answer": answer["text"] or "",
                    "citations": json.dumps(answer["citations"], ensure_ascii=False),
                    "cited_evidence": json.dumps(
                        answer["cited_evidence"], ensure_ascii=False
                    ),
                    "citation_integrity": json.dumps(
                        answer.get("citation_integrity"), ensure_ascii=False
                    ),
                    "input_tokens": (answer.get("api_usage") or {}).get("input_tokens"),
                    "output_tokens": (answer.get("api_usage") or {}).get("output_tokens"),
                    "retrieval_latency_ms": answer.get("retrieval_latency_ms"),
                    "generation_latency_ms": answer.get("generation_latency_ms"),
                    "end_to_end_latency_ms": answer.get("end_to_end_latency_ms"),
                    "correctness": scores.get("correctness"),
                    "completeness": scores.get("completeness"),
                    "citation_support": scores.get("citation_support"),
                    "answer_error": json.dumps(answer["error"], ensure_ascii=False),
                    "judge_error": json.dumps(
                        case["judge_error"], ensure_ascii=False
                    ),
                })


def _write_answer_progress(
    path: Path,
    cases: list[dict],
    in_progress: dict | None,
    rows: list[dict],
    answer_model: str,
    judge_model: str,
    context_mode: str = "matched",
) -> None:
    """Atomically persist completed cases and the current answer case."""
    payload = {
        "question_ids": [row["question_id"] for row in rows],
        "answer_model": answer_model,
        "judge_model": judge_model,
        "context_mode": context_mode,
        "cases": cases,
        "in_progress": in_progress,
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = path.with_suffix(path.suffix + ".tmp")
    temporary_path.write_text(
        json.dumps(payload, ensure_ascii=False),
        encoding="utf-8",
    )
    temporary_path.replace(path)


def _answer_qa(
    rows: list[dict],
    answer_bundles: dict[str, dict],
    index: SQLiteIndex,
    pipelines: dict[str, Isthmus],
    answer_model: str,
    judge_model: str,
    progress_path: Path | None = None,
    context_mode: str = "matched",
    source_texts: dict[str, str] | None = None,
) -> tuple[list[dict], dict]:
    """Generate answers for one context mode, save progress, and judge the sample."""
    if context_mode not in ("matched", "natural"):
        raise ValueError(f"Unknown answer context mode: {context_mode}")
    provider = OpenAIAnswerProvider(answer_model, os.getenv("ISTHMUS_ANSWER_BASE_URL") or None)
    question_ids = [row["question_id"] for row in rows]
    cases = []
    in_progress = None
    if progress_path is not None and progress_path.exists():
        progress = json.loads(progress_path.read_text(encoding="utf-8"))
        if (
            progress["question_ids"] != question_ids
            or progress["answer_model"] != answer_model
            or progress["judge_model"] != judge_model
            or progress.get("context_mode", "matched") != context_mode
        ):
            raise ValueError(
                f"Answer progress at {progress_path} does not match this run."
            )
        cases = progress["cases"]
        in_progress = progress.get("in_progress")
    completed_ids = {case["question_id"] for case in cases}
    pending_ids = [question_id for question_id in question_ids if question_id not in completed_ids]
    if in_progress is not None and (
        not pending_ids or in_progress["question_id"] != pending_ids[0]
    ):
        raise ValueError(f"Answer progress at {progress_path} has an unexpected in-progress case.")
    for number, row in enumerate(rows, start=1):
        if row["question_id"] in completed_ids:
            continue
        bundle = answer_bundles[row["question_id"]]
        base_result = bundle["base_result"]
        contexts = (
            match_context_words_many(
                bundle["contexts"],
                pipelines["fixed_target"].config.global_token_budget,
            )
            if context_mode == "matched"
            else bundle["contexts"]
        )
        context_words = {
            arm: sum(len(chunk.content.split()) for chunk in chunks)
            for arm, chunks in contexts.items()
        }
        if context_mode == "matched" and len(set(context_words.values())) != 1:
            raise ValueError(f"QA context sizes differ for {row['question_id']}.")
        answerable = _is_answerable(row)
        if in_progress is None:
            in_progress = {
                "question_id": row["question_id"],
                "document_topic": row["document_topic"],
                "question": row["question"],
                "answerable": answerable,
                "expected_answer": row["answer"] if answerable else "UNANSWERABLE",
                "answers": {},
            }
            if progress_path is not None:
                _write_answer_progress(
                    progress_path,
                    cases,
                    in_progress,
                    rows,
                    answer_model,
                    judge_model,
                    context_mode,
                )
        answers = in_progress["answers"]
        for arm in QA_ARMS:
            if arm in answers:
                continue
            arm_result = replace(
                base_result,
                context=contexts[arm],
                evidence_coverage={},
            )
            provider.last_usage = None
            provider.last_latency_ms = None
            call_started = time.perf_counter()
            try:
                answer = _generate_qa_answer(arm_result, index.documents, provider)
                answer["generation_latency_ms"] = (
                    time.perf_counter() - call_started
                ) * 1000
                answer["retrieval_latency_ms"] = bundle.get(
                    "retrieval_latency_ms", {}
                ).get(arm)
                answer["end_to_end_latency_ms"] = (
                    answer["generation_latency_ms"]
                    + answer["retrieval_latency_ms"]
                    if answer["retrieval_latency_ms"] is not None
                    else None
                )
                answer["api_usage"] = provider.last_usage
                answer["citation_integrity"] = _citation_integrity(
                    answer,
                    contexts[arm],
                    index.chunks,
                    source_texts or {},
                )
                if (
                    not answerable
                    and _looks_like_abstention(answer["text"])
                    and not answer["unknown_citations"]
                ):
                    answer["citation_format_valid"] = True
                answers[arm] = answer
            except (OpenAIError, ValueError) as error:
                generation_latency_ms = (time.perf_counter() - call_started) * 1000
                retrieval_latency_ms = bundle.get(
                    "retrieval_latency_ms", {}
                ).get(arm)
                answers[arm] = {
                    "text": None,
                    "cited_evidence": [],
                    "citations": [],
                    "citation_format_valid": False,
                    "unknown_citations": [],
                    "generation_latency_ms": generation_latency_ms,
                    "retrieval_latency_ms": retrieval_latency_ms,
                    "end_to_end_latency_ms": (
                        generation_latency_ms + retrieval_latency_ms
                        if retrieval_latency_ms is not None
                        else None
                    ),
                    "api_usage": provider.last_usage,
                    "citation_integrity": None,
                    "error": {
                        "type": type(error).__name__,
                        "message": str(error),
                    },
                }
            if progress_path is not None:
                _write_answer_progress(
                    progress_path,
                    cases,
                    in_progress,
                    rows,
                    answer_model,
                    judge_model,
                    context_mode,
                )

        order = list(QA_ARMS)
        order.sort(key=lambda arm: _stable_rank(int(row["question_id"].encode().hex()[:8], 16), arm))
        blind_labels = {
            arm: chr(ord("A") + position)
            for position, arm in enumerate(order)
        }
        reference_passages = []
        if answerable and row["long_answer"].strip().casefold() != "na":
            reference_passages.append({
                "document_path": row["document_path"],
                "text": row["long_answer"],
            })
        required_facts = (
            [f"Reference answer: {row['answer']}"]
            if answerable
            else ["The answer is not present in the reference document; abstain rather than guess."]
        )
        judgment = None
        judge_error = None
        judge_usage = None
        judge_latency_ms = None
        if all(answer["error"] is None for answer in answers.values()):
            blinded_answers = {
                blind_labels[arm]: {
                    "answer": answers[arm]["text"],
                    "cited_retrieved_passages": answers[arm]["cited_evidence"],
                }
                for arm in QA_ARMS
            }
            try:
                raw_judgment = _judge_answers(
                    provider,
                    judge_model,
                    row["question"],
                    required_facts,
                    reference_passages,
                    blinded_answers,
                )
                judgment = {
                    arm: raw_judgment[blind_labels[arm]]
                    for arm in QA_ARMS
                }
                judge_usage = provider.last_usage
                judge_latency_ms = provider.last_latency_ms
            except (OpenAIError, ValueError) as error:
                judge_usage = provider.last_usage
                judge_latency_ms = provider.last_latency_ms
                judge_error = {
                    "type": type(error).__name__,
                    "message": str(error),
                }

        cases.append({
            "question_id": row["question_id"],
            "document_topic": row["document_topic"],
            "question": row["question"],
            "answerable": answerable,
            "expected_answer": row["answer"] if answerable else "UNANSWERABLE",
            "reference_passage": (
                row["long_answer"]
                if answerable and row["long_answer"].strip().casefold() != "na"
                else None
            ),
            "context_mode": context_mode,
            "context_words_per_arm": context_words,
            "blind_labels": blind_labels,
            "answers": {
                arm: _safe_answer_record(answers[arm])
                for arm in QA_ARMS
            },
            "judge_scores": judgment,
            "judge_error": judge_error,
            "judge_api_usage": judge_usage,
            "judge_latency_ms": judge_latency_ms,
        })
        if progress_path is not None:
            _write_answer_progress(
                progress_path,
                cases,
                None,
                rows,
                answer_model,
                judge_model,
                context_mode,
            )
        in_progress = None
        completed_ids.add(row["question_id"])
        print(f"Evaluated RepLiQA answer {number}/{len(rows)}", flush=True)

    return cases, _answer_qa_summary(cases)


def _answer_qa_summary(cases: list[dict]) -> dict:
    """Aggregate judge scores, failures, abstention rates, and pairwise results by arm."""
    judged = [case for case in cases if case["judge_scores"] is not None]
    summary = {
        "requested_cases": len(cases),
        "judged_cases": len(judged),
        "answerable_cases": sum(case["answerable"] for case in cases),
        "unanswerable_cases": sum(not case["answerable"] for case in cases),
        "arms": {},
        "pairwise_score_outcomes": {},
        "judge_input_tokens": _sum_usage(cases, "judge_api_usage", "input_tokens"),
        "judge_output_tokens": _sum_usage(cases, "judge_api_usage", "output_tokens"),
        "mean_judge_latency_ms": _mean_optional(
            case.get("judge_latency_ms") for case in cases
        ),
    }
    for arm in QA_ARMS:
        scored = [case["judge_scores"][arm] for case in judged]
        unanswerable_answers = [
            case["answers"][arm]["text"]
            for case in cases
            if not case["answerable"] and case["answers"][arm]["error"] is None
        ]
        summary["arms"][arm] = {
            key: statistics.mean(score[key] for score in scored) if scored else None
            for key in ("correctness", "completeness", "citation_support")
        }
        summary["arms"][arm]["mean_natural_context_words"] = _mean_optional(
            case["context_words_per_arm"][arm]
            for case in cases
            if case.get("context_mode") == "natural"
        )
        summary["arms"][arm]["mean_context_words"] = _mean_optional(
            case["context_words_per_arm"][arm]
            for case in cases
            if arm in case.get("context_words_per_arm", {})
        )
        summary["arms"][arm]["input_tokens"] = _sum_usage(
            cases, ("answers", arm, "api_usage"), "input_tokens"
        )
        summary["arms"][arm]["output_tokens"] = _sum_usage(
            cases, ("answers", arm, "api_usage"), "output_tokens"
        )
        summary["arms"][arm]["mean_generation_latency_ms"] = _mean_optional(
            case["answers"][arm].get("generation_latency_ms")
            for case in cases
        )
        summary["arms"][arm]["mean_retrieval_latency_ms"] = _mean_optional(
            case["answers"][arm].get("retrieval_latency_ms")
            for case in cases
        )
        summary["arms"][arm]["mean_end_to_end_latency_ms"] = _mean_optional(
            case["answers"][arm].get("end_to_end_latency_ms")
            for case in cases
        )
        for field in (
            "all_cited_chunks_exist",
            "all_cited_chunks_in_retrieved_context",
            "all_cited_text_matches_retrieved_chunk",
            "all_cited_text_matches_source_document",
        ):
            checks = [
                case["answers"][arm]["citation_integrity"][field]
                for case in cases
                if case["answers"][arm].get("citation_integrity") is not None
                and case["answers"][arm]["citation_integrity"][field] is not None
            ]
            summary["arms"][arm][field + "_rate"] = (
                statistics.mean(checks) if checks else None
            )
        summary["arms"][arm]["answer_failures"] = sum(
            case["answers"][arm]["error"] is not None for case in cases
        )
        summary["arms"][arm]["citation_format_failures"] = sum(
            case["answers"][arm]["error"] is None
            and not case["answers"][arm]["citation_format_valid"]
            for case in cases
        )
        summary["arms"][arm]["unanswerable_abstention_rate"] = (
            statistics.mean(_looks_like_abstention(text) for text in unanswerable_answers)
            if unanswerable_answers else None
        )
    for left_index, left in enumerate(QA_ARMS):
        for right in QA_ARMS[left_index + 1:]:
            wins = ties = losses = 0
            for case in judged:
                left_score = sum(case["judge_scores"][left][key] for key in (
                    "correctness", "completeness", "citation_support",
                ))
                right_score = sum(case["judge_scores"][right][key] for key in (
                    "correctness", "completeness", "citation_support",
                ))
                if left_score > right_score:
                    wins += 1
                elif right_score > left_score:
                    losses += 1
                else:
                    ties += 1
            summary["pairwise_score_outcomes"][f"{left}_vs_{right}"] = {
                f"{left}_wins": wins,
                f"{right}_wins": losses,
                "ties": ties,
            }
    return summary


def _sum_usage(cases: list[dict], path, field: str) -> int | None:
    """Sum reported token usage at a nested path, or return None if unavailable."""
    if isinstance(path, str):
        usage_records = [
            case.get(path) for case in cases
        ]
    else:
        usage_records = []
        for case in cases:
            value = case
            for key in path:
                value = value.get(key) if isinstance(value, dict) else None
            usage_records.append(value)
    values = [
        usage[field]
        for usage in usage_records
        if isinstance(usage, dict) and usage.get(field) is not None
    ]
    return sum(values) if values else None


def _apply_cost_estimates(
    summary: dict,
    input_rate: float | None,
    output_rate: float | None,
) -> None:
    """Estimate provider costs from reported token usage and configured rates."""
    if input_rate is None or output_rate is None:
        summary["estimated_judge_cost_usd"] = None
        summary["estimated_total_api_cost_usd"] = None
        for arm in summary["arms"].values():
            arm["estimated_generation_cost_usd"] = None
        return
    generation_costs = []
    for arm in summary["arms"].values():
        input_tokens = arm["input_tokens"]
        output_tokens = arm["output_tokens"]
        cost = (
            (input_tokens * input_rate + output_tokens * output_rate) / 1_000_000
            if input_tokens is not None and output_tokens is not None
            else None
        )
        arm["estimated_generation_cost_usd"] = cost
        if cost is not None:
            generation_costs.append(cost)
    judge_input = summary["judge_input_tokens"]
    judge_output = summary["judge_output_tokens"]
    judge_cost = (
        (judge_input * input_rate + judge_output * output_rate) / 1_000_000
        if judge_input is not None and judge_output is not None
        else None
    )
    summary["estimated_judge_cost_usd"] = judge_cost
    summary["estimated_total_api_cost_usd"] = (
        sum(generation_costs) + judge_cost
        if judge_cost is not None and len(generation_costs) == len(summary["arms"])
        else None
    )


def main() -> None:
    """Load and index a RepLiQA split, evaluate retrieval and answers, and write the report."""
    load_dotenv()
    _configure_huggingface_token()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", choices=SPLITS, default=DEFAULT_SPLIT)
    parser.add_argument("--database", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument(
        "--retrieval-limit",
        type=int,
        default=0,
        help="Evaluate a deterministic stratified subset; 0 evaluates the entire split.",
    )
    parser.add_argument(
        "--answer-sample-size",
        type=int,
        default=200,
        help="Number of stratified cases for LLM answer QA; 0 disables answer generation.",
    )
    parser.add_argument(
        "--answer-context-mode",
        choices=("matched", "natural", "both"),
        default="both",
        help="Evaluate matched-word contexts, natural contexts, or both.",
    )
    parser.add_argument("--input-cost-per-million-tokens", type=float)
    parser.add_argument("--output-cost-per-million-tokens", type=float)
    parser.add_argument(
        "--pricing-as-of",
        help="Date for the supplied API token rates, e.g. 2026-03-01.",
    )
    parser.add_argument("--seed", type=int, default=20261116)
    parser.add_argument("--bootstrap-replicates", type=int, default=2000)
    parser.add_argument("--global-top-k", type=int, default=30)
    parser.add_argument(
        "--retrieval-mode",
        choices=("hybrid", "vector"),
        default="hybrid",
        help="Initial retrieval mode for the full Isthmus arms.",
    )
    parser.add_argument(
        "--context-selection-policy",
        choices=("marginal_gain", "marginal_gain_per_token"),
        default="marginal_gain",
        help="Choose by marginal coverage alone or normalize the gain by chunk tokens.",
    )
    parser.add_argument(
        "--embedding-provider",
        choices=("transformers", "openai", "onnx"),
        default="transformers",
        help="Embedding backend; local Transformers MiniLM is free and the default.",
    )
    parser.add_argument(
        "--embedding-model",
        default="sentence-transformers/all-MiniLM-L6-v2",
        help="Hugging Face model ID, or an OpenAI model ID when selected.",
    )
    parser.add_argument(
        "--execution-provider",
        choices=("cpu", "directml", "cuda"),
        default="cpu",
        help="ONNX Runtime inference provider when --embedding-provider=onnx.",
    )
    parser.add_argument(
        "--embedding-cost-per-million-tokens",
        type=float,
        help="Optional dated input-token rate for the embedding API.",
    )
    parser.add_argument("--answer-model", default="gpt-4o-mini")
    parser.add_argument("--judge-model", default=os.getenv("ISTHMUS_QA_JUDGE_MODEL") or "gpt-4o-mini")
    args = parser.parse_args()
    if args.retrieval_limit < 0 or args.answer_sample_size < 0:
        parser.error("Sample sizes must not be negative.")
    if args.global_top_k <= 0:
        parser.error("--global-top-k must be positive.")
    if args.bootstrap_replicates <= 0:
        parser.error("--bootstrap-replicates must be positive.")
    if (args.input_cost_per_million_tokens is None) != (
        args.output_cost_per_million_tokens is None
    ):
        parser.error("Supply both input and output token rates, or neither.")
    if (
        args.input_cost_per_million_tokens is not None
        and (
            args.input_cost_per_million_tokens < 0
            or args.output_cost_per_million_tokens < 0
            or not args.pricing_as_of
        )
    ):
        parser.error("Token rates must be non-negative and require --pricing-as-of.")
    if args.embedding_cost_per_million_tokens is not None and (
        args.embedding_cost_per_million_tokens < 0 or not args.pricing_as_of
    ):
        parser.error(
            "Embedding token rates must be non-negative and require --pricing-as-of."
        )
    if (
        args.embedding_cost_per_million_tokens is not None
        and args.embedding_provider != "openai"
    ):
        parser.error(
            "Embedding API cost estimates require --embedding-provider=openai."
        )
    if args.pricing_as_of:
        try:
            date.fromisoformat(args.pricing_as_of)
        except ValueError:
            parser.error("--pricing-as-of must use YYYY-MM-DD.")

    rows, dataset_revision = load_repliqa(args.split)
    records = validate_rows(rows)
    if args.retrieval_limit:
        retrieval_rows = stratified_sample(rows, args.retrieval_limit, args.seed)
    else:
        retrieval_rows = sorted(rows, key=lambda row: row["question_id"])
    answer_rows = stratified_sample(
        retrieval_rows,
        min(args.answer_sample_size, len(retrieval_rows)),
        args.seed + 1,
    )
    answer_ids = {row["question_id"] for row in answer_rows}
    print(
        f"Loaded {len(rows)} RepLiQA rows across {len(records)} documents "
        f"from {args.split} at {dataset_revision}.",
        flush=True,
    )

    provider_names = {
        "cpu": ["CPUExecutionProvider"],
        "directml": ["DmlExecutionProvider", "CPUExecutionProvider"],
        "cuda": ["CUDAExecutionProvider", "CPUExecutionProvider"],
    }
    if args.embedding_provider == "openai":
        provider = TokenAwareOpenAIEmbeddingProvider(args.embedding_model)
        inference_providers = None
    elif args.embedding_provider == "transformers":
        provider = TransformersMiniLM(args.embedding_model)
        inference_providers = None
    else:
        preferred_providers = provider_names[args.execution_provider]
        provider = TokenAwareMiniLM(preferred_providers=preferred_providers)
        available_providers = provider.model.ort.get_available_providers()
        if preferred_providers[0] not in available_providers:
            parser.error(
                f"Requested {preferred_providers[0]}, but available ONNX providers are "
                f"{available_providers}."
            )
        provider.provider_id = f"{provider.provider_id}:{args.execution_provider}"
        inference_providers = provider.model.model.get_providers()
    configs = {
        policy: PipelineConfig(
            document_selection_policy=policy,
            context_selection_policy=args.context_selection_policy,
            global_top_k=args.global_top_k,
            retrieval_mode=args.retrieval_mode,
        )
        for policy in ("fixed_target", "marginal_coverage")
    }
    retrieval_started = time.perf_counter()
    answer_bundles = {}
    answer_qa_sections = {}
    per_case = []
    document_index_ids = {
        source_id: f"repliqa:{args.split}:{source_id}"
        for source_id in records
    }
    with SQLiteIndex(provider, args.database) as index:
        document_index_ids = index_corpus(index, args.split, records, provider)
        source_texts = {
            document_index_ids[source_id]: record["text"]
            for source_id, record in records.items()
        }
        pipelines = {
            policy: Isthmus(index, config)
            for policy, config in configs.items()
        }
        for number, row in enumerate(retrieval_rows, start=1):
            baseline_sets = {
                policy: {
                    baseline.name: baseline
                    for baseline in run_baselines(
                        index,
                        row["question"],
                        configs[policy],
                        pipelines[policy],
                    )
                }
                for policy in configs
            }
            reference_policy = baseline_sets["fixed_target"]
            marginal_policy = baseline_sets["marginal_coverage"]
            for name in (
                BASELINE_NAMES["top_k"],
                BASELINE_NAMES["fixed_window"],
                BASELINE_NAMES["adaptive_graph"],
                BASELINE_NAMES["sector_graph"],
                BASELINE_NAMES["hybrid"],
                BASELINE_NAMES["single_seed_graph"],
                BASELINE_NAMES["multi_seed_without_qualifies"],
            ):
                if tuple(
                    chunk.id for chunk in reference_policy[name].chunks
                ) != tuple(
                    chunk.id for chunk in marginal_policy[name].chunks
                ):
                    raise ValueError(f"Baseline {name} changed with selection policy.")

            arm_results = {
                **{
                    arm: reference_policy[name]
                    for arm, name in BASELINE_NAMES.items()
                },
                "marginal_coverage": marginal_policy[BASELINE_NAMES["fixed_target"]],
            }
            answerable = _is_answerable(row)
            gold_index_id = document_index_ids[row["document_id"]]
            arm_metrics = {}
            for arm, result in arm_results.items():
                actual_document_ids = set(result.document_ids)
                gold_chunks = tuple(
                    chunk for chunk in result.chunks
                    if chunk.document_id == gold_index_id
                )
                passage = _passage_metrics(
                    row,
                    gold_chunks,
                    records[row["document_id"]]["text"],
                    result.chunks,
                )
                arm_metrics[arm] = {
                    "gold_document_hit": (
                        float(gold_index_id in actual_document_ids)
                        if answerable else None
                    ),
                    **passage,
                    "chunks": len(result.chunks),
                    "context_words": sum(chunk.token_count for chunk in result.chunks),
                    "context_documents": len(result.document_ids),
                    "latency_ms": result.latency_ms,
                    "stage_latency_ms": result.stage_latency_ms,
                }

            per_case.append({
                "question_id": row["question_id"],
                "document_topic": row["document_topic"],
                "answerable": answerable,
                "arms": arm_metrics,
            })
            if row["question_id"] in answer_ids:
                qa_pipeline_result = pipelines["fixed_target"].query(row["question"])
                contexts = {
                    arm: tuple(result.chunks)
                    for arm, result in (
                        ("top_k", arm_results["top_k"]),
                        ("hybrid", arm_results["hybrid"]),
                        ("adaptive_graph", arm_results["adaptive_graph"]),
                        ("fixed_target", arm_results["fixed_target"]),
                        ("marginal_coverage", arm_results["marginal_coverage"]),
                    )
                }
                answer_bundles[row["question_id"]] = {
                    "contexts": contexts,
                    "base_result": qa_pipeline_result,
                    "retrieval_latency_ms": {
                        arm: arm_results[arm].latency_ms
                        for arm in QA_ARMS
                    },
                }
            if number % 100 == 0:
                print(f"Evaluated retrieval {number}/{len(retrieval_rows)}", flush=True)

        retrieval_summary = _retrieval_summary(
            per_case,
            tuple(arm_results),
        )
        if answer_rows:
            context_modes = (
                ("matched", "natural")
                if args.answer_context_mode == "both"
                else (args.answer_context_mode,)
            )
            for context_mode in context_modes:
                progress_path = args.report.with_suffix(
                    f".{context_mode}.qa-progress.json"
                )
                answer_cases, answer_summary = _answer_qa(
                    answer_rows,
                    answer_bundles,
                    index,
                    pipelines,
                    args.answer_model,
                    args.judge_model,
                    progress_path,
                    context_mode,
                    source_texts,
                )
                answer_summary["paired_bootstrap_95ci_vs_top_k"] = (
                    _paired_qa_bootstrap(
                        answer_cases,
                        args.seed + 1,
                        args.bootstrap_replicates,
                    )
                )
                _apply_cost_estimates(
                    answer_summary,
                    args.input_cost_per_million_tokens,
                    args.output_cost_per_million_tokens,
                )
                human_review_path = args.report.with_suffix(
                    ".human-review.csv"
                    if context_mode == "matched"
                    else ".natural-context.human-review.csv"
                )
                _write_human_review_csv(
                    human_review_path,
                    answer_cases,
                    answer_rows,
                    args.answer_model,
                    args.judge_model,
                )
                answer_qa_sections[context_mode] = {
                    "context_mode": context_mode,
                    "answer_model": args.answer_model,
                    "judge_model": args.judge_model,
                    "human_review_file": str(human_review_path),
                    "sample_seed": (
                        args.seed + 1
                        if 0 < args.answer_sample_size < len(retrieval_rows)
                        else None
                    ),
                    "sample_strategy": (
                        "Deterministic stratification by topic, answerability, and exception "
                        "question wording (a query-text proxy, not a labeled exception class); "
                        "when every retrieval question is used, no second QA sample is drawn."
                    ),
                    "context_matching": (
                        "All five contexts are truncated to the same whitespace-word count."
                        if context_mode == "matched"
                        else "Each retrieval arm is evaluated at its natural context size."
                    ),
                    "sample_size": args.answer_sample_size,
                    "citation_integrity_method": (
                        "Every emitted citation is checked for an existing index chunk, "
                        "presence in that arm's retrieved context, exact match to the "
                        "retrieved chunk text, and contiguous token match in the source document."
                    ),
                    "cost_estimate_note": (
                        "The configured token rates are applied to both answer and judge usage; "
                        "they are valid only when both calls use the same pricing."
                        if args.input_cost_per_million_tokens is not None
                        else "No token rates were supplied, so estimated API costs are null."
                    ),
                    "summary": answer_summary,
                    "cases": answer_cases,
                }

        report = {
            "dataset": DATASET_ID,
            "dataset_license": "CC BY 4.0",
            "dataset_revision": dataset_revision,
            "split": args.split,
            "split_recommendation": "Latest released split, as recommended by the RepLiQA dataset card.",
            "embedding_model": provider.provider_id,
            "inference_providers": inference_providers,
            "embedding_api_usage": (
                {
                    "input_tokens": provider.total_input_tokens,
                    "requests": provider.embedding_request_count,
                    "latency_ms": round(provider.total_embedding_latency_ms, 2),
                }
                if args.embedding_provider == "openai"
                else None
            ),
            "embedding_estimated_cost_usd": (
                provider.total_input_tokens
                * args.embedding_cost_per_million_tokens
                / 1_000_000
                if (
                    args.embedding_provider == "openai"
                    and args.embedding_cost_per_million_tokens is not None
                    and provider.total_input_tokens is not None
                )
                else None
            ),
            "embedding_pricing_as_of": (
                args.pricing_as_of
                if args.embedding_cost_per_million_tokens is not None
                else None
            ),
            "retrieval_configuration": {
                "global_top_k": configs["fixed_target"].global_top_k,
                "retrieval_mode": configs["fixed_target"].retrieval_mode,
                "context_selection_policy": configs[
                    "fixed_target"
                ].context_selection_policy,
                "global_word_budget": configs["fixed_target"].global_token_budget,
                "chunking": "Project text parser, 300-word maximum with the embedding model's token limit.",
                "document_selection_policies": ["fixed_target", "marginal_coverage"],
                "ablation_arms": {
                    "A: top-k": "Dense vector retrieval only.",
                    "B: fixed window": "Dense seeds plus adjacent chunks.",
                    "C: adaptive graph": "Multi-seed BFS with QUALIFIES enabled for exception queries.",
                    "D: sector + graph": "Sector-routed multi-seed BFS with QUALIFIES enabled.",
                    "E: document reranking": (
                        f"Full Isthmus with {args.retrieval_mode} retrieval and fixed-target selection."
                    ),
                    "F: hybrid BM25 + vector": "Hybrid retrieval only, without graph expansion.",
                    "G: single-seed BFS": "One dense seed per document; QUALIFIES disabled.",
                    "H: multi-seed BFS without QUALIFIES": (
                        "All dense seeds per document; QUALIFIES disabled."
                    ),
                    "marginal_coverage": (
                        f"Full Isthmus with {args.retrieval_mode} retrieval and marginal-coverage selection."
                    ),
                },
            },
            "retrieval_questions": len(retrieval_rows),
            "retrieval_sample_seed": args.seed if args.retrieval_limit else None,
            "retrieval_sample_strategy": (
                "Deterministic stratification by topic, answerability, and exception "
                "question wording; the exception stratum is a query-text proxy."
                if args.retrieval_limit else "Full split in question-ID order."
            ),
            "dataset_questions": len(rows),
            "indexed_documents": len(index.documents),
            "indexed_chunks": len(index.chunks),
            "valid_gold_passage_rate": (
                sum(
                    _passage_metrics(row, (), records[row["document_id"]]["text"])[
                        "source_passage_valid"
                    ] is True
                    for row in retrieval_rows
                    if _is_answerable(row)
                )
                / sum(_is_answerable(row) for row in retrieval_rows)
                if any(_is_answerable(row) for row in retrieval_rows)
                else None
            ),
            "retrieval_summary": retrieval_summary,
            "paired_bootstrap_95ci_vs_top_k": _paired_bootstrap_differences(
                per_case,
                tuple(arm_results),
                args.seed,
                args.bootstrap_replicates,
            ),
            "bootstrap_configuration": {
                "seed": args.seed,
                "replicates": args.bootstrap_replicates,
                "pairing": "Same question IDs; positive differences favor the named arm.",
            },
            "evidence_efficiency_method": (
                "Passage overlap uses case-folded Unicode word tokens. Recovered passage tokens "
                "come only from retrieved chunks in the labeled source document; precision and "
                "tokens per 1,000 context tokens use all retrieved-context word tokens. These "
                "are lexical proxies, not semantic entailment judgments."
            ),
            "requirement_coverage_note": (
                "RepLiQA does not contain requirement-level gold labels. The generic labeled-case "
                "evaluation reports context completeness against supplied requirement chunk IDs; "
                "pipeline-internal coverage scores are not ground truth."
            ),
            "retrieval_latency_method": (
                "Per-query retrieval latency excludes one-time graph-index construction; "
                "graph_setup_ms is reported separately in stage_latency_ms."
            ),
            "answer_qa": answer_qa_sections.get(
                "matched",
                answer_qa_sections.get(
                    "natural",
                    {
                        "context_mode": None,
                        "answer_model": None,
                        "judge_model": None,
                        "human_review_file": None,
                        "sample_size": 0,
                        "summary": _answer_qa_summary([]),
                        "cases": [],
                    },
                ),
            ),
            "natural_context_answer_qa": answer_qa_sections.get("natural"),
            "api_pricing": {
                "pricing_as_of": args.pricing_as_of,
                "input_cost_per_million_tokens_usd": args.input_cost_per_million_tokens,
                "output_cost_per_million_tokens_usd": args.output_cost_per_million_tokens,
            },
            "total_retrieval_and_qa_seconds": time.perf_counter() - retrieval_started,
            "per_case_retrieval": per_case,
        }
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(
        json.dumps(report, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    for context_mode in ("matched", "natural"):
        progress_path = args.report.with_suffix(
            f".{context_mode}.qa-progress.json"
        )
        if progress_path.exists():
            progress_path.unlink()
    print(json.dumps({
        "retrieval_summary": report["retrieval_summary"],
        "answer_qa_summary": report["answer_qa"]["summary"],
        "natural_context_answer_qa_summary": (
            report["natural_context_answer_qa"]["summary"]
            if report["natural_context_answer_qa"] is not None
            else None
        ),
        "report": str(args.report),
        "human_review_file": report["answer_qa"]["human_review_file"],
        "natural_context_human_review_file": (
            report["natural_context_answer_qa"]["human_review_file"]
            if report["natural_context_answer_qa"] is not None
            else None
        ),
    }, indent=2))


if __name__ == "__main__":
    main()
