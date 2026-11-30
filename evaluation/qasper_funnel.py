"""Trace QASPER retrieval stages and test one hybrid-preserving context."""

from __future__ import annotations

import argparse
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import random
import statistics
import time

from evaluation.docugami_benchmark import (
    DeterministicPlanner,
    TokenAwareMiniLM,
    match_context_words_many,
)
from evaluation.qasper_benchmark import (
    DATASET_REVISION,
    QasperQuestion,
    _paired_bootstrap,
    _paragraph_chunks,
    _score_result,
    build_questions,
    dataset_revision,
    index_corpus,
    load_split,
)
from isthmus.evaluation.baselines import BaselineResult
from isthmus.index import SQLiteIndex
from isthmus.models import Chunk, RetrievalResult, SearchHit
from isthmus.pipeline import Isthmus, PipelineConfig


SEED = 20261201
WORD_BUDGET = 800
STAGES = (
    "hybrid_hits",
    "sector_eligible_hits",
    "candidate_hits",
    "graph_visited",
    "graph_included",
    "selected_packages",
    "final_context",
)
ARMS = ("hybrid", "isthmus", "hybrid_first")
METRICS = ("document_hit", "evidence_item_recall", "complete_evidence_set")


def hybrid_first(hits: tuple[SearchHit, ...], context: tuple[Chunk, ...]) -> tuple[Chunk, ...]:
    """Reserve the highest-ranked hybrid chunk before the existing context."""
    first = (hits[0].chunk,) if hits else ()
    seen = {chunk.id for chunk in first}
    remaining = tuple(chunk for chunk in context if chunk.id not in seen)
    return first + remaining


def funnel_chunks(result: RetrievalResult, chunks: dict[str, Chunk]) -> dict[str, tuple[Chunk, ...]]:
    """Collect actual chunks present at each observable pipeline stage."""
    selected_sectors = set(result.selected_sector_ids)
    candidates = set(result.candidate_document_ids)
    selected = set(result.selected_document_ids)

    def package_chunks(field: str, selected_only: bool = False) -> tuple[Chunk, ...]:
        identifiers = dict.fromkeys(
            chunk_id
            for package in result.evidence_packages
            if not selected_only or package.document_id in selected
            for chunk_id in getattr(package, field)
        )
        return tuple(chunks[chunk_id] for chunk_id in identifiers)

    return {
        "hybrid_hits": tuple(hit.chunk for hit in result.global_hits),
        "sector_eligible_hits": tuple(
            hit.chunk for hit in result.global_hits if hit.chunk.sector_id in selected_sectors
        ),
        "candidate_hits": tuple(
            hit.chunk for hit in result.global_hits if hit.chunk.document_id in candidates
        ),
        "graph_visited": package_chunks("visited_chunk_ids"),
        "graph_included": package_chunks("included_chunk_ids"),
        "selected_packages": package_chunks("included_chunk_ids", selected_only=True),
        "final_context": result.context,
    }


def score_chunks(
    question: QasperQuestion,
    name: str,
    chunks: tuple[Chunk, ...],
    paragraph_chunks: dict[tuple[int, int], frozenset[str]],
    *,
    matched: bool,
) -> dict:
    result = BaselineResult(name, chunks, tuple(dict.fromkeys(c.document_id for c in chunks)), 0.0)
    return _score_result(question, result, paragraph_chunks, context_size_matched=matched)


def summarize(rows: list[dict]) -> dict:
    if not rows:
        raise ValueError("No validation cases were evaluated")
    summary = {}
    for arm in ARMS:
        values = [row["matched"][arm] for row in rows]
        summary[arm] = {
            "cases": len(values),
            **{
                field: statistics.fmean(v[field] for v in values if v[field] is not None)
                for field in METRICS
            },
            "mean_context_words": statistics.fmean(v["context_words"] for v in values),
        }
    stage_summary = {
        stage: {
            "document_hit": statistics.fmean(row["funnel"][stage]["document_hit"] for row in rows),
            "evidence_item_recall": statistics.fmean(
                row["funnel"][stage]["evidence_item_recall"] for row in rows
            ),
        }
        for stage in STAGES
    }
    paired_rows = [
        {"baseline": arm, **row["matched"][arm]}
        for row in rows for arm in ARMS
    ]
    return {
        "matched_context": summary,
        "funnel": stage_summary,
        "hybrid_first_minus_isthmus": _paired_bootstrap(
            paired_rows, "hybrid_first", "isthmus", METRICS, resamples=2000, seed=SEED
        ),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("data/benchmarks/qasper"))
    parser.add_argument("--database", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--sample-size", type=int, default=100)
    args = parser.parse_args()
    if args.sample_size < 1:
        parser.error("--sample-size must be positive")
    if args.report.exists():
        raise FileExistsError("Use a new report path; this evaluation does not resume.")
    if dataset_revision(args.data_dir) != DATASET_REVISION:
        raise ValueError("Unexpected QASPER dataset revision")
    splits = {name: load_split(args.data_dir, name) for name in ("train", "validation", "test")}
    records = [record for rows in splits.values() for record in rows]
    eligible = sorted(
        (
            q for record in splits["validation"] for q in build_questions(record)
            if q.answerability in ("answerable", "mixed") and q.evidence_items
        ),
        key=lambda q: q.question_id,
    )
    if len(eligible) < args.sample_size:
        raise ValueError("Not enough eligible validation questions")
    sample = random.Random(SEED).sample(eligible, args.sample_size)
    provider = TokenAwareMiniLM(preferred_providers=["CPUExecutionProvider"])
    config = PipelineConfig()
    rows = []
    started = time.perf_counter()
    with SQLiteIndex(provider, args.database) as index:
        index_corpus(index, records, provider)
        paragraphs = _paragraph_chunks(index)
        pipeline = Isthmus(index, config, query_planner=DeterministicPlanner())
        for number, question in enumerate(sample, 1):
            vector = index.embed_query(question.query)
            hits = index.search_hybrid(question.query, limit=config.global_top_k, query_vector=vector)
            result = pipeline.query(question.query, query_vector=vector, global_hits=hits)
            stages = funnel_chunks(result, index.chunks)
            matched = match_context_words_many(
                {
                    "hybrid": stages["hybrid_hits"],
                    "isthmus": result.context,
                    "hybrid_first": hybrid_first(hits, result.context),
                },
                WORD_BUDGET,
            )
            mapping = paragraphs.get(question.document_id, {})
            rows.append({
                "question_id": question.question_id,
                "gold_document_id": question.document_id,
                "answerability": question.answerability,
                "selected_sectors": list(result.selected_sector_ids),
                "candidate_document_ids": list(result.candidate_document_ids),
                "selected_document_ids": list(result.selected_document_ids),
                "fallback_used": result.fallback_used,
                "funnel": {
                    name: score_chunks(question, name, chunks, mapping, matched=False)
                    for name, chunks in stages.items()
                },
                "matched": {
                    name: score_chunks(question, name, chunks, mapping, matched=True)
                    for name, chunks in matched.items()
                },
            })
            if number % 25 == 0 or number == len(sample):
                print(f"Evaluated {number}/{len(sample)} validation questions", flush=True)
    report = {
        "dataset_revision": DATASET_REVISION,
        "evaluation_split": "validation",
        "sampling": {"seed": SEED, "eligible": len(eligible), "sample_size": len(sample)},
        "input_sha256": {
            str(path.relative_to(args.data_dir)): hashlib.sha256(path.read_bytes()).hexdigest()
            for split in splits for path in sorted((args.data_dir / split).glob("*.arrow"))
        },
        "pipeline_config": asdict(config),
        "experimental_strategy": "Place the first hybrid-ranked chunk before the existing context; deduplicate by chunk ID.",
        "word_budget": WORD_BUDGET,
        "elapsed_seconds": time.perf_counter() - started,
        "summary": summarize(rows),
        "per_case": rows,
    }
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(report["summary"], indent=2))


if __name__ == "__main__":
    main()
