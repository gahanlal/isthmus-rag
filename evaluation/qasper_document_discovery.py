"""Compare document-discovery and evidence-packing variants on QASPER validation."""

from __future__ import annotations

import argparse
from dataclasses import asdict, replace
import hashlib
import json
from pathlib import Path
import random
import statistics
import time

from evaluation.docugami_benchmark import DeterministicPlanner, TokenAwareMiniLM
from evaluation.crag_answer_qa import save
from evaluation.qasper_benchmark import (
    DATASET_REVISION,
    _paired_bootstrap,
    _paragraph_chunks,
    build_questions,
    dataset_revision,
    index_corpus,
    load_split,
)
from evaluation.qasper_funnel import SEED, STAGES, funnel_chunks, score_chunks
from isthmus.context import budget_neighborhoods
from isthmus.evaluation.baselines import _fixed_window
from isthmus.index import SQLiteIndex
from isthmus.pipeline import Isthmus, PipelineConfig


WORD_BUDGET = 800
METRICS = (
    "document_hit", "evidence_item_recall", "complete_evidence_set",
    "gold_evidence_word_precision", "context_words",
)


def word_count(chunks):
    return sum(len(chunk.content.split()) for chunk in chunks)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("data/benchmarks/qasper"))
    parser.add_argument("--database", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--sample-size", type=int, default=100)
    parser.add_argument("--checkpoint", type=Path)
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
        (q for record in splits["validation"] for q in build_questions(record)
         if q.answerability in ("answerable", "mixed") and q.evidence_items),
        key=lambda q: q.question_id,
    )
    if len(eligible) < args.sample_size:
        raise ValueError("Not enough eligible validation questions")
    sample = random.Random(SEED).sample(eligible, args.sample_size)
    default = PipelineConfig()
    configs = {
        "isthmus": default,
        "diverse": replace(default, document_diversity=True),
        "reranked": replace(default, document_selection_policy="retrieval_evidence"),
        "combined": replace(default, document_diversity=True, document_selection_policy="retrieval_evidence"),
    }
    provider = TokenAwareMiniLM(preferred_providers=["CPUExecutionProvider"])
    checkpoint_config = json.loads(json.dumps({
        "revision": DATASET_REVISION, "seed": SEED,
        "questions": [question.question_id for question in sample],
        "configs": {name: asdict(config) for name, config in configs.items()},
        "word_budget": WORD_BUDGET,
    }))
    rows = []
    if args.checkpoint and args.checkpoint.exists():
        checkpoint = json.loads(args.checkpoint.read_text(encoding="utf-8"))
        if checkpoint["config"] != checkpoint_config:
            raise ValueError("Checkpoint does not match the evaluation configuration.")
        rows = checkpoint["rows"]
        if [row["question_id"] for row in rows] != checkpoint_config["questions"][:len(rows)]:
            raise ValueError("Checkpoint questions do not match the sample.")
    started = time.perf_counter()
    with SQLiteIndex(provider, args.database) as index:
        index_corpus(index, records, provider)
        paragraphs = _paragraph_chunks(index)
        pipeline = Isthmus(index, default, query_planner=DeterministicPlanner())
        for number, question in enumerate(sample[len(rows):], len(rows) + 1):
            vector = index.embed_query(question.query)
            standard_hits = index.search_hybrid(
                question.query, limit=default.global_top_k, query_vector=vector,
            )
            overfetched_hits = index.search_hybrid(
                question.query, limit=3 * default.global_top_k, query_vector=vector,
            )
            mapping = paragraphs.get(question.document_id, {})
            measured = {}
            stages_by_arm = {}
            for name, config in configs.items():
                pipeline.config = config
                hits = overfetched_hits if config.document_diversity else standard_hits
                result = pipeline.query(question.query, query_vector=vector, global_hits=hits)
                stages = funnel_chunks(result, index.chunks)
                stages_by_arm[name] = {
                    stage: score_chunks(question, stage, chunks, mapping, matched=False)
                    for stage, chunks in stages.items()
                }
                context = budget_neighborhoods(result, WORD_BUDGET, word_count)
                measured[name] = score_chunks(question, name, context, mapping, matched=False)
                if name == "isthmus":
                    for baseline, chunks in (
                        ("hybrid", tuple(hit.chunk for hit in standard_hits)),
                        ("fixed_window", _fixed_window(index, standard_hits)),
                    ):
                        baseline_result = replace(result, context=chunks, global_hits=standard_hits)
                        bounded = budget_neighborhoods(baseline_result, WORD_BUDGET, word_count)
                        measured[baseline] = score_chunks(question, baseline, bounded, mapping, matched=False)
                if name == "combined":
                    balanced = budget_neighborhoods(result, WORD_BUDGET, word_count, seed_first=True)
                    measured["combined_seed_first"] = score_chunks(
                        question, "combined_seed_first", balanced, mapping, matched=False,
                    )
            rows.append({
                "question_id": question.question_id,
                "raw_hybrid_30_document_hit": any(hit.chunk.document_id == question.document_id for hit in standard_hits),
                "raw_hybrid_90_document_hit": any(hit.chunk.document_id == question.document_id for hit in overfetched_hits),
                "stages": stages_by_arm,
                "contexts": measured,
            })
            if args.checkpoint:
                save(args.checkpoint, {"config": checkpoint_config, "rows": rows})
            if number % 10 == 0 or number == len(sample):
                print(f"Evaluated {number}/{len(sample)} validation questions", flush=True)

    arms = tuple(rows[0]["contexts"])
    summary = {
        arm: {
            metric: statistics.fmean(
                row["contexts"][arm][metric] for row in rows
                if row["contexts"][arm][metric] is not None
            )
            for metric in METRICS
        }
        for arm in arms
    }
    funnel = {
        arm: {
            stage: {
                metric: statistics.fmean(
                    row["stages"][arm][stage][metric] for row in rows
                    if row["stages"][arm][stage][metric] is not None
                )
                for metric in ("document_hit", "evidence_item_recall")
            }
            for stage in STAGES
        }
        for arm in configs
    }
    paired_rows = [metrics for row in rows for metrics in row["contexts"].values()]
    comparisons = {
        f"{left}_minus_{right}": _paired_bootstrap(
            paired_rows, left, right, METRICS, resamples=2000, seed=SEED,
        )
        for left, right in (
            ("diverse", "isthmus"), ("reranked", "isthmus"),
            ("combined", "isthmus"), ("combined_seed_first", "combined"),
            ("combined_seed_first", "hybrid"), ("combined_seed_first", "fixed_window"),
        )
    }
    report = {
        "dataset_revision": DATASET_REVISION,
        "evaluation_split": "validation (reused; exploratory)",
        "sampling": {"seed": SEED, "eligible": len(eligible), "sample_size": len(sample)},
        "input_sha256": {
            str(path.relative_to(args.data_dir)): hashlib.sha256(path.read_bytes()).hexdigest()
            for split in splits for path in sorted((args.data_dir / split).glob("*.arrow"))
        },
        "configs": {name: asdict(config) for name, config in configs.items()},
        "word_budget_per_context": WORD_BUDGET,
        "budget_note": "Independent content-word caps, not matched actual sizes or serialized token budgets.",
        "raw_document_hit": {
            str(k): statistics.fmean(row[f"raw_hybrid_{k}_document_hit"] for row in rows)
            for k in (30, 90)
        },
        "summary": summary,
        "funnel": funnel,
        "paired_bootstrap_95_percent": comparisons,
        "elapsed_seconds": time.perf_counter() - started,
        "per_case": rows,
    }
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({"summary": summary, "raw_document_hit": report["raw_document_hit"]}, indent=2))


if __name__ == "__main__":
    main()
