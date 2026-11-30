"""Recheck and compare saved four-arm QASPER contexts without model calls."""

from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import replace
import hashlib
import json
from pathlib import Path
import statistics

from evaluation.docugami_benchmark import TokenAwareMiniLM
from evaluation.qasper_benchmark import (
    DATASET_REVISION, _paired_bootstrap, _paragraph_chunks, _score_result,
    build_questions, dataset_revision, index_corpus, load_split,
)
from isthmus.evaluation.baselines import BaselineResult
from isthmus.index import SQLiteIndex


ARMS = ("dense", "hybrid", "hybrid_rerank", "isthmus")
EVIDENCE_METRICS = (
    "evidence_item_recall", "complete_evidence_set", "gold_evidence_word_precision",
)
DOCUMENT_METRICS = ("document_hit", "document_precision")
SEED = 20261202


def analyze(cases: list[dict], resamples: int = 2000) -> dict:
    """Compare matched context metrics and paired question outcomes."""
    if not cases or len({case["question_id"] for case in cases}) != len(cases):
        raise ValueError("Cases must have unique question IDs.")
    rows = []
    for case in cases:
        if set(case["arms"]) != set(ARMS):
            raise ValueError("Each case must have exactly four arms.")
        values = [case["arms"][arm]["retrieval"] for arm in ARMS]
        if len({value["context_words"] for value in values}) != 1:
            raise ValueError("Contexts must have matched word counts.")
        if any(value["context_words"] > 800 or not value["context_size_matched"] for value in values):
            raise ValueError("Contexts must be matched and no larger than 800 words.")
        for arm, value in zip(ARMS, values):
            if value["question_id"] != case["question_id"] or value["baseline"] != arm:
                raise ValueError("Retrieval metrics do not match their case and arm.")
            row = dict(value)
            if case["answerability"] not in ("answerable", "mixed"):
                for metric in EVIDENCE_METRICS:
                    row[metric] = None
            if row["evidence_item_recall"] is None:
                row["gold_evidence_word_precision"] = None
            rows.append(row)
    fields = DOCUMENT_METRICS + EVIDENCE_METRICS
    summary = {}
    for arm in ARMS:
        arm_rows = [row for row in rows if row["baseline"] == arm]
        summary[arm] = {
            metric: {
                "cases": len(values),
                "mean": statistics.fmean(values) if values else None,
            }
            for metric in fields
            for values in ([row[metric] for row in arm_rows if row[metric] is not None],)
        }
    comparisons = {}
    for other in ARMS[:-1]:
        comparison = _paired_bootstrap(rows, "isthmus", other, fields, resamples=resamples, seed=SEED)
        by_arm = {
            arm: {row["question_id"]: row for row in rows if row["baseline"] == arm}
            for arm in ("isthmus", other)
        }
        for metric in fields:
            counts = Counter()
            for identifier in by_arm["isthmus"]:
                left, right = (by_arm[arm][identifier][metric] for arm in ("isthmus", other))
                if left is None or right is None:
                    continue
                counts["wins" if left > right else "losses" if left < right else "ties"] += 1
            comparison["metrics"][metric].update({name: counts[name] for name in ("wins", "ties", "losses")})
        comparisons[other] = comparison
    return {
        "question_count": len(cases),
        "paper_count": len({case["gold_document_id"] for case in cases}),
        "answerability": dict(Counter(case["answerability"] for case in cases)),
        "mean_context_words": statistics.fmean(
            case["arms"]["isthmus"]["retrieval"]["context_words"] for case in cases
        ),
        "arms": summary,
        "isthmus_minus": comparisons,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=Path("evaluation/results/qasper-four-arm-comparison.json"))
    parser.add_argument("--data-dir", type=Path, default=Path("data/benchmarks/qasper"))
    parser.add_argument("--database", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    args = parser.parse_args()
    if args.report.exists():
        raise FileExistsError("Use a new report path.")
    source_bytes = args.source.read_bytes()
    source = json.loads(source_bytes)
    if source["config"]["dataset_revision"] != DATASET_REVISION or dataset_revision(args.data_dir) != DATASET_REVISION:
        raise ValueError("Unexpected QASPER dataset revision.")
    for name, digest in source["config"]["input_sha256"].items():
        if hashlib.sha256((args.data_dir / name).read_bytes()).hexdigest() != digest:
            raise ValueError(f"Dataset hash differs: {name}")
    splits = {name: load_split(args.data_dir, name) for name in ("train", "validation", "test")}
    records = [record for split in splits.values() for record in split]
    questions = {
        question.question_id: question
        for record in splits["test"] for question in build_questions(record)
    }
    cases = list(source["cases"].values())
    if len(cases) != source["completed_cases"] or set(source["config"]["question_ids"]) != set(source["cases"]):
        raise ValueError("Source report is incomplete.")
    provider = TokenAwareMiniLM(preferred_providers=["CPUExecutionProvider"])
    with SQLiteIndex(provider, args.database) as index:
        index_corpus(index, records, provider)
        paragraphs = _paragraph_chunks(index)
        for case in cases:
            question = questions[case["question_id"]]
            if case["gold_document_id"] != question.document_id or case["answerability"] != question.answerability:
                raise ValueError("Case labels differ from the dataset.")
            for arm in ARMS:
                item = case["arms"][arm]
                chunks = []
                for passage in item["sources"]:
                    original = index.chunks[passage["chunk_id"]]
                    if original.document_id != passage["document_id"]:
                        raise ValueError("Source document differs from the index.")
                    words = passage["content"].split()
                    if words != original.content.split()[:len(words)]:
                        raise ValueError("Stored source is not an indexed chunk or word prefix.")
                    chunks.append(replace(original, content=passage["content"]))
                result = BaselineResult(arm, tuple(chunks), tuple(dict.fromkeys(c.document_id for c in chunks)), 0.0)
                recomputed = _score_result(question, result, paragraphs.get(question.document_id, {}), context_size_matched=True)
                for key in DOCUMENT_METRICS + EVIDENCE_METRICS + ("context_words",):
                    if recomputed[key] != item["retrieval"][key]:
                        raise ValueError(f"Stored {key} differs for {case['question_id']}/{arm}.")
    report = {
        "source_sha256": hashlib.sha256(source_bytes).hexdigest(),
        "dataset_revision": DATASET_REVISION,
        "method": "Saved paper-aware contexts; recomputed exact normalized evidence-text metrics from the indexed corpus; no API calls.",
        "limitations": "Stratified reused QASPER test sample, not population proportional; question bootstrap ignores shared papers; multiple comparisons are exploratory; evidence text matching is not semantic support or answer correctness.",
        "summary": analyze(cases),
    }
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report["summary"], indent=2))


if __name__ == "__main__":
    main()
