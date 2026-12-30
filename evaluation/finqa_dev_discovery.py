"""Explore document discovery on the full FinQA development-page corpus."""

from __future__ import annotations

import argparse
from dataclasses import asdict, replace
import hashlib
import json
from pathlib import Path
import random
import statistics
import time

import tiktoken

from evaluation.contract_context_analysis import paired
from evaluation.contract_context_benchmark import MODEL
from evaluation.crag_answer_qa import save
from evaluation.docugami_benchmark import DeterministicPlanner, TokenAwareMiniLM
from evaluation.evidence_discovery import build_index, score_context
from evaluation.evidence_domains import finance_records
from evaluation.qasper_controlled_qa import evidence_tokens
from isthmus.context import budget_neighborhoods
from isthmus.evaluation.baselines import _fixed_window
from isthmus.pipeline import Isthmus, PipelineConfig
from isthmus.query import understand_query


DATA_SHA256 = "a847fb7e0d61a3125a1e2909852df6b89f1ee64d2c5ff1bf689e332214deee51"
SEED = 20261206
BUDGET = 2048
METRICS = ("document_hit", "span_recall", "all_spans", "evidence_tokens")


def choose_cases(records, count_tokens, sample_size):
    eligible = [
        record for record in records
        if count_tokens(record["query"]) <= 256
        and all(count_tokens(r.description) <= 256 for r in understand_query(record["query"]).requirements)
    ]
    random.Random(SEED).shuffle(eligible)
    cases = []
    seen = set()
    for record in eligible:
        if record["document_id"] not in seen:
            cases.append(record)
            seen.add(record["document_id"])
            if len(cases) == sample_size:
                return cases
    raise ValueError("Not enough eligible distinct source pages.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data/benchmarks/finqa/dev.json"))
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--sample-size", type=int, default=50)
    args = parser.parse_args()
    if args.sample_size < 1:
        parser.error("--sample-size must be positive")
    if args.report.exists():
        raise FileExistsError("Use a new report path.")
    digest = hashlib.sha256(args.data.read_bytes()).hexdigest()
    if digest != DATA_SHA256:
        raise ValueError("Unexpected FinQA development dataset hash.")

    started = time.perf_counter()
    records = finance_records(args.data)
    provider = TokenAwareMiniLM(preferred_providers=["CPUExecutionProvider"])
    cases = choose_cases(records, provider.count_tokens, args.sample_size)
    index, offsets = build_index(records, provider)
    encoding = tiktoken.encoding_for_model(MODEL)
    count = lambda chunks: evidence_tokens(chunks, index.documents, encoding)
    default = PipelineConfig()
    configs = {
        "isthmus": default,
        "diverse": replace(default, document_diversity=True),
        "reranked": replace(default, document_selection_policy="retrieval_evidence"),
        "combined": replace(default, document_diversity=True, document_selection_policy="retrieval_evidence"),
    }
    pipeline = Isthmus(index, default, query_planner=DeterministicPlanner())
    rows = []
    for number, record in enumerate(cases, 1):
        vector = index.embed_query(record["query"])
        standard = index.search_hybrid(record["query"], limit=30, query_vector=vector)
        overfetch = index.search_hybrid(record["query"], limit=90, query_vector=vector)
        results, stages = {}, {}
        for name, config in configs.items():
            pipeline.config = config
            result = pipeline.query(
                record["query"], query_vector=vector,
                global_hits=overfetch if config.document_diversity else standard,
            )
            results[name] = result
            stages[name] = {
                "candidate_hit": record["document_id"] in result.candidate_document_ids,
                "selected_hit": record["document_id"] in result.selected_document_ids,
            }
        base = results["isthmus"]
        baselines = {
            "hybrid": tuple(hit.chunk for hit in standard),
            "window": _fixed_window(index, standard),
        }
        contexts = {
            name: budget_neighborhoods(replace(base, context=chunks, global_hits=standard), BUDGET, count)
            for name, chunks in baselines.items()
        }
        contexts.update({
            name: budget_neighborhoods(result, BUDGET, count)
            for name, result in results.items()
        })
        contexts["combined_seed_first"] = budget_neighborhoods(
            results["combined"], BUDGET, count, seed_first=True,
        )
        if any(count(context) > BUDGET for context in contexts.values()):
            raise ValueError("A context exceeded the serialized evidence token cap.")
        rows.append({
            "case_id": record["id"],
            "document_id": record["document_id"],
            "raw_hit_30": any(hit.chunk.document_id == record["document_id"] for hit in standard),
            "raw_hit_90": any(hit.chunk.document_id == record["document_id"] for hit in overfetch),
            "stages": stages,
            "contexts": {
                name: score_context(record, context, offsets[record["document_id"]], index.documents, encoding)
                for name, context in contexts.items()
            },
        })
        if number % 10 == 0 or number == len(cases):
            print(f"Evaluated {number}/{len(cases)} development questions", flush=True)

    arms = rows[0]["contexts"]
    summary = {
        name: {metric: statistics.fmean(row["contexts"][name][metric] for row in rows) for metric in METRICS}
        for name in arms
    }
    pairs = {}
    for name in arms:
        if name == "isthmus":
            continue
        pairs[name + "_minus_isthmus"] = {
            metric: paired(
                [row["contexts"][name][metric] for row in rows],
                [row["contexts"]["isthmus"][metric] for row in rows],
            )
            for metric in ("document_hit", "span_recall")
        }
    report = {
        "source": "https://github.com/czyssrs/FinQA/tree/0f16e2867befa6840783e58be38c9efb9229d742/dataset",
        "data_sha256": digest,
        "seed": SEED,
        "sample_size": len(cases),
        "corpus_documents": len(index.documents),
        "corpus_chunks": len(index.chunks),
        "evidence_token_cap": BUDGET,
        "pipeline_configs": {name: asdict(config) for name, config in configs.items()},
        "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "raw_document_hit": {
            str(k): statistics.fmean(row[f"raw_hit_{k}"] for row in rows) for k in (30, 90)
        },
        "stages": {
            name: {
                stage: statistics.fmean(row["stages"][name][stage] for row in rows)
                for stage in ("candidate_hit", "selected_hit")
            }
            for name in configs
        },
        "summary": summary,
        "paired_question_bootstrap": pairs,
        "elapsed_seconds": time.perf_counter() - started,
        "limitations": (
            "Exploratory development split; page-level corpus, not full annual reports. "
            "One sampled question per page; only designated page and annotated spans are labeled. "
            "Equal token caps do not imply equal actual sizes. No generated answers or numerical accuracy."
        ),
        "per_case": rows,
    }
    args.report.parent.mkdir(parents=True, exist_ok=True)
    save(args.report, report)
    print(json.dumps({"summary": summary, "raw_document_hit": report["raw_document_hit"], "stages": report["stages"]}, indent=2))


if __name__ == "__main__":
    main()
