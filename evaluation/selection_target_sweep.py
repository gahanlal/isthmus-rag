"""Compare retrieval-aware document targets on finance and support datasets."""

from __future__ import annotations

import argparse
from dataclasses import asdict, replace
import hashlib
import json
from pathlib import Path
import statistics
import time

import tiktoken

from evaluation.contract_context_analysis import paired
from evaluation.contract_context_benchmark import MODEL
from evaluation.crag_answer_qa import save
from evaluation.docugami_benchmark import DeterministicPlanner, TokenAwareMiniLM
from evaluation.evidence_discovery import build_index, score_context
from evaluation.evidence_domains import DATASETS, EXPECTED_SHA256, finance_records, technical_records
from evaluation.finqa_dev_discovery import DATA_SHA256, SEED, choose_cases
from evaluation.qasper_controlled_qa import evidence_tokens
from evaluation.selection_ablation import technical_corpus
from isthmus.context import budget_neighborhoods
from isthmus.pipeline import Isthmus, PipelineConfig


BUDGETS = (1024, 2048)
METRICS = ("document_hit", "span_recall", "all_spans", "evidence_tokens")


def excluded_documents(paths):
    """Exclude every source document evaluated in the supplied earlier reports."""
    excluded = set()
    for path in paths:
        report = json.loads(path.read_text(encoding="utf-8"))
        rows = report["per_case"]
        if not isinstance(rows, list) or not rows:
            raise ValueError(f"Expected nonempty per_case records in {path}.")
        for row in rows:
            document_id = row["document_id"]
            if not isinstance(document_id, str) or not document_id:
                raise ValueError(f"Invalid document ID in {path}.")
            excluded.add(document_id)
    return excluded


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--domain", choices=("finance-dev", "finance-test", "technical"), required=True)
    parser.add_argument("--sample-size", type=int, default=50)
    parser.add_argument("--exclude-report", type=Path, action="append", default=[])
    parser.add_argument("--report", type=Path, required=True)
    args = parser.parse_args()
    if args.sample_size < 1:
        parser.error("--sample-size must be positive")
    if args.report.exists():
        raise FileExistsError("Use a new report path.")
    if args.domain == "finance-dev":
        path, digest, loader = Path("data/benchmarks/finqa/dev.json"), DATA_SHA256, finance_records
    elif args.domain == "finance-test":
        path, digest, loader = DATASETS["finance"], EXPECTED_SHA256["finance"], finance_records
    else:
        path, digest, loader = DATASETS["technical"], EXPECTED_SHA256["technical"], technical_records
    if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
        raise ValueError("Unexpected dataset hash.")
    excluded = excluded_documents(args.exclude_report)

    started = time.perf_counter()
    records = loader(path)
    corpus = technical_corpus(path) if args.domain == "technical" else records
    provider = TokenAwareMiniLM(preferred_providers=["CPUExecutionProvider"])
    cases = choose_cases(
        [record for record in records if record["document_id"] not in excluded],
        provider.count_tokens, args.sample_size,
    )
    index, offsets = build_index(corpus, provider)
    encoding = tiktoken.encoding_for_model(MODEL)
    count = lambda chunks: evidence_tokens(chunks, index.documents, encoding)
    default = PipelineConfig()
    configs = {
        "default": default,
        **{
            f"target_{target}": replace(
                default, document_selection_policy="retrieval_evidence", target_documents=target,
            )
            for target in (1, 2, 3)
        },
    }
    pipeline = Isthmus(index, default, query_planner=DeterministicPlanner())
    rows = []
    for number, record in enumerate(cases, 1):
        vector = index.embed_query(record["query"])
        hits = index.search_hybrid(record["query"], limit=default.global_top_k, query_vector=vector)
        results, stages = {}, {}
        for name, config in configs.items():
            pipeline.config = config
            result = pipeline.query(record["query"], query_vector=vector, global_hits=hits)
            results[name] = result
            stages[name] = {
                "candidate_hit": record["document_id"] in result.candidate_document_ids,
                "selected_hit": record["document_id"] in result.selected_document_ids,
                "selected_count": len(result.selected_document_ids),
            }
        base = results["default"]
        bounded_by_budget = {}
        for budget in BUDGETS:
            bounded = {
                "hybrid": budget_neighborhoods(
                    replace(base, context=tuple(hit.chunk for hit in hits), global_hits=hits),
                    budget, count,
                )
            }
            for name, result in results.items():
                bounded[name] = budget_neighborhoods(result, budget, count)
                bounded[name + "_seed_first"] = budget_neighborhoods(result, budget, count, seed_first=True)
            if any(count(context) > budget for context in bounded.values()):
                raise ValueError("A context exceeded the serialized evidence token cap.")
            bounded_by_budget[str(budget)] = {
                name: score_context(record, context, offsets[record["document_id"]], index.documents, encoding)
                for name, context in bounded.items()
            }
        rows.append({
            "case_id": record["id"], "document_id": record["document_id"],
            "raw_hit_30": any(hit.chunk.document_id == record["document_id"] for hit in hits),
            "stages": stages, "contexts": bounded_by_budget,
        })
        if number % 10 == 0 or number == len(cases):
            print(f"{args.domain}: evaluated {number}/{len(cases)}", flush=True)

    summary, comparisons = {}, {}
    for budget in BUDGETS:
        key = str(budget)
        arms = rows[0]["contexts"][key]
        summary[key] = {
            arm: {metric: statistics.fmean(row["contexts"][key][arm][metric] for row in rows) for metric in METRICS}
            for arm in arms
        }
        comparisons[key] = {
            f"{left}_minus_{right}": {
                metric: paired(
                    [row["contexts"][key][left][metric] for row in rows],
                    [row["contexts"][key][right][metric] for row in rows],
                )
                for metric in METRICS
            }
            for left, right in (
                ("target_2", "default"), ("target_2", "target_3"),
                ("target_2_seed_first", "default"), ("target_2_seed_first", "target_3_seed_first"),
                ("target_2_seed_first", "hybrid"),
            )
        }
    report = {
        "domain": args.domain, "data_sha256": digest, "seed": SEED,
        "excluded_report_sha256": {
            str(path): hashlib.sha256(path.read_bytes()).hexdigest() for path in args.exclude_report
        },
        "excluded_documents": len(excluded), "sample_size": len(rows),
        "corpus_documents": len(index.documents), "corpus_chunks": len(index.chunks),
        "evidence_token_caps": BUDGETS,
        "pipeline_configs": {name: asdict(config) for name, config in configs.items()},
        "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "raw_hit_30": statistics.fmean(row["raw_hit_30"] for row in rows),
        "stages": {
            name: {
                stage: statistics.fmean(row["stages"][name][stage] for row in rows)
                for stage in ("candidate_hit", "selected_hit", "selected_count")
            }
            for name in configs
        },
        "summary": summary, "paired_question_bootstrap": comparisons,
        "elapsed_seconds": time.perf_counter() - started,
        "limitations": (
            "Exploratory comparison; one question per source document; labeled source spans may be incomplete. "
            "Finance sources are report pages, support sources are notes, not manuals. "
            "Support evidence is a unique exact-answer occurrence. Equal token caps do not imply equal "
            "actual sizes. No generated answers or numerical accuracy."
        ),
        "per_case": rows,
    }
    args.report.parent.mkdir(parents=True, exist_ok=True)
    save(args.report, report)
    print(json.dumps({"summary": summary, "stages": report["stages"]}, indent=2))


if __name__ == "__main__":
    main()
