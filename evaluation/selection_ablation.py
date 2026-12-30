"""Compare retrieval and document selection on finance and support corpora."""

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
from evaluation.docugami_comparators import CrossEncoder, MODEL_REPOSITORY, MODEL_REVISION
from evaluation.evidence_discovery import build_index, score_context
from evaluation.evidence_domains import DATASETS, EXPECTED_SHA256, finance_records, technical_records
from evaluation.finqa_dev_discovery import DATA_SHA256, SEED, choose_cases
from evaluation.qasper_controlled_qa import evidence_tokens
from isthmus.context import budget_neighborhoods
from isthmus.pipeline import Isthmus, PipelineConfig


BUDGETS = (1024, 2048)
METRICS = ("document_hit", "span_recall", "all_spans", "evidence_tokens")


def cross_encoder_hits(hits, ordered_chunks):
    """Translate a permutation of hits to the hybrid rank-score convention."""
    by_id = {hit.chunk.id: hit for hit in hits}
    ids = [chunk.id for chunk in ordered_chunks]
    if len(by_id) != len(hits) or len(ids) != len(hits) or set(ids) != set(by_id):
        raise ValueError("Cross-encoder output must be a permutation of the hybrid hits.")
    denominator = max(1, len(ids) - 1)
    return tuple(
        replace(by_id[chunk_id], rank=rank, retrieval_score=1 - (rank - 1) / denominator)
        for rank, chunk_id in enumerate(ids, 1)
    )


def technical_corpus(path):
    """Include every source note, even when it has no eligible labeled question."""
    rows = json.loads(path.read_text(encoding="utf-8"))
    return [
        {"document_id": context["filename"], "text": context["text"]}
        for row in rows for context in row["contexts"]
    ]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--domain", choices=("finance", "technical"), required=True)
    parser.add_argument("--sample-size", type=int, default=50)
    parser.add_argument("--report", type=Path, required=True)
    args = parser.parse_args()
    if args.sample_size < 1:
        parser.error("--sample-size must be positive")
    if args.report.exists():
        raise FileExistsError("Use a new report path.")
    if args.domain == "finance":
        path, digest, loader = Path("data/benchmarks/finqa/dev.json"), DATA_SHA256, finance_records
    else:
        path, digest, loader = DATASETS["technical"], EXPECTED_SHA256["technical"], technical_records
    if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
        raise ValueError("Unexpected dataset hash.")

    started = time.perf_counter()
    records = loader(path)
    corpus = records if args.domain == "finance" else technical_corpus(path)
    provider = TokenAwareMiniLM(preferred_providers=["CPUExecutionProvider"])
    cases = choose_cases(records, provider.count_tokens, args.sample_size)
    index, offsets = build_index(corpus, provider)
    ranker = CrossEncoder()
    encoding = tiktoken.encoding_for_model(MODEL)
    count = lambda chunks: evidence_tokens(chunks, index.documents, encoding)
    default = PipelineConfig()
    configs = {
        "default": default,
        "rank": replace(default, document_selection_policy="retrieval_rank"),
        "evidence": replace(default, document_selection_policy="retrieval_evidence"),
        "cross_evidence": replace(default, document_selection_policy="retrieval_evidence"),
    }
    pipeline = Isthmus(index, default, query_planner=DeterministicPlanner())
    rows = []
    for number, record in enumerate(cases, 1):
        query = record["query"]
        start = time.perf_counter()
        vector = index.embed_query(query)
        hits = index.search_hybrid(query, limit=default.global_top_k, query_vector=vector)
        hybrid_ms = (time.perf_counter() - start) * 1000
        start = time.perf_counter()
        ranked_chunks = ranker.rerank(query, [hit.chunk for hit in hits], limit=len(hits))
        cross_ms = (time.perf_counter() - start) * 1000
        cross_hits = cross_encoder_hits(hits, ranked_chunks)
        results, stages, pipeline_ms = {}, {}, {}
        for name, config in configs.items():
            pipeline.config = config
            start = time.perf_counter()
            result = pipeline.query(
                query, query_vector=vector,
                global_hits=cross_hits if name == "cross_evidence" else hits,
            )
            pipeline_ms[name] = (time.perf_counter() - start) * 1000
            results[name] = result
            stages[name] = {
                "candidate_hit": record["document_id"] in result.candidate_document_ids,
                "selected_hit": record["document_id"] in result.selected_document_ids,
                "candidate_documents": list(result.candidate_document_ids),
                "selected_documents": list(result.selected_document_ids),
            }
        base = results["default"]
        contexts = {}
        for budget in BUDGETS:
            bounded = {
                "hybrid": budget_neighborhoods(
                    replace(base, context=tuple(hit.chunk for hit in hits), global_hits=hits), budget, count,
                ),
                "cross": budget_neighborhoods(
                    replace(base, context=ranked_chunks, global_hits=cross_hits), budget, count,
                ),
            }
            for name, result in results.items():
                bounded[name] = budget_neighborhoods(result, budget, count)
                bounded[name + "_seed_first"] = budget_neighborhoods(result, budget, count, seed_first=True)
            if any(count(context) > budget for context in bounded.values()):
                raise ValueError("A context exceeded the serialized evidence token cap.")
            contexts[str(budget)] = {
                name: score_context(record, context, offsets[record["document_id"]], index.documents, encoding)
                for name, context in bounded.items()
            }
        rows.append({
            "case_id": record["id"], "document_id": record["document_id"],
            "hybrid_hit_30": any(hit.chunk.document_id == record["document_id"] for hit in hits),
            "hybrid_top_document": hits[0].chunk.document_id if hits else None,
            "cross_top_document": cross_hits[0].chunk.document_id if cross_hits else None,
            "stages": stages, "contexts": contexts,
            "latency_ms": {"hybrid": hybrid_ms, "cross_rerank": cross_ms, "pipeline": pipeline_ms},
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
                for metric in ("document_hit", "span_recall")
            }
            for left, right in (
                ("rank", "default"), ("evidence", "default"),
                ("cross_evidence", "evidence"), ("cross", "hybrid"),
                ("cross_evidence_seed_first", "evidence_seed_first"),
            )
        }
    report = {
        "domain": args.domain, "data_sha256": digest, "seed": SEED,
        "sample_size": len(rows), "corpus_documents": len(index.documents),
        "corpus_chunks": len(index.chunks), "evidence_token_caps": BUDGETS,
        "model": MODEL_REPOSITORY, "model_revision": MODEL_REVISION,
        "pipeline_configs": {name: asdict(config) for name, config in configs.items()},
        "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "raw_hit_30": statistics.fmean(row["hybrid_hit_30"] for row in rows),
        "top_document_hit": {
            arm: statistics.fmean(row[f"{arm}_top_document"] == row["document_id"] for row in rows)
            for arm in ("hybrid", "cross")
        },
        "stages": {
            name: {
                stage: statistics.fmean(row["stages"][name][stage] for row in rows)
                for stage in ("candidate_hit", "selected_hit")
            }
            for name in configs
        },
        "summary": summary, "paired_question_bootstrap": comparisons,
        "latency_ms": {
            "hybrid_mean": statistics.fmean(row["latency_ms"]["hybrid"] for row in rows),
            "cross_rerank_mean": statistics.fmean(row["latency_ms"]["cross_rerank"] for row in rows),
            "pipeline_mean": {
                name: statistics.fmean(row["latency_ms"]["pipeline"][name] for row in rows)
                for name in configs
            },
        },
        "elapsed_seconds": time.perf_counter() - started,
        "limitations": (
            "Exploratory sample; one question per source document; gold labels may be incomplete. "
            "Finance documents are report pages, support documents are notes, not manuals. "
            "Support evidence is a unique exact-answer occurrence. Cross-encoder reranks only "
            "the hybrid top 30; rank-normalized scores are not calibrated relevance probabilities. "
            "Equal token caps do not imply equal actual sizes. No generated answers."
        ),
        "per_case": rows,
    }
    args.report.parent.mkdir(parents=True, exist_ok=True)
    save(args.report, report)
    print(json.dumps({"summary": summary, "stages": report["stages"], "latency_ms": report["latency_ms"]}, indent=2))


if __name__ == "__main__":
    main()
