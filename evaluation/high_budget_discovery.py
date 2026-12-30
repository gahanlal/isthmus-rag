"""Compare higher-budget document discovery with whole-document baselines."""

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
from evaluation.qasper_controlled_qa import clip_context, evidence_tokens
from evaluation.selection_ablation import technical_corpus
from isthmus.context import budget_neighborhoods
from isthmus.evaluation.baselines import _fixed_window
from isthmus.pipeline import Isthmus, PipelineConfig


BUDGETS = (2048, 4096, 8192)
METRICS = ("document_hit", "span_recall", "all_spans", "evidence_tokens")


def report_cases(records, prior, expected_digest):
    """Reconstruct the exact previously evaluated question and document sample."""
    if prior["data_sha256"] != expected_digest:
        raise ValueError("Earlier report uses different source data.")
    by_id = {record["id"]: record for record in records}
    if len(by_id) != len(records):
        raise ValueError("Dataset contains duplicate question IDs.")
    cases = []
    seen = set()
    for row in prior["per_case"]:
        record = by_id[row["case_id"]]
        if record["document_id"] != row["document_id"] or record["document_id"] in seen:
            raise ValueError("Earlier report has invalid or duplicate source documents.")
        cases.append(record)
        seen.add(record["document_id"])
    if not cases or len(cases) != prior["sample_size"]:
        raise ValueError("Earlier report has an incomplete sample.")
    return cases


def ranked_document_prefixes(index, hits, limit):
    """Return all chunks from the first distinct hybrid-hit documents in rank order."""
    document_ids = list(dict.fromkeys(hit.chunk.document_id for hit in hits))[:limit]
    return tuple(
        chunk
        for document_id in document_ids
        for chunk in sorted(
            (chunk for chunk in index.chunks.values() if chunk.document_id == document_id),
            key=lambda chunk: chunk.sequence_number,
        )
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--domain", choices=("finance", "technical"), required=True)
    parser.add_argument("--cases-from", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    args = parser.parse_args()
    if args.report.exists():
        raise FileExistsError("Use a new report path.")
    dataset_key = "finance" if args.domain == "finance" else "technical"
    path = DATASETS[dataset_key]
    digest = EXPECTED_SHA256[dataset_key]
    if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
        raise ValueError("Unexpected dataset hash.")
    prior = json.loads(args.cases_from.read_text(encoding="utf-8"))
    expected_domain = "finance-test" if args.domain == "finance" else "technical"
    if prior["domain"] != expected_domain:
        raise ValueError("Earlier report uses a different domain.")

    started = time.perf_counter()
    records = finance_records(path) if args.domain == "finance" else technical_records(path)
    cases = report_cases(records, prior, digest)
    corpus = records if args.domain == "finance" else technical_corpus(path)
    provider = TokenAwareMiniLM(preferred_providers=["CPUExecutionProvider"])
    index, offsets = build_index(corpus, provider)
    encoding = tiktoken.encoding_for_model(MODEL)
    count = lambda chunks: evidence_tokens(chunks, index.documents, encoding)
    default = PipelineConfig()
    target_3 = replace(default, document_selection_policy="retrieval_evidence")
    expanded = replace(
        target_3, global_token_budget=10000,
        traversal=replace(
            default.traversal, max_nodes=80, max_tokens_per_document=3200,
            follow_qualifiers_without_intent=True,
        ),
    )
    configs = {"default": default, "target_3": target_3, "expanded_target_3": expanded}
    pipelines = {
        name: Isthmus(index, config, query_planner=DeterministicPlanner())
        for name, config in configs.items()
    }
    rows = []
    for number, record in enumerate(cases, 1):
        start = time.perf_counter()
        vector = index.embed_query(record["query"])
        hits = index.search_hybrid(record["query"], limit=default.global_top_k, query_vector=vector)
        shared_ms = (time.perf_counter() - start) * 1000
        results, pipeline_ms = {}, {}
        for name, pipeline in pipelines.items():
            start = time.perf_counter()
            results[name] = pipeline.query(record["query"], query_vector=vector, global_hits=hits)
            pipeline_ms[name] = (time.perf_counter() - start) * 1000
        base = results["default"]
        baselines = {
            "hybrid": tuple(hit.chunk for hit in hits),
            "window": _fixed_window(index, hits),
        }
        documents = {
            "top_document": ranked_document_prefixes(index, hits, 1),
            "top_three_documents": ranked_document_prefixes(index, hits, 3),
        }
        by_budget = {}
        for budget in BUDGETS:
            bounded = {
                name: budget_neighborhoods(replace(base, context=chunks, global_hits=hits), budget, count)
                for name, chunks in baselines.items()
            }
            bounded.update({
                name: clip_context(chunks, index.documents, encoding, budget)
                for name, chunks in documents.items()
            })
            bounded.update({
                name: budget_neighborhoods(result, budget, count, seed_first=name != "default")
                for name, result in results.items()
            })
            if any(count(context) > budget for context in bounded.values()):
                raise ValueError("A context exceeded the serialized evidence token cap.")
            by_budget[str(budget)] = {
                name: score_context(record, context, offsets[record["document_id"]], index.documents, encoding)
                for name, context in bounded.items()
            }
        rows.append({
            "case_id": record["id"], "document_id": record["document_id"],
            "raw_hit_30": any(hit.chunk.document_id == record["document_id"] for hit in hits),
            "stages": {
                name: {
                    "candidate_hit": record["document_id"] in result.candidate_document_ids,
                    "selected_hit": record["document_id"] in result.selected_document_ids,
                    "selected_count": len(result.selected_document_ids),
                }
                for name, result in results.items()
            },
            "contexts": by_budget,
            "latency_ms": {"shared": shared_ms, "pipeline": pipeline_ms},
        })
        if number % 10 == 0 or number == len(cases):
            print(f"{args.domain}: evaluated {number}/{len(cases)}", flush=True)

    summary, comparisons = {}, {}
    for budget in BUDGETS:
        key = str(budget)
        summary[key] = {
            arm: {metric: statistics.fmean(row["contexts"][key][arm][metric] for row in rows) for metric in METRICS}
            for arm in rows[0]["contexts"][key]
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
                ("target_3", "hybrid"), ("target_3", "window"),
                ("target_3", "top_document"), ("target_3", "top_three_documents"),
                ("expanded_target_3", "target_3"),
                ("expanded_target_3", "top_three_documents"),
            )
        }
    report = {
        "domain": args.domain, "data_sha256": digest,
        "prior_report_sha256": hashlib.sha256(args.cases_from.read_bytes()).hexdigest(),
        "sample_size": len(rows), "corpus_documents": len(index.documents),
        "corpus_chunks": len(index.chunks), "evidence_token_caps": BUDGETS,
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
        "latency_ms": {
            "shared_mean": statistics.fmean(row["latency_ms"]["shared"] for row in rows),
            "pipeline_mean": {
                name: statistics.fmean(row["latency_ms"]["pipeline"][name] for row in rows)
                for name in configs
            },
        },
        "elapsed_seconds": time.perf_counter() - started,
        "limitations": (
            "Reused exploratory questions; source pages or notes rather than full reports or manuals. "
            "Only designated source and gold spans are labeled; support uses exact-answer inclusion. "
            "Top-document baselines concatenate full documents in first-hit rank order and clip to cap. "
            "Equal caps do not imply equal actual token counts; no answer or citation quality is assessed. "
            "Expanded settings change several graph and budget parameters together."
        ),
        "per_case": rows,
    }
    args.report.parent.mkdir(parents=True, exist_ok=True)
    save(args.report, report)
    print(json.dumps({"summary": summary, "stages": report["stages"], "latency_ms": report["latency_ms"]}, indent=2))


if __name__ == "__main__":
    main()
