"""Evaluate open-corpus document discovery on existing labeled use-case data."""

from __future__ import annotations

import argparse
from dataclasses import asdict, replace
import hashlib
import json
from pathlib import Path
import statistics

import tiktoken

from evaluation.contract_context_analysis import paired
from evaluation.contract_context_benchmark import MODEL, build_chunks, evidence_coverage
from evaluation.contract_context_improved import annotation_overlap
from evaluation.crag_answer_qa import save
from evaluation.docugami_benchmark import DeterministicPlanner, TokenAwareMiniLM
from evaluation.evidence_domains import (
    DATASETS, EXPECTED_SHA256, finance_records, medical_records, privacy_records,
    regulatory_records, sample_records, technical_records,
)
from evaluation.qasper_controlled_qa import clip_context, evidence_tokens
from isthmus.context import budget_neighborhoods
from isthmus.evaluation.baselines import _fixed_window
from isthmus.index import InMemoryIndex
from isthmus.ingestion import _qualifies_relationships
from isthmus.models import Document, Relationship, RelationshipType
from isthmus.pipeline import Isthmus, PipelineConfig


BUDGETS = (1024, 2048, 4096)
METRICS = ("document_hit", "span_recall", "all_spans", "evidence_tokens", "unannotated_word_fraction")
LOADERS = {
    "privacy": privacy_records, "finance": finance_records, "technical": technical_records,
    "regulatory": regulatory_records, "medical": medical_records,
}


def build_index(records, provider):
    """Build one corpus from the sampled source documents, without gold labels."""
    documents = {}
    for record in records:
        previous = documents.setdefault(record["document_id"], record["text"])
        if previous != record["text"]:
            raise ValueError(f"Different source texts share document ID {record['document_id']!r}.")
    index = InMemoryIndex(provider)
    offsets_by_document = {}
    for number, (document_id, text) in enumerate(documents.items(), 1):
        chunks, offsets = build_chunks(text, document_id, provider.count_tokens)
        chunks = tuple(replace(chunk, sector_id="evidence") for chunk in chunks)
        edges = []
        for left, right in zip(chunks, chunks[1:]):
            edges.extend((
                Relationship(left.id, right.id, RelationshipType.NEXT),
                Relationship(right.id, left.id, RelationshipType.PREVIOUS),
            ))
        edges.extend(_qualifies_relationships(list(chunks)))
        index.add_document(Document(document_id, document_id, "evidence"), chunks, edges)
        offsets_by_document[document_id] = offsets
        if number % 20 == 0 or number == len(documents):
            print(f"Indexed {number}/{len(documents)} sampled documents", flush=True)
    return index, offsets_by_document


def score_context(record, context, offsets, documents, encoding):
    """Score only gold-document spans, counting other documents as unannotated."""
    gold_chunks = tuple(chunk for chunk in context if chunk.document_id == record["document_id"])
    span_ids = list(range(len(record["spans"])))
    coverage = evidence_coverage(record["text"], record["spans"], span_ids, gold_chunks, offsets)
    overlap = annotation_overlap(record["text"], record["spans"], span_ids, gold_chunks, offsets)
    words = sum(len(chunk.content.split()) for chunk in context)
    return {
        "document_hit": float(bool(gold_chunks)),
        "span_recall": coverage["span_recall"],
        "all_spans": float(coverage["all_annotated_spans_recovered"]),
        "evidence_tokens": evidence_tokens(context, documents, encoding),
        "unannotated_word_fraction": (
            1.0 - overlap["annotated_overlap_words"] / words if words else None
        ),
    }


def mean_present(values):
    present = [value for value in values if value is not None]
    return statistics.fmean(present) if present else None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--domain", choices=LOADERS, required=True)
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--corpus-size", type=int)
    parser.add_argument("--case-limit", type=int)
    args = parser.parse_args()
    if args.report.exists():
        raise FileExistsError("Use a new report path.")
    if any(value is not None and value < 1 for value in (args.corpus_size, args.case_limit)):
        parser.error("Corpus size and case limit must be positive.")
    path = DATASETS[args.domain]
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    if digest != EXPECTED_SHA256[args.domain]:
        raise ValueError("Unexpected dataset hash.")
    provider = TokenAwareMiniLM(preferred_providers=["CPUExecutionProvider"])
    sample = sample_records(LOADERS[args.domain](path), args.domain, provider.count_tokens)
    corpus = sample[:args.corpus_size]
    cases = corpus[:args.case_limit]
    default = PipelineConfig()
    configs = {
        "isthmus": default,
        "diverse": replace(default, document_diversity=True),
        "reranked": replace(default, document_selection_policy="retrieval_evidence"),
        "combined": replace(default, document_diversity=True, document_selection_policy="retrieval_evidence"),
    }
    config = json.loads(json.dumps({
        "domain": args.domain, "data_sha256": digest,
        "sample_seed": 20261207, "corpus_case_ids": [r["id"] for r in corpus],
        "case_ids": [r["id"] for r in cases], "budgets": BUDGETS,
        "pipeline_configs": {name: asdict(value) for name, value in configs.items()},
        "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
    }))
    rows = []
    if args.checkpoint and args.checkpoint.exists():
        saved = json.loads(args.checkpoint.read_text(encoding="utf-8"))
        if saved["config"] != config:
            raise ValueError("Checkpoint does not match the evaluation configuration.")
        rows = saved["rows"]
        if [row["case_id"] for row in rows] != config["case_ids"][:len(rows)]:
            raise ValueError("Checkpoint cases do not match the sample.")
    index, offsets = build_index(corpus, provider)
    encoding = tiktoken.encoding_for_model(MODEL)
    count = lambda chunks: evidence_tokens(chunks, index.documents, encoding)
    pipeline = Isthmus(index, default, query_planner=DeterministicPlanner())
    for number, record in enumerate(cases[len(rows):], len(rows) + 1):
        vector = index.embed_query(record["query"])
        standard = index.search_hybrid(record["query"], limit=30, query_vector=vector)
        overfetch = index.search_hybrid(record["query"], limit=90, query_vector=vector)
        results = {}
        stages = {}
        for name, settings in configs.items():
            pipeline.config = settings
            result = pipeline.query(
                record["query"], query_vector=vector,
                global_hits=overfetch if settings.document_diversity else standard,
            )
            results[name] = result
            stages[name] = {
                "candidate_hit": record["document_id"] in result.candidate_document_ids,
                "selected_hit": record["document_id"] in result.selected_document_ids,
                "diversified_hit": any(h.chunk.document_id == record["document_id"] for h in result.global_hits),
            }
        base = results["isthmus"]
        hybrid = replace(base, context=tuple(hit.chunk for hit in standard), global_hits=standard)
        window = replace(base, context=_fixed_window(index, standard), global_hits=standard)
        prefix = tuple(sorted(
            (chunk for chunk in index.chunks.values()
             if standard and chunk.document_id == standard[0].chunk.document_id),
            key=lambda chunk: chunk.sequence_number,
        ))
        bounded = {}
        for budget in BUDGETS:
            contexts = {
                "hybrid": budget_neighborhoods(hybrid, budget, count),
                "window": budget_neighborhoods(window, budget, count),
                "prefix": clip_context(prefix, index.documents, encoding, budget),
                **{name: budget_neighborhoods(result, budget, count) for name, result in results.items()},
                "combined_seed_first": budget_neighborhoods(results["combined"], budget, count, seed_first=True),
            }
            if any(count(context) > budget for context in contexts.values()):
                raise ValueError("A context exceeded its serialized evidence token cap.")
            bounded[str(budget)] = {
                name: score_context(record, context, offsets[record["document_id"]], index.documents, encoding)
                for name, context in contexts.items()
            }
        rows.append({
            "case_id": record["id"], "document_id": record["document_id"],
            "raw_hit_30": any(hit.chunk.document_id == record["document_id"] for hit in standard),
            "raw_hit_90": any(hit.chunk.document_id == record["document_id"] for hit in overfetch),
            "stages": stages, "budgets": bounded,
        })
        if args.checkpoint:
            save(args.checkpoint, {"config": config, "rows": rows})
        if number % 10 == 0 or number == len(cases):
            print(f"{args.domain}: evaluated {number}/{len(cases)}; no API calls", flush=True)

    summary, comparisons = {}, {}
    for budget in BUDGETS:
        key = str(budget)
        arms = rows[0]["budgets"][key]
        summary[key] = {
            arm: {
                metric: mean_present(row["budgets"][key][arm][metric] for row in rows)
                for metric in METRICS
            }
            for arm in arms
        }
        comparisons[key] = {}
        for left, right in (
            ("diverse", "isthmus"), ("reranked", "isthmus"),
            ("combined", "isthmus"), ("combined_seed_first", "combined"),
            ("combined_seed_first", "hybrid"), ("combined_seed_first", "window"),
            ("combined_seed_first", "prefix"),
        ):
            comparisons[key][f"{left}_minus_{right}"] = {}
            for metric in METRICS:
                pairs = [(row["budgets"][key][left][metric], row["budgets"][key][right][metric]) for row in rows]
                valid = [(a, b) for a, b in pairs if a is not None and b is not None]
                comparisons[key][f"{left}_minus_{right}"][metric] = (
                    paired([a for a, _ in valid], [b for _, b in valid]) if valid else None
                )
    report = {
        "config": config,
        "corpus_documents": len(index.documents), "corpus_chunks": len(index.chunks),
        "api_calls": 0,
        "limitations": (
            "Exploratory previously used sample; corpus consists of sampled gold documents, "
            "not the full source collection. Only the designated document is labeled. "
            "Unannotated words can be useful; FAQ documents include the question. "
            "Confidence intervals resample questions, not documents."
        ),
        "raw_document_hit": {
            str(k): statistics.fmean(row[f"raw_hit_{k}"] for row in rows) for k in (30, 90)
        },
        "stages": {
            arm: {
                stage: statistics.fmean(row["stages"][arm][stage] for row in rows)
                for stage in ("diversified_hit", "candidate_hit", "selected_hit")
            }
            for arm in configs
        },
        "summary": summary, "paired_bootstrap": comparisons, "per_case": rows,
    }
    save(args.report, report)
    print(json.dumps({"domain": args.domain, "documents": len(index.documents),
                      "summary": summary, "stages": report["stages"]}, indent=2))


if __name__ == "__main__":
    main()
