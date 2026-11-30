"""Compare prefix and segmented embeddings on artificially lengthened NFCorpus dev queries."""

from __future__ import annotations

import argparse
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import random
import statistics

from evaluation.beir_benchmark import BoundedPlanner, document_metrics, embedding_prefix, index_corpus, load_jsonl, load_qrels
from evaluation.docugami_benchmark import DeterministicPlanner, TokenAwareMiniLM
from isthmus.index import SQLiteIndex
from isthmus.pipeline import Isthmus, PipelineConfig


SEED = 20261201
PREFIX = " ".join(["filler"] * 300)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("data/benchmarks/beir/nfcorpus"))
    parser.add_argument("--database", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--sample-size", type=int, default=50)
    args = parser.parse_args()
    if args.report.exists():
        raise FileExistsError("Use a new report path; this evaluation does not resume.")
    if args.sample_size < 1:
        parser.error("--sample-size must be positive")
    root = args.data_dir
    corpus = load_jsonl(root / "corpus.jsonl")
    queries = load_jsonl(root / "queries.jsonl")
    qrels = load_qrels(root / "qrels" / "dev.tsv")
    if args.sample_size > len(qrels):
        raise ValueError("Not enough development queries")
    ids = random.Random(SEED).sample(sorted(qrels), args.sample_size)
    provider = TokenAwareMiniLM(preferred_providers=["CPUExecutionProvider"])
    configs = {
        "prefix": PipelineConfig(),
        "segment": PipelineConfig(long_query_strategy="segment"),
    }
    rows = []
    with SQLiteIndex(provider, args.database) as index:
        index_corpus(index, corpus, "nfcorpus", provider)
        prefix_pipeline = Isthmus(index, configs["prefix"], query_planner=BoundedPlanner(provider))
        segment_pipeline = Isthmus(index, configs["segment"], query_planner=DeterministicPlanner())
        for number, query_id in enumerate(ids, 1):
            query = queries[query_id]["text"]
            if not isinstance(query, str) or not query.strip():
                raise ValueError(f"Invalid query {query_id}")
            text = f"{PREFIX} {query}"
            prefix, truncated = embedding_prefix(text, provider)
            if not truncated:
                raise ValueError("Synthetic query did not exceed the embedding limit")
            relevant = {f"nfcorpus:{doc}": score for doc, score in qrels[query_id].items()}
            if set(relevant) - set(index.documents):
                raise ValueError(f"Missing qrel document for {query_id}")
            vector = index.embed_query(prefix)
            results = {
                "prefix": prefix_pipeline.query(text, query_vector=vector),
                "segment": segment_pipeline.query(text),
            }
            rows.append({
                "query_id": query_id,
                "input_tokens": provider.count_tokens(text),
                "arms": {
                    name: {
                        "hybrid": document_metrics([hit.chunk.document_id for hit in result.global_hits], relevant, 10),
                        "context": document_metrics([chunk.document_id for chunk in result.context], relevant, 10),
                        "context_words": sum(len(chunk.content.split()) for chunk in result.context),
                    }
                    for name, result in results.items()
                },
            })
            if number % 10 == 0 or number == len(ids):
                print(f"Evaluated {number}/{len(ids)} validation questions", flush=True)
    summary = {}
    rng = random.Random(SEED)
    for stage in ("hybrid", "context"):
        summary[stage] = {}
        for metric in ("hit", "recall", "mrr", "ndcg"):
            values = {
                arm: [row["arms"][arm][stage][metric] for row in rows]
                for arm in configs
            }
            differences = [left - right for left, right in zip(values["segment"], values["prefix"])]
            bootstrap = sorted(statistics.fmean(rng.choices(differences, k=len(rows))) for _ in range(2000))
            summary[stage][metric] = {
                "prefix": statistics.fmean(values["prefix"]),
                "segment": statistics.fmean(values["segment"]),
                "segment_minus_prefix": statistics.fmean(differences),
                "ci95": [bootstrap[49], bootstrap[1949]],
            }
    report = {
        "dataset": "nfcorpus", "split": "dev", "seed": SEED, "sample_size": len(rows),
        "synthetic_query": "300 repetitions of filler followed by the original dev query",
        "limitations": "Artificial tail-signal stress test; document qrels only; not natural long-query performance or answer quality.",
        "embedding_provider": provider.provider_id,
        "pipeline_configs": {name: asdict(config) for name, config in configs.items()},
        "input_sha256": {
            str(path.relative_to(root)): hashlib.sha256(path.read_bytes()).hexdigest()
            for path in (root / "corpus.jsonl", root / "queries.jsonl", root / "qrels" / "dev.tsv")
        },
        "bootstrap_resamples": 2000, "summary": summary, "per_case": rows,
    }
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
