"""Evaluate BEIR document retrieval with the complete Isthmus pipeline."""

from __future__ import annotations

import argparse
import csv
from dataclasses import asdict, replace
import hashlib
import json
import math
from pathlib import Path
import random
import statistics
import time

from evaluation.docugami_benchmark import DeterministicPlanner, TokenAwareMiniLM
from isthmus.embeddings import EmbeddingProvider, count_tokens, embed_many, token_limit
from isthmus.index import SQLiteIndex
from isthmus.ingestion import _split_text
from isthmus.models import Chunk, Document, QueryPlan, Relationship, RelationshipType
from isthmus.pipeline import Isthmus, PipelineConfig


def load_jsonl(path: Path) -> dict[str, dict]:
    records = {}
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            row = json.loads(line)
            identifier = row["_id"]
            if not isinstance(identifier, str) or not identifier or identifier in records:
                raise ValueError(f"Invalid or duplicate ID in {path}: {identifier!r}")
            records[identifier] = row
    return records


def load_qrels(path: Path) -> dict[str, dict[str, int]]:
    qrels: dict[str, dict[str, int]] = {}
    with path.open(encoding="utf-8", newline="") as stream:
        for row in csv.DictReader(stream, delimiter="\t"):
            query_id, document_id = row["query-id"], row["corpus-id"]
            score = int(row["score"])
            if document_id in qrels.setdefault(query_id, {}):
                raise ValueError(f"Duplicate qrel for {query_id!r}, {document_id!r}")
            qrels[query_id][document_id] = score
    return qrels


def document_metrics(ranked: list[str], relevance: dict[str, int], k: int) -> dict[str, float]:
    """Score unique documents using BEIR's graded nDCG and binary recall/MRR."""
    if k < 1:
        raise ValueError("k must be positive")
    positive = {doc: score for doc, score in relevance.items() if score > 0}
    if not positive:
        raise ValueError("At least one positive relevance judgment is required")
    unique = list(dict.fromkeys(ranked))[:k]
    relevant_ranks = [rank for rank, doc in enumerate(unique, 1) if doc in positive]
    dcg = sum(
        positive.get(doc, 0) / math.log2(rank + 1)
        for rank, doc in enumerate(unique, 1)
    )
    ideal = sum(
        score / math.log2(rank + 1)
        for rank, score in enumerate(sorted(positive.values(), reverse=True)[:k], 1)
    )
    return {
        "hit": float(bool(relevant_ranks)),
        "recall": len(relevant_ranks) / len(positive),
        "mrr": 1 / relevant_ranks[0] if relevant_ranks else 0.0,
        "ndcg": dcg / ideal,
    }


def paired_bootstrap(rows: list[dict], samples: int = 2000, seed: int = 4713, cutoff: int = 10) -> dict:
    """Estimate paired differences versus hybrid using question-level resampling."""
    if not rows or samples < 1 or cutoff < 1:
        raise ValueError("Bootstrap requires cases, samples, and a positive cutoff")
    rng = random.Random(seed)
    comparisons = {}
    for arm in ("isthmus_selected", "isthmus_context"):
        comparisons[arm] = {}
        for metric in ("hit", "recall", "mrr", "ndcg"):
            deltas = [
                row["arms"][arm][str(cutoff)][metric] - row["arms"]["hybrid"][str(cutoff)][metric]
                for row in rows
            ]
            estimates = sorted(
                statistics.fmean(rng.choices(deltas, k=len(deltas))) for _ in range(samples)
            )
            comparisons[arm][metric] = {
                "mean_delta": statistics.fmean(deltas),
                "ci95": [estimates[int(0.025 * (samples - 1))], estimates[int(0.975 * (samples - 1))]],
            }
    return {"cutoff": cutoff, "samples": samples, "seed": seed, "vs": "hybrid", "comparisons": comparisons}


def embedding_prefix(text: str, provider: EmbeddingProvider) -> tuple[str, bool]:
    budget = token_limit(provider)
    if budget is None or count_tokens(budget[0], text) <= budget[1]:
        return text, False
    parts = _split_text(text, max(1, len(text.split())), budget)
    if not parts:
        raise ValueError("Cannot embed an empty query")
    return parts[0], True


class BoundedPlanner:
    """Keep lexical requirements intact while bounding extra embedding inputs."""

    def __init__(self, provider: EmbeddingProvider) -> None:
        self.provider = provider
        self.planner = DeterministicPlanner()
        self.truncated_requirements = 0

    def plan(self, query: str) -> QueryPlan:
        plan = self.planner.plan(query)
        requirements = []
        self.truncated_requirements = 0
        for requirement in plan.requirements:
            if requirement.description == plan.original_query:
                requirements.append(requirement)
                continue
            prefix, truncated = embedding_prefix(requirement.description, self.provider)
            self.truncated_requirements += int(truncated)
            requirements.append(replace(requirement, description=prefix))
        return replace(plan, requirements=tuple(requirements))


def index_corpus(index: SQLiteIndex, corpus: dict[str, dict], name: str, provider: TokenAwareMiniLM) -> None:
    """Index the whole dataset, validating existing content and model-specific chunking."""
    expected_ids = {f"{name}:{identifier}" for identifier in corpus}
    if set(index.documents) - expected_ids:
        raise ValueError("Database contains documents outside this dataset")
    pending = []

    def persist() -> None:
        if not pending:
            return
        flattened = [chunk for _, chunks, _ in pending for chunk in chunks]
        embedded = []
        for start in range(0, len(flattened), 64):
            batch = flattened[start:start + 64]
            vectors = embed_many(provider, [chunk.content for chunk in batch])
            embedded.extend(replace(chunk, embedding=vector) for chunk, vector in zip(batch, vectors))
        by_id = {chunk.id: chunk for chunk in embedded}
        for document, chunks, relationships in pending:
            index.add_document(document, tuple(by_id[chunk.id] for chunk in chunks), relationships)
        pending.clear()

    for number, (identifier, record) in enumerate(corpus.items(), 1):
        title, text = record.get("title") or "", record.get("text") or ""
        if not isinstance(title, str) or not isinstance(text, str):
            raise ValueError(f"Invalid content for {identifier}")
        content = "\n".join(part for part in (title.strip(), text.strip()) if part)
        if not content:
            raise ValueError(f"Empty document {identifier}")
        document_id = f"{name}:{identifier}"
        revision = hashlib.sha256(
            json.dumps([content, provider.provider_id, provider.max_input_tokens, 300], ensure_ascii=False).encode("utf-8")
        ).hexdigest()
        if document_id in index.documents:
            if index.documents[document_id].revision_id != revision:
                raise ValueError(f"Existing document {document_id} has a different revision")
            continue
        pieces = _split_text(content, 300, token_limit(provider))
        chunks = tuple(
            Chunk(f"{document_id}:c{i}", document_id, name, part, i, source_location=f"part:{i}")
            for i, part in enumerate(pieces, 1)
        )
        relationships = tuple(
            edge
            for left, right in zip(chunks, chunks[1:])
            for edge in (
                Relationship(left.id, right.id, RelationshipType.NEXT),
                Relationship(right.id, left.id, RelationshipType.PREVIOUS),
            )
        )
        pending.append((Document(document_id, title.strip() or identifier, name, revision), chunks, relationships))
        if len(pending) >= 32:
            persist()
        if number % 500 == 0:
            print(f"{name}: indexed/validated {number}/{len(corpus)}", flush=True)
    persist()
    if set(index.documents) != expected_ids:
        raise ValueError("Indexed documents do not match the dataset")


def evaluate(index: SQLiteIndex, queries: dict[str, dict], qrels: dict[str, dict[str, int]], name: str, limit: int | None = None) -> list[dict]:
    config = PipelineConfig()
    planner = BoundedPlanner(index.embedding_provider)
    pipeline = Isthmus(index, config, query_planner=planner)
    query_ids = sorted(qrels)
    if limit is not None:
        if limit < 1:
            raise ValueError("limit must be positive")
        query_ids = query_ids[:limit]
    rows = []
    for number, query_id in enumerate(query_ids, 1):
        if query_id not in queries:
            raise ValueError(f"Missing query {query_id}")
        text = queries[query_id]["text"]
        if not isinstance(text, str) or not text.strip():
            raise ValueError(f"Invalid query {query_id}")
        expected = {f"{name}:{doc}": score for doc, score in qrels[query_id].items()}
        unknown = set(expected) - set(index.documents)
        if unknown:
            print(f"{name}: query {query_id} has {len(unknown)} qrels for absent documents", flush=True)
        embedded_query, truncated_query = embedding_prefix(text, index.embedding_provider)
        vector = index.embed_query(embedded_query)
        # BEIR excludes identical query/document IDs, especially in ArguAna.
        self_id = f"{name}:{query_id}"
        self_chunks = sum(chunk.document_id == self_id for chunk in index.chunks.values())
        candidate_limit = config.global_top_k + self_chunks
        dense = index.search_by_vector(vector, limit=candidate_limit)
        hybrid = index.search_hybrid(text, limit=candidate_limit, query_vector=vector, dense_hits=dense)
        dense = tuple(
            replace(hit, rank=rank)
            for rank, hit in enumerate(
                (hit for hit in dense if hit.chunk.document_id != self_id), 1
            )
            if rank <= config.global_top_k
        )
        hybrid = tuple(
            replace(
                hit, rank=rank,
                retrieval_score=1.0 - (rank - 1) / max(1, config.global_top_k - 1),
            )
            for rank, hit in enumerate(
                (hit for hit in hybrid if hit.chunk.document_id != self_id), 1
            )
            if rank <= config.global_top_k
        )
        result = pipeline.query(text, query_vector=vector, global_hits=hybrid)
        arms = {
            "dense": [hit.chunk.document_id for hit in dense],
            "hybrid": [hit.chunk.document_id for hit in hybrid],
            "isthmus_selected": list(result.selected_document_ids),
            "isthmus_context": [chunk.document_id for chunk in result.context],
        }
        rows.append({
            "query_id": query_id,
            "absent_qrel_documents": sorted(unknown),
            "embedding_query_truncated": truncated_query,
            "embedding_requirements_truncated": planner.truncated_requirements,
            "relevant_documents": sum(score > 0 for score in expected.values()),
            "context_words": sum(len(chunk.content.split()) for chunk in result.context),
            "arms": {
                arm: {str(k): document_metrics(documents, expected, k) for k in (1, 5, 10, 30)}
                for arm, documents in arms.items()
            },
        })
        if number % 50 == 0 or number == len(query_ids):
            print(f"{name}: evaluated {number}/{len(query_ids)}", flush=True)
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", required=True, choices=("scifact", "nfcorpus", "arguana"))
    parser.add_argument("--data-dir", type=Path, default=Path("data/benchmarks/beir"))
    parser.add_argument("--database", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--question-limit", type=int)
    args = parser.parse_args()
    root = args.data_dir / args.dataset
    corpus = load_jsonl(root / "corpus.jsonl")
    queries = load_jsonl(root / "queries.jsonl")
    qrels = load_qrels(root / "qrels" / "test.tsv")
    provider = TokenAwareMiniLM(preferred_providers=["CPUExecutionProvider"])
    started = time.perf_counter()
    with SQLiteIndex(provider, args.database) as index:
        index_corpus(index, corpus, args.dataset, provider)
        rows = evaluate(index, queries, qrels, args.dataset, args.question_limit)
        summary = {
            arm: {
                str(k): {
                    metric: statistics.mean(row["arms"][arm][str(k)][metric] for row in rows)
                    for metric in ("hit", "recall", "mrr", "ndcg")
                }
                for k in (1, 5, 10, 30)
            }
            for arm in ("dense", "hybrid", "isthmus_selected", "isthmus_context")
        }
        report = {
            "dataset": args.dataset, "split": "test", "corpus_documents": len(corpus),
            "index_chunks": len(index.chunks), "queries_evaluated": len(rows),
            "question_limit": args.question_limit, "embedding_provider": provider.provider_id,
            "pipeline_config": asdict(PipelineConfig()), "execution_providers": provider.model.model.get_providers(),
            "identical_query_document_id_excluded": True, "judgment_scope": "BEIR document qrels; unjudged treated as nonrelevant",
            "absent_qrel_references": sum(len(row["absent_qrel_documents"]) for row in rows),
            "queries_with_absent_qrels": sum(bool(row["absent_qrel_documents"]) for row in rows),
            "long_query_handling": "Embed a token-bounded prefix; full query is retained for lexical search and planning terms; additional requirement embeddings use bounded prefixes",
            "embedding_queries_truncated": sum(row["embedding_query_truncated"] for row in rows),
            "embedding_requirements_truncated": sum(row["embedding_requirements_truncated"] for row in rows),
            "input_sha256": {
                str(path.relative_to(root)): hashlib.sha256(path.read_bytes()).hexdigest()
                for path in (root / "corpus.jsonl", root / "queries.jsonl", root / "qrels" / "test.tsv")
            },
            "ranking_scope": "Deduplicated documents from at most global_top_k retrieved chunks; selected/context rankings are pipeline order",
            "elapsed_seconds": time.perf_counter() - started, "summary": summary,
            "paired_bootstrap_at_10": paired_bootstrap(rows), "per_case": rows,
        }
    args.report.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.report.with_suffix(args.report.suffix + ".tmp")
    temporary.write_text(json.dumps(report, indent=2), encoding="utf-8")
    temporary.replace(args.report)
    print(json.dumps({"dataset": args.dataset, "queries": len(rows), "summary": summary}, indent=2))


if __name__ == "__main__":
    main()
