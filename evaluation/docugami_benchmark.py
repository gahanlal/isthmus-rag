"""Reproduce the document-level Docugami retrieval comparison locally."""

from __future__ import annotations

import argparse
import csv
from dataclasses import replace
import fnmatch
import hashlib
import json
import statistics
import time
from pathlib import Path

from openai import OpenAIError
from pypdf.errors import PyPdfError
from tokenizers import Tokenizer

from isthmus.embeddings import OpenAIEmbeddingProvider
from isthmus.evaluation.baselines import run_baselines
from isthmus.index import SQLiteIndex
from isthmus.ingestion import NoExtractableTextError, parse_pdf
from isthmus.pipeline import Isthmus, PipelineConfig
from isthmus.query import sector_selector_from_environment, understand_query
from isthmus.selection import SectorSelector


SECTORS = (
    "sec-10-q",
    "ntsb-aviation-incident-accident-reports",
    "nih-clinical-trial-protocols",
    "us-fed-agency-reports",
)


class LocalMiniLM:
    provider_id = "chromadb-onnx-all-MiniLM-L6-v2:384"

    def __init__(self, preferred_providers: list[str] | None = None) -> None:
        """Initialize the local ONNX MiniLM embedding function."""
        from chromadb.utils.embedding_functions.onnx_mini_lm_l6_v2 import ONNXMiniLM_L6_V2

        self.model = ONNXMiniLM_L6_V2(preferred_providers=preferred_providers)

    def embed_many(self, texts: list[str]) -> tuple[tuple[float, ...], ...]:
        """Embed a batch of texts with MiniLM and return numeric tuples."""
        if not texts:
            return ()
        return tuple(tuple(float(value) for value in vector) for vector in self.model(texts))

    def embed(self, text: str) -> tuple[float, ...]:
        """Embed one text using the local batch method."""
        return self.embed_many([text])[0]


class TokenAwareMiniLM(LocalMiniLM):
    provider_id = "chromadb-onnx-all-MiniLM-L6-v2:384:token-aware-v1"
    max_input_tokens = 256

    def __init__(self, preferred_providers: list[str] | None = None) -> None:
        """Initialize MiniLM and load its tokenizer without truncation or padding."""
        super().__init__(preferred_providers)
        tokenizer_path = self.model.DOWNLOAD_PATH / self.model.EXTRACTED_FOLDER_NAME / "tokenizer.json"
        if not tokenizer_path.is_file():
            self.model(["Initialize tokenizer"])
        self.tokenizer = Tokenizer.from_file(str(tokenizer_path))
        self.tokenizer.no_truncation()
        self.tokenizer.no_padding()

    def count_tokens(self, text: str) -> int:
        """Return the number of tokenizer IDs produced for a text."""
        return len(self.tokenizer.encode(text).ids)


class TokenAwareOpenAIEmbeddingProvider(OpenAIEmbeddingProvider):
    """Use OpenAI embeddings with token-aware chunking for RepLiQA evaluation."""

    max_input_tokens = 256

    def __init__(self, model: str, api_key: str | None = None) -> None:
        """Initialize OpenAI embeddings and the matching cl100k tokenizer."""
        super().__init__(model=model, api_key=api_key)
        import tiktoken

        self.tokenizer = tiktoken.get_encoding("cl100k_base")
        self.provider_id = f"{self.provider_id}:chunk-256-cl100k"

    def count_tokens(self, text: str) -> int:
        """Count input tokens with the OpenAI embedding tokenizer."""
        return len(self.tokenizer.encode(text))


class TransformersMiniLM:
    """Run a local MiniLM transformer with sentence-transformers mean pooling."""

    max_input_tokens = 256

    def __init__(
        self,
        model_name: str = "sentence-transformers/all-MiniLM-L6-v2",
    ) -> None:
        """Load a Hugging Face tokenizer and model on CPU."""
        import torch
        from transformers import AutoModel, AutoTokenizer

        self.model_name = model_name
        self.provider_id = f"transformers:{model_name}:mean-pool-l2:256"
        self.torch = torch
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModel.from_pretrained(model_name)
        self.model.to("cpu")
        self.model.eval()

    def count_tokens(self, text: str) -> int:
        """Count model tokens including special tokens."""
        return len(self.tokenizer.encode(text, add_special_tokens=True))

    def embed(self, text: str) -> tuple[float, ...]:
        """Embed one text using the local batch implementation."""
        return self.embed_many([text])[0]

    def embed_many(self, texts: list[str]) -> tuple[tuple[float, ...], ...]:
        """Mean-pool token vectors and L2-normalize each sentence embedding."""
        if not texts:
            return ()
        inputs = self.tokenizer(
            texts,
            padding=True,
            truncation=True,
            max_length=self.max_input_tokens,
            return_tensors="pt",
        )
        with self.torch.inference_mode():
            token_vectors = self.model(**inputs).last_hidden_state
            mask = inputs["attention_mask"].unsqueeze(-1).to(token_vectors.dtype)
            pooled = (token_vectors * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1)
            normalized = self.torch.nn.functional.normalize(pooled, p=2, dim=1)
        return tuple(
            tuple(float(value) for value in vector)
            for vector in normalized.tolist()
        )


class DeterministicPlanner:
    def plan(self, query: str):
        """Build a deterministic query plan for the supplied question."""
        return understand_query(query)


class MeasuredSectorSelector:
    def __init__(self, selector: SectorSelector) -> None:
        """Wrap a sector selector and initialize request and failure counters."""
        self.selector = selector
        self.requests = 0
        self.failures = 0

    def select(
        self,
        query: str,
        scores: dict[str, float],
        heuristic_sectors: tuple[str, ...],
    ) -> tuple[str, ...]:
        """Count selector requests and failures while forwarding the selection."""
        if not scores:
            return ()
        self.requests += 1
        try:
            return self.selector.select(query, scores, heuristic_sectors)
        except (OpenAIError, ValueError):
            self.failures += 1
            raise


def budget_chunks(chunks, budget):
    """Keep whole chunks in order while their token counts fit the budget."""
    selected = []
    used = 0
    for chunk in chunks:
        if used + chunk.token_count <= budget:
            selected.append(chunk)
            used += chunk.token_count
    return tuple(selected)


def budget_chunks_exact_words(chunks, budget):
    """Truncate chunks to fit an exact whitespace-word budget."""
    if budget < 0:
        raise ValueError("Word budget must not be negative.")
    selected = []
    used = 0
    for chunk in chunks:
        remaining = budget - used
        if remaining <= 0:
            break
        words = chunk.content.split()
        if not words:
            continue
        if len(words) <= remaining:
            selected.append(replace(chunk, token_count=len(words)))
            used += len(words)
            continue
        content = " ".join(words[:remaining])
        selected.append(replace(chunk, content=content, token_count=remaining))
        break
    return tuple(selected)


def match_context_words(first, second, budget):
    """Size-match two contexts to the same whitespace-word count."""
    matched = match_context_words_many(
        {"first": first, "second": second},
        budget,
    )
    return matched["first"], matched["second"]


def match_context_words_many(contexts, budget):
    """Truncate multiple contexts to the largest common word count within budget."""
    if not contexts:
        raise ValueError("At least one context is required for size matching.")
    bounded = {
        name: budget_chunks_exact_words(chunks, budget)
        for name, chunks in contexts.items()
    }
    target = min(sum(chunk.token_count for chunk in chunks) for chunks in bounded.values())
    while target >= 0:
        matched = {
            name: budget_chunks_exact_words(chunks, target)
            for name, chunks in bounded.items()
        }
        counts = {
            name: sum(chunk.token_count for chunk in chunks)
            for name, chunks in matched.items()
        }
        if len(set(counts.values())) == 1:
            return matched
        next_target = min(counts.values())
        target = next_target if next_target < target else target - 1
    raise ValueError("Could not produce exactly size-matched contexts.")


def document_metrics(expected, actual):
    """Calculate document precision, recall, F1, any-hit, and all-source metrics."""
    expected, actual = set(expected), set(actual)
    if not expected:
        raise ValueError("Source pattern matched no documents.")
    overlap = len(expected & actual)
    precision = overlap / len(actual) if actual else 0.0
    recall = overlap / len(expected)
    return {
        "precision": precision,
        "recall": recall,
        "f1": 2 * precision * recall / (precision + recall) if precision + recall else 0.0,
        "any_hit": float(overlap > 0),
        "all_sources": float(overlap == len(expected)),
    }


def main() -> None:
    """Index the Docugami corpus, run retrieval baselines, and write benchmark results."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--database", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--comparators", action="store_true", help="Include hybrid, cross-encoder and page-merge baselines.")
    parser.add_argument("--legacy-chunking", action="store_true", help="Use the original word-only benchmark chunking.")
    parser.add_argument(
        "--llm-sector-selection",
        action="store_true",
        help="Use the live GPT-4o-mini sector selector for the full-pipeline baseline.",
    )
    parser.add_argument(
        "--document-selection-policy",
        choices=("marginal_coverage", "fixed_target"),
        default="marginal_coverage",
        help="Choose the full-pipeline document selection policy.",
    )
    args = parser.parse_args()
    root = args.data_dir.resolve()
    files = {
        sector: sorted((root / sector / "data" / "v1" / "docs").glob("*.pdf"))
        for sector in SECTORS
    }
    if any(not paths for paths in files.values()):
        raise ValueError("Each sector must contain at least one PDF.")
    csv_path = root / "sec-10-q" / "data" / "v1" / "qna_data.csv"
    with csv_path.open(encoding="utf-8-sig", newline="") as stream:
        cases = list(csv.DictReader(stream))
    expected_paths = {path.name: path for path in files["sec-10-q"]}
    if len(expected_paths) != len(files["sec-10-q"]):
        raise ValueError("SEC filenames must be unique.")

    provider = LocalMiniLM() if args.legacy_chunking else TokenAwareMiniLM()
    config = PipelineConfig(
        document_selection_policy=args.document_selection_policy,
    )
    indexed = []
    failed = []
    results = []
    excluded = []
    started = time.perf_counter()
    with SQLiteIndex(provider, args.database) as index:
        corpus_ids = {
            "sha256-" + hashlib.sha256(path.read_bytes()).hexdigest()
            for paths in files.values() for path in paths
        }
        if set(index.documents) - corpus_ids:
            raise ValueError("Database contains documents outside this corpus; use a separate database.")
        for sector, paths in files.items():
            for path in paths:
                document_id = "sha256-" + hashlib.sha256(path.read_bytes()).hexdigest()
                try:
                    if document_id not in index.documents:
                        document, chunks, relationships = parse_pdf(path, sector, embedding_provider=provider)
                        index.add_document(document, chunks, relationships)
                    document = index.documents[document_id]
                    if document.sector_id != sector or document.title != path.stem:
                        raise ValueError(f"Existing document metadata does not match {path.name}.")
                    indexed.append({
                        "sector": sector,
                        "path": str(path.relative_to(root)).replace("\\", "/"),
                        "document_id": document_id,
                        "chunks": sum(chunk.document_id == document_id for chunk in index.chunks.values()),
                    })
                    print(f"Indexed {len(indexed)}: {sector}/{path.name}", flush=True)
                except (NoExtractableTextError, PyPdfError) as error:
                    failed.append({
                        "sector": sector,
                        "path": str(path.relative_to(root)).replace("\\", "/"),
                        "error": f"{type(error).__name__}: {error}",
                    })
                    print(f"Skipped {sector}/{path.name}: {type(error).__name__}", flush=True)

        filename_to_id = {
            Path(item["path"]).name: item["document_id"]
            for item in indexed if item["sector"] == "sec-10-q"
        }
        selector = None
        if args.llm_sector_selection:
            live_selector = sector_selector_from_environment(enabled=True)
            if live_selector is None:
                raise RuntimeError("Explicit LLM sector selection did not create a selector.")
            selector = MeasuredSectorSelector(live_selector)
        pipeline = Isthmus(
            index,
            config,
            query_planner=DeterministicPlanner(),
            sector_selector=selector,
        )
        if args.comparators:
            from docugami_comparators import CrossEncoder, HybridSearch, PageMerger, run_comparators

            hybrid = HybridSearch(index.chunks.values())
            merger = PageMerger(index.chunks.values())
            cross_encoder = CrossEncoder()
        for number, case in enumerate(cases, start=1):
            pattern = case["Source Docs"].strip()
            matching = sorted(name for name in expected_paths if fnmatch.fnmatchcase(name, pattern))
            if not matching:
                raise ValueError(f"Case {number} source pattern matches no SEC PDFs: {pattern}")
            missing = [name for name in matching if name not in filename_to_id]
            if missing:
                excluded.append({"case": number, "pattern": pattern, "missing": missing})
                continue
            expected = {filename_to_id[name] for name in matching}
            baselines = run_baselines(index, case["Question"], config, pipeline)
            if args.comparators:
                baselines += run_comparators(
                    index, case["Question"], hybrid, cross_encoder, merger, config.global_top_k
                )
            for baseline in baselines:
                chunks = budget_chunks(baseline.chunks, config.global_token_budget)
                actual = list(dict.fromkeys(chunk.document_id for chunk in chunks))
                results.append({
                    "case": number,
                    "question": case["Question"],
                    "question_type": case["Question Type"],
                    "source_pattern": pattern,
                    "expected_files": matching,
                    "baseline": baseline.name,
                    "retrieved_files": [index.documents[doc].title + ".pdf" for doc in actual],
                    "chunks": len(chunks),
                    "context_words": sum(chunk.token_count for chunk in chunks),
                    "context_size_matched": False,
                    "latency_ms": baseline.latency_ms,
                    **document_metrics(expected, actual),
                })
            baseline_by_name = {baseline.name: baseline for baseline in baselines}
            matched_top_k, matched_reranked = match_context_words(
                baseline_by_name["A: top-k"].chunks,
                baseline_by_name["E: document reranking"].chunks,
                config.global_token_budget,
            )
            for baseline_name, chunks in (
                ("A: top-k (size-matched)", matched_top_k),
                ("E: document reranking (size-matched)", matched_reranked),
            ):
                actual = list(dict.fromkeys(chunk.document_id for chunk in chunks))
                results.append({
                    "case": number,
                    "question": case["Question"],
                    "question_type": case["Question Type"],
                    "source_pattern": pattern,
                    "expected_files": matching,
                    "baseline": baseline_name,
                    "retrieved_files": [index.documents[doc].title + ".pdf" for doc in actual],
                    "chunks": len(chunks),
                    "context_words": sum(chunk.token_count for chunk in chunks),
                    "context_size_matched": True,
                    "latency_ms": baseline_by_name[
                        "A: top-k" if baseline_name.startswith("A:") else "E: document reranking"
                    ].latency_ms,
                    **document_metrics(expected, actual),
                })
            print(f"Evaluated case {number}/{len(cases)}", flush=True)

        summary = {}
        for baseline in sorted({row["baseline"] for row in results}):
            baseline_rows = [row for row in results if row["baseline"] == baseline]
            summary[baseline] = {
                "cases": len(baseline_rows),
                **{
                    key: statistics.mean(row[key] for row in baseline_rows)
                    for key in (
                        "precision",
                        "recall",
                        "f1",
                        "any_hit",
                        "all_sources",
                        "chunks",
                        "context_words",
                    )
                },
                "median_latency_ms": statistics.median(row["latency_ms"] for row in baseline_rows),
            }
        report = {
            "dataset": "https://github.com/docugami/KG-RAG-datasets",
            "dataset_commit": "547f132d3c2bcc2b9976ca1d8413b99d8ba45aa1",
            "embedding_model": provider.provider_id,
            "embedding_max_tokens": 256,
            "sector_selection": (
                "gpt-4o-mini" if args.llm_sector_selection else "deterministic"
            ),
            "document_selection_policy": args.document_selection_policy,
            "sector_selection_requests": (
                pipeline.sector_selector.requests
                if isinstance(pipeline.sector_selector, MeasuredSectorSelector)
                else 0
            ),
            "sector_selection_failures": (
                pipeline.sector_selector.failures
                if isinstance(pipeline.sector_selector, MeasuredSectorSelector)
                else 0
            ),
            "total_seconds": time.perf_counter() - started,
            "total_chunks": len(index.chunks),
            "indexed_files": indexed,
            "failed_files": failed,
            "source_cases": len(cases),
            "eligible_cases": len(cases) - len(excluded),
            "excluded_cases": excluded,
            "summary": summary,
            "per_case": results,
        }
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps({
        "summary": summary,
        "failed_files": failed,
        "excluded_cases": len(excluded),
        "sector_selection": report["sector_selection"],
        "sector_selection_requests": report["sector_selection_requests"],
        "sector_selection_failures": report["sector_selection_failures"],
    }, indent=2))


if __name__ == "__main__":
    main()
