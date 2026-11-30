"""Compare contract evidence retrieval and annotation overlap without API calls."""

from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import random
import re
import statistics

import tiktoken

from evaluation.contract_context_analysis import paired
from evaluation.contract_context_benchmark import (
    MODEL, build_chunks, evidence_coverage, is_neighbor_case, make_index,
)
from evaluation.contract_context_improved import (
    ARMS as IMPROVED_ARMS, MODES, TEST_SHA256, annotation_overlap, contexts,
)
from evaluation.crag_answer_qa import save
from evaluation.docugami_benchmark import TokenAwareMiniLM
from evaluation.qasper_controlled_qa import clip_context, evidence_tokens
from evaluation.qasper_rag_comparison import sources
from isthmus.context import budget_neighborhoods
from isthmus.models import Chunk
from isthmus.pipeline import PipelineConfig


ARMS = ("single", *IMPROVED_ARMS)
COUNTS = {"neighbor": 40, "other_contradiction": 20, "not_mentioned": 20}
SEED = 20261206


def sample_cases(data, chunk_data):
    candidates = {name: [] for name in COUNTS}
    for doc in data["documents"]:
        offsets = chunk_data[doc["id"]][1]
        for label, annotation in doc["annotation_sets"][0]["annotations"].items():
            if annotation["choice"] == "NotMentioned":
                category = "not_mentioned"
            elif is_neighbor_case(annotation, doc["spans"], offsets):
                category = "neighbor"
            elif annotation["choice"] == "Contradiction":
                category = "other_contradiction"
            else:
                continue
            candidates[category].append((doc["id"], label, category))
    rng = random.Random(SEED)
    selected, used = [], set()
    for category, count in COUNTS.items():
        options = sorted(candidates[category])
        rng.shuffle(options)
        group = []
        for case in options:
            if case[0] not in used:
                used.add(case[0])
                group.append(case)
                if len(group) == count:
                    break
        if len(group) != count:
            raise ValueError(f"Not enough distinct contracts for {category}.")
        selected.extend(group)
    return selected


def summarize(report):
    result = {}
    rows = list(report["cases"].values())
    for mode in MODES:
        result[mode] = {}
        for category in ("all", "neighbor", "other_contradiction", "not_mentioned"):
            group = [row for row in rows if category == "all" or row["category"] == category]
            arms = {}
            for arm in ARMS:
                items = [row["arms"][mode][arm] for row in group]
                span = [item["retrieval"]["span_recall"] for item in items
                        if item["retrieval"]["span_recall"] is not None]
                overlaps = [item["annotation_overlap"] for item in items
                            if item["annotation_overlap"]["annotated_overlap_words"] is not None]
                retrieved = sum(item["retrieved_words"] for item in overlaps)
                annotated = sum(item["annotated_overlap_words"] for item in overlaps)
                fractions = [item["unannotated_word_fraction"] for item in overlaps
                             if item["unannotated_word_fraction"] is not None]
                arms[arm] = {
                    "cases": len(items),
                    "mean_evidence_tokens": statistics.fmean(item["evidence_tokens"] for item in items),
                    "evidence_cases": len(span),
                    "mean_annotated_span_recall": statistics.fmean(span) if span else None,
                    "all_annotated_spans_recovered": sum(
                        item["retrieval"]["all_annotated_spans_recovered"] is True for item in items
                    ),
                    "mean_unannotated_word_fraction": statistics.fmean(fractions) if fractions else None,
                    "unannotated_word_fraction_micro": 1 - annotated / retrieved if retrieved else None,
                    "retrieved_words_in_annotated_cases": retrieved,
                    "annotated_overlap_words": annotated,
                    "complete_documents": sum(item["retrieval"]["complete_document"] for item in items),
                }
            comparisons = {}
            for other in ARMS:
                if other == "budgeted_qualifiers":
                    continue
                comparisons[other] = {}
                for metric in ("span_recall", "unannotated_word_fraction"):
                    values = []
                    for row in group:
                        left, right = (row["arms"][mode][arm] for arm in ("budgeted_qualifiers", other))
                        field = "retrieval" if metric == "span_recall" else "annotation_overlap"
                        a, b = left[field][metric], right[field][metric]
                        if a is not None and b is not None:
                            values.append((a, b))
                    comparisons[other][metric] = (
                        paired([a for a, _ in values], [b for _, b in values]) if values else None
                    )
            result[mode][category] = {"arms": arms, "paired_vs_budgeted_qualifiers": comparisons}
    return result


def verify(report, data):
    cases = report["config"]["cases"]
    keys = [f"{doc_id}:{label}" for doc_id, label, _ in cases]
    if (len(keys) != sum(COUNTS.values()) or len(set(keys)) != len(keys)
            or len({doc for doc, _, _ in cases}) != len(keys) or set(keys) != set(report["cases"])):
        raise ValueError("Incomplete or duplicated case selection.")
    if Counter(category for _, _, category in cases) != COUNTS:
        raise ValueError("Incorrect case strata.")
    if (report["config"]["data_sha256"] != TEST_SHA256 or report["config"]["modes"] != MODES
            or report["config"]["arms"] != list(ARMS)):
        raise ValueError("Incorrect report configuration.")
    docs = {doc["id"]: doc for doc in data["documents"]}
    encoding = tiktoken.encoding_for_model(MODEL)
    for doc_id, label, category in cases:
        row = report["cases"][f"{doc_id}:{label}"]
        doc = docs[doc_id]
        annotation = doc["annotation_sets"][0]["annotations"][label]
        if (row["category"] != category or row["gold"] != annotation["choice"]
                or row["hypothesis"] != data["labels"][label]["hypothesis"]
                or row["gold_spans"] != annotation["spans"]):
            raise ValueError("Case disagrees with source dataset.")
        if set(row["arms"]) != set(MODES):
            raise ValueError("Missing or unexpected cap.")
        for mode, budget in MODES.items():
            if set(row["arms"][mode]) != set(ARMS):
                raise ValueError("Missing or unexpected arm.")
            for item in row["arms"][mode].values():
                payload = json.dumps(item["sources"], ensure_ascii=False)
                if (hashlib.sha256(payload.encode("utf-8")).hexdigest() != item["context_sha256"]
                        or len(encoding.encode(payload)) != item["evidence_tokens"]
                        or item["evidence_tokens"] > budget):
                    raise ValueError("Invalid source hash or token cap.")
                chunks, offsets = [], {}
                for position, source in enumerate(item["sources"], 1):
                    match = re.fullmatch(r"chars:(\d+)-(\d+)", source["location"])
                    if (not match or source["source_id"] != f"S{position}"
                            or source["document_id"] != f"contract:{doc_id}"
                            or source["document_title"] != f"Contract {doc_id}"):
                        raise ValueError("Invalid source identity or location.")
                    start, end = map(int, match.groups())
                    words = source["content"].split()
                    if (not 0 <= start < end <= len(doc["text"]) or not words
                            or words != doc["text"][start:end].split()[:len(words)]
                            or source["chunk_id"] in offsets):
                        raise ValueError("Source text does not match the contract.")
                    offsets[source["chunk_id"]] = (start, end)
                    chunks.append(Chunk(source["chunk_id"], source["document_id"], "contract", source["content"], 1))
                if evidence_coverage(doc["text"], doc["spans"], annotation["spans"], chunks, offsets) != item["retrieval"]:
                    raise ValueError("Evidence coverage mismatch.")
                if annotation_overlap(doc["text"], doc["spans"], annotation["spans"], chunks, offsets) != item["annotation_overlap"]:
                    raise ValueError("Annotation overlap mismatch.")
    if report["summary"] != summarize(report):
        raise ValueError("Summary differs from verified cases.")
    return {"cases": len(keys), "contexts": len(keys) * len(MODES) * len(ARMS), "api_calls": 0}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data/benchmarks/contract-nli/test.json"))
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--verify", action="store_true")
    parser.add_argument("--case-limit", type=int)
    args = parser.parse_args()
    if args.case_limit is not None and args.case_limit < 1:
        parser.error("Case limit must be positive.")
    raw = args.data.read_bytes()
    if hashlib.sha256(raw).hexdigest() != TEST_SHA256:
        raise ValueError("Unexpected ContractNLI test data.")
    data = json.loads(raw)
    if args.verify:
        print(json.dumps(verify(json.loads(args.report.read_text(encoding="utf-8")), data), indent=2))
        return
    docs = {doc["id"]: doc for doc in data["documents"]}
    provider = TokenAwareMiniLM(preferred_providers=["CPUExecutionProvider"])
    chunk_data = {
        doc["id"]: build_chunks(doc["text"], f"contract:{doc['id']}", provider.count_tokens)
        for doc in data["documents"]
    }
    cases = sample_cases(data, chunk_data)
    config = json.loads(json.dumps({
        "data_sha256": TEST_SHA256, "split": "test", "seed": SEED, "cases": cases,
        "sampling": COUNTS, "modes": MODES, "arms": ARMS,
        "pipeline": asdict(PipelineConfig(global_top_k=3)),
        "budget_scope": "tiktoken count of serialized evidence JSON including metadata",
        "model_calls": 0, "noise_proxy": "fraction of retrieved words outside annotated evidence spans",
        "limitations": "Unannotated words may be relevant; adjacent annotations need not both be necessary.",
    }))
    if args.report.exists():
        report = json.loads(args.report.read_text(encoding="utf-8"))
        if report["config"] != config:
            raise ValueError("Report configuration changed.")
    else:
        report = {"config": config, "cases": {}}
    encoding = tiktoken.encoding_for_model(MODEL)
    for number, (doc_id, label, category) in enumerate(cases[:args.case_limit], 1):
        identifier = f"{doc_id}:{label}"
        if identifier in report["cases"]:
            continue
        doc = docs[doc_id]
        annotation = doc["annotation_sets"][0]["annotations"][label]
        hypothesis = data["labels"][label]["hypothesis"]
        chunks, offsets = chunk_data[doc_id]
        index = make_index(doc, chunks, provider)
        options = contexts(index, hypothesis)
        options["single"] = options["hybrid"][:1]
        row = {
            "document_id": doc_id, "label": label, "category": category,
            "hypothesis": hypothesis, "gold": annotation["choice"],
            "gold_spans": annotation["spans"], "arms": {},
        }
        for mode, budget in MODES.items():
            row["arms"][mode] = {}
            for arm in ARMS:
                if arm in ("window_budgeted", "budgeted", "budgeted_qualifiers"):
                    context = budget_neighborhoods(
                        options[arm], budget, lambda value: evidence_tokens(value, index.documents, encoding)
                    )
                else:
                    context = clip_context(options[arm], index.documents, encoding, budget)
                evidence = sources(context, index.documents)
                row["arms"][mode][arm] = {
                    "sources": evidence,
                    "context_sha256": hashlib.sha256(json.dumps(evidence, ensure_ascii=False).encode("utf-8")).hexdigest(),
                    "evidence_tokens": evidence_tokens(context, index.documents, encoding),
                    "retrieval": evidence_coverage(doc["text"], doc["spans"], annotation["spans"], context, offsets),
                    "annotation_overlap": annotation_overlap(doc["text"], doc["spans"], annotation["spans"], context, offsets),
                }
        report["cases"][identifier] = row
        save(args.report, report)
        print(f"Completed {number}/{len(cases)}; no API calls", flush=True)
    if len(report["cases"]) == len(cases):
        report["summary"] = summarize(report)
    save(args.report, report)


if __name__ == "__main__":
    main()
