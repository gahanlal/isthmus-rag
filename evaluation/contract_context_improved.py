"""Held-out ContractNLI comparison of budgeted neighborhoods and qualifiers."""

from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import asdict, replace
import hashlib
import json
from pathlib import Path
import re
import statistics

from dotenv import load_dotenv
import tiktoken

from evaluation.contract_context_analysis import paired
from evaluation.contract_context_benchmark import (
    MODEL, SAMPLE_COUNTS, SEED,
    build_chunks, evidence_coverage, generate, make_index, select_cases, validate_answer,
)
from evaluation.crag_answer_qa import save
from evaluation.docugami_benchmark import DeterministicPlanner, TokenAwareMiniLM
from evaluation.qasper_controlled_qa import clip_context, evidence_tokens
from evaluation.qasper_rag_comparison import sources
from isthmus.context import budget_neighborhoods
from isthmus.evaluation.baselines import _fixed_window
from isthmus.generation import OpenAIAnswerProvider
from isthmus.graph import TraversalConfig
from isthmus.pipeline import Isthmus, PipelineConfig


TEST_SHA256 = "460267b56052a2dc5aead98eb35eadef9e6734d5723d37b4a9790e410f812387"
ARMS = ("hybrid", "window", "window_budgeted", "document", "isthmus", "budgeted", "budgeted_qualifiers")
MODES = {f"cap_{budget}": budget for budget in (256, 512, 1024, 2048, 4096)}


def contexts(index, hypothesis):
    config = PipelineConfig(global_top_k=3)
    vector = index.embed_query(hypothesis)
    hits = index.search_hybrid(hypothesis, limit=3, query_vector=vector)
    planner = DeterministicPlanner()
    original = Isthmus(index, config, query_planner=planner).query(
        hypothesis, query_vector=vector, global_hits=hits
    )
    experimental = Isthmus(
        index,
        replace(config, traversal=replace(TraversalConfig(), follow_qualifiers_without_intent=True)),
        query_planner=planner,
    ).query(hypothesis, query_vector=vector, global_hits=hits)
    window = _fixed_window(index, hits)
    return {
        "hybrid": tuple(hit.chunk for hit in hits),
        "window": window,
        "window_budgeted": replace(original, context=window),
        "document": tuple(sorted(index.chunks.values(), key=lambda chunk: chunk.sequence_number)),
        "isthmus": original.context,
        "budgeted": original,
        "budgeted_qualifiers": experimental,
    }


def safe_decision(answer, complete_document):
    decision = answer["decision"]
    if decision == "Unknown":
        return "Unknown"
    if decision == "NotMentioned":
        if not complete_document:
            return "Unknown"
    elif not answer["citation_format_valid"]:
        return "Unknown"
    return decision


def annotation_overlap(text, spans, span_ids, chunks, offsets):
    """Count retrieved words intersecting annotations; unannotated is not necessarily irrelevant."""
    ranges = [spans[identifier] for identifier in span_ids]
    retrieved = annotated = 0
    for chunk in chunks:
        start, end = offsets[chunk.id]
        words = list(re.finditer(r"\S+", text[start:end]))[:len(chunk.content.split())]
        retrieved += len(words)
        annotated += sum(any(left < start + word.end() and start + word.start() < right
                             for left, right in ranges) for word in words)
    return {
        "retrieved_words": retrieved,
        "annotated_overlap_words": annotated if span_ids else None,
        "unannotated_word_fraction": (1 - annotated / retrieved) if span_ids and retrieved else None,
    }


def summarize(report):
    output = {}
    rows = list(report["cases"].values())
    for mode in MODES:
        arms = {}
        for arm in ARMS:
            items = [row["arms"][mode][arm] for row in rows]
            recalls = [item["retrieval"]["span_recall"] for item in items
                       if item["retrieval"]["span_recall"] is not None]
            overlap = [item["annotation_overlap"] for item in items
                       if item["annotation_overlap"]["annotated_overlap_words"] is not None]
            overlapping_words = sum(item["annotated_overlap_words"] for item in overlap)
            retrieved_words = sum(item["retrieved_words"] for item in overlap)
            arms[arm] = {
                "correct_raw": sum(item["answer"]["decision"] == row["gold"] for row, item in zip(rows, items)),
                "correct_guarded": sum(item["guarded_decision"] == row["gold"] for row, item in zip(rows, items)),
                "cases": len(rows),
                "mean_span_recall": statistics.fmean(recalls) if recalls else None,
                "mean_evidence_tokens": statistics.fmean(item["evidence_tokens"] for item in items),
                "unannotated_word_fraction_micro": 1 - overlapping_words / retrieved_words if retrieved_words else None,
                "annotation_overlap_cases": len(overlap),
                "complete_documents": sum(item["retrieval"]["complete_document"] for item in items),
                "unsafe_absence_raw": sum(
                    item["answer"]["decision"] == "NotMentioned" and not item["retrieval"]["complete_document"]
                    for item in items
                ),
                "decisions_raw": dict(Counter(item["answer"]["decision"] for item in items)),
                "decisions_guarded": dict(Counter(item["guarded_decision"] for item in items)),
            }
        comparisons = {}
        for other in ARMS:
            if other == "budgeted_qualifiers":
                continue
            comparisons[other] = {
                kind: paired(
                    [float((row["arms"][mode]["budgeted_qualifiers"]["answer"]["decision"]
                            if kind == "raw" else row["arms"][mode]["budgeted_qualifiers"]["guarded_decision"])
                           == row["gold"]) for row in rows],
                    [float((row["arms"][mode][other]["answer"]["decision"]
                            if kind == "raw" else row["arms"][mode][other]["guarded_decision"])
                           == row["gold"]) for row in rows],
                ) for kind in ("raw", "guarded")
            }
        output[mode] = {"arms": arms, "paired_vs_budgeted_qualifiers": comparisons}
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data/benchmarks/contract-nli/test.json"))
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--prior-report", type=Path)
    parser.add_argument("--max-estimated-usd", type=float, default=1.0)
    parser.add_argument("--case-limit", type=int)
    args = parser.parse_args()
    if args.max_estimated_usd <= 0 or (args.case_limit is not None and args.case_limit < 1):
        parser.error("Budget and case limit must be positive.")
    raw = args.data.read_bytes()
    if hashlib.sha256(raw).hexdigest() != TEST_SHA256:
        raise ValueError("Unexpected ContractNLI test data.")
    data = json.loads(raw)
    docs = {doc["id"]: doc for doc in data["documents"]}
    provider = TokenAwareMiniLM(preferred_providers=["CPUExecutionProvider"])
    chunk_data = {
        doc["id"]: build_chunks(doc["text"], f"contract:{doc['id']}", provider.count_tokens)
        for doc in data["documents"]
    }
    cases = select_cases(data, chunk_data)
    prior_report = None
    prior_cost = 0.0
    prior_sha = None
    if args.prior_report:
        prior_bytes = args.prior_report.read_bytes()
        prior_sha = hashlib.sha256(prior_bytes).hexdigest()
        prior_report = json.loads(prior_bytes)
        if (prior_report["config"]["data_sha256"] != TEST_SHA256
                or prior_report["config"]["cases"] != json.loads(json.dumps(cases))
                or prior_report["config"]["model"] != MODEL):
            raise ValueError("Prior report has different cases or model.")
        prior_cost = sum(
            item["request"]["estimated_usd"]
            for row in prior_report["cases"].values() for group in row["arms"].values()
            for item in group.values() if "request" in item and "reused_from" not in item
        )
    config = {
        "data_sha256": TEST_SHA256, "split": "test", "seed": SEED, "cases": cases,
        "sampling": SAMPLE_COUNTS, "model": MODEL, "modes": MODES, "arms": ARMS,
        "pipeline": asdict(PipelineConfig(global_top_k=3)), "max_estimated_usd": args.max_estimated_usd,
        "budget_scope": "tiktoken count of serialized evidence JSON including metadata",
        "assessment": "no model judge; raw label match and deterministic citation/absence guard",
        "noise_proxy": "fraction of retrieved words outside annotated spans; not necessarily irrelevant",
        "prior_report_sha256": prior_sha, "prior_report_estimated_usd": prior_cost,
    }
    config = json.loads(json.dumps(config))
    if args.report.exists():
        report = json.loads(args.report.read_text(encoding="utf-8"))
        if report["config"] != config:
            raise ValueError("Report configuration changed.")
    else:
        report = {"config": config, "cases": {}}
    encoding = tiktoken.encoding_for_model(MODEL)
    load_dotenv(".env")
    answerer = OpenAIAnswerProvider(MODEL)
    spent = sum(
        item["request"]["estimated_usd"]
        for row in report["cases"].values() for mode in row["arms"].values()
        for item in mode.values() if "request" in item
        and "reused_from" not in item and "reused_from_report" not in item
    )
    for number, (doc_id, label, category) in enumerate(cases[:args.case_limit], 1):
        doc = docs[doc_id]
        annotation = doc["annotation_sets"][0]["annotations"][label]
        identifier = f"{doc_id}:{label}"
        row = report["cases"].setdefault(identifier, {
            "document_id": doc_id, "label": label, "category": category,
            "hypothesis": data["labels"][label]["hypothesis"], "gold": annotation["choice"],
            "gold_spans": annotation["spans"], "arms": {},
        })
        if all("guarded_decision" in row["arms"].get(mode, {}).get(arm, {}) for mode in MODES for arm in ARMS):
            continue
        chunks, offsets = chunk_data[doc_id]
        index = make_index(doc, chunks, provider)
        options = contexts(index, row["hypothesis"])
        for mode, budget in MODES.items():
            row["arms"].setdefault(mode, {})
            for arm in ARMS:
                if arm in ("window_budgeted", "budgeted", "budgeted_qualifiers"):
                    context = budget_neighborhoods(
                        options[arm], budget, lambda value: evidence_tokens(value, index.documents, encoding)
                    )
                else:
                    context = clip_context(options[arm], index.documents, encoding, budget)
                evidence = sources(context, index.documents)
                fingerprint = hashlib.sha256(json.dumps(evidence, ensure_ascii=False).encode("utf-8")).hexdigest()
                item = row["arms"][mode].get(arm)
                if item and item["context_sha256"] != fingerprint:
                    raise ValueError(f"Context changed: {identifier}/{mode}/{arm}")
                if not item:
                    item = {
                        "sources": evidence, "context_sha256": fingerprint,
                        "evidence_tokens": evidence_tokens(context, index.documents, encoding),
                        "retrieval": evidence_coverage(doc["text"], doc["spans"], annotation["spans"], context, offsets),
                        "annotation_overlap": annotation_overlap(doc["text"], doc["spans"], annotation["spans"], context, offsets),
                    }
                    row["arms"][mode][arm] = item
                    save(args.report, report)
                if "request" not in item:
                    prior = next(
                        ((other_mode, other_arm, other) for other_mode, group in row["arms"].items()
                         for other_arm, other in group.items()
                         if other is not item and "request" in other
                         and other["context_sha256"] == fingerprint
                         and other["retrieval"]["complete_document"] == item["retrieval"]["complete_document"]),
                        None,
                    )
                    if prior:
                        other_mode, other_arm, other = prior
                        item["request"] = other["request"]
                        item["reused_from"] = f"{other_mode}:{other_arm}"
                    else:
                        old_row = prior_report["cases"].get(identifier, {}) if prior_report else {}
                        old = next(
                            ((old_mode, old_arm, old_item)
                             for old_mode, group in old_row.get("arms", {}).items()
                             for old_arm, old_item in group.items()
                             if "request" in old_item and old_item["context_sha256"] == fingerprint
                             and old_item["retrieval"]["complete_document"] == item["retrieval"]["complete_document"]),
                            None,
                        )
                        if old:
                            old_mode, old_arm, old_item = old
                            item["request"] = old_item["request"]
                            item["reused_from_report"] = f"{old_mode}:{old_arm}"
                        else:
                            item["request"] = generate(
                                answerer, row["hypothesis"], item, spent + prior_cost, args.max_estimated_usd
                            )
                    save(args.report, report)
                    if item["request"]["estimated_usd"] is None:
                        raise ValueError("Response lacks usage; cannot enforce the cost cap.")
                    if "reused_from" not in item and "reused_from_report" not in item:
                        spent += item["request"]["estimated_usd"]
                request = item["request"]
                if request["model"] != MODEL or request["finish_reason"] != "stop" or not request["raw"]:
                    raise ValueError(f"Invalid paid response: {identifier}/{mode}/{arm}")
                if "answer" not in item:
                    item["answer"] = validate_answer(request["raw"], {source["source_id"] for source in evidence})
                    save(args.report, report)
                item["guarded_decision"] = safe_decision(item["answer"], item["retrieval"]["complete_document"])
                save(args.report, report)
        print(f"Completed {number}/{len(cases)}; estimated ${spent:.4f}", flush=True)
    report["estimated_usd"] = spent
    if len(report["cases"]) == len(cases):
        report["summary"] = summarize(report)
    save(args.report, report)


if __name__ == "__main__":
    main()
