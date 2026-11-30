"""Verify the held-out budget sweep and prepare a blinded assistant review."""

from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import random
import re
import statistics

import tiktoken

from evaluation.contract_context_analysis import paired
from evaluation.contract_context_benchmark import MODEL, evidence_coverage, validate_answer
from evaluation.contract_context_improved import (
    ARMS, MODES, TEST_SHA256, annotation_overlap, safe_decision, summarize,
)
from isthmus.models import Chunk


def verify(report, data, prior_report=None):
    encoding = tiktoken.encoding_for_model(MODEL)
    docs = {doc["id"]: doc for doc in data["documents"]}
    if (report["config"]["data_sha256"] != TEST_SHA256 or report["config"]["model"] != MODEL
            or report["config"]["arms"] != list(ARMS) or report["config"]["modes"] != MODES):
        raise ValueError("Unexpected report configuration.")
    selected = report["config"]["cases"]
    keys = [f"{doc_id}:{label}" for doc_id, label, _ in selected]
    if set(keys) != set(report["cases"]) or len(set(keys)) != len(keys):
        raise ValueError("Incomplete or duplicated case set.")
    if len({doc_id for doc_id, _, _ in selected}) != len(selected):
        raise ValueError("Cases must use distinct contracts.")
    usage = Counter()
    cost = 0.0
    calls = reused = reused_prior = 0
    for doc_id, label, category in selected:
        row = report["cases"][f"{doc_id}:{label}"]
        doc = docs[doc_id]
        annotation = doc["annotation_sets"][0]["annotations"][label]
        if (row["gold"] != annotation["choice"] or row["gold_spans"] != annotation["spans"]
                or row["category"] != category or row["hypothesis"] != data["labels"][label]["hypothesis"]):
            raise ValueError("Saved case does not match the dataset.")
        if set(row["arms"]) != set(MODES):
            raise ValueError("Incorrect budget modes.")
        for mode, budget in MODES.items():
            if set(row["arms"][mode]) != set(ARMS):
                raise ValueError("Incorrect comparison arms.")
            for arm, item in row["arms"][mode].items():
                payload = json.dumps(item["sources"], ensure_ascii=False)
                if (hashlib.sha256(payload.encode("utf-8")).hexdigest() != item["context_sha256"]
                        or len(encoding.encode(payload)) != item["evidence_tokens"]
                        or item["evidence_tokens"] > budget):
                    raise ValueError("Incorrect context hash or token budget.")
                chunks, offsets = [], {}
                for position, source in enumerate(item["sources"], 1):
                    match = re.fullmatch(r"chars:(\d+)-(\d+)", source["location"])
                    if (not match or source["source_id"] != f"S{position}"
                            or source["document_id"] != f"contract:{doc_id}"
                            or source["document_title"] != f"Contract {doc_id}"):
                        raise ValueError("Invalid source identifier or location.")
                    start, end = map(int, match.groups())
                    words = source["content"].split()
                    if (not 0 <= start < end <= len(doc["text"]) or not words
                            or words != doc["text"][start:end].split()[:len(words)]
                            or source["chunk_id"] in offsets):
                        raise ValueError("Evidence content differs from original contract.")
                    offsets[source["chunk_id"]] = (start, end)
                    chunks.append(Chunk(source["chunk_id"], source["document_id"], "contract", source["content"], 1))
                if evidence_coverage(doc["text"], doc["spans"], annotation["spans"], chunks, offsets) != item["retrieval"]:
                    raise ValueError("Incorrect evidence coverage.")
                if annotation_overlap(doc["text"], doc["spans"], annotation["spans"], chunks, offsets) != item["annotation_overlap"]:
                    raise ValueError("Incorrect annotation overlap.")
                request = item["request"]
                if request["model"] != MODEL or request["finish_reason"] != "stop" or not request["usage"]:
                    raise ValueError("Invalid generation request.")
                estimated = (request["usage"]["input_tokens"] * 0.15
                             + request["usage"]["output_tokens"] * 0.60) / 1_000_000
                if abs(estimated - request["estimated_usd"]) > 1e-12:
                    raise ValueError("Incorrect request cost.")
                answer = validate_answer(request["raw"], {source["source_id"] for source in item["sources"]})
                if answer != item["answer"] or safe_decision(answer, item["retrieval"]["complete_document"]) != item["guarded_decision"]:
                    raise ValueError("Answer or guard disagrees with saved response.")
                if "reused_from" in item:
                    old_mode, old_arm = item["reused_from"].split(":")
                    old = row["arms"][old_mode][old_arm]
                    if (old["context_sha256"] != item["context_sha256"] or old["request"] != request
                            or old["retrieval"]["complete_document"] != item["retrieval"]["complete_document"]):
                        raise ValueError("Reused response came from a different prompt.")
                    reused += 1
                elif "reused_from_report" in item:
                    if prior_report is None:
                        raise ValueError("Missing prior report for reused answer.")
                    old_mode, old_arm = item["reused_from_report"].split(":")
                    old_row = prior_report["cases"][f"{doc_id}:{label}"]
                    old = old_row["arms"][old_mode][old_arm]
                    if (old_row["hypothesis"] != row["hypothesis"]
                            or old["context_sha256"] != item["context_sha256"] or old["request"] != request
                            or old["retrieval"]["complete_document"] != item["retrieval"]["complete_document"]):
                        raise ValueError("Prior response came from a different prompt.")
                    reused_prior += 1
                else:
                    usage.update(request["usage"])
                    cost += estimated
                    calls += 1
    if abs(cost - report["estimated_usd"]) > 1e-10:
        raise ValueError("Incorrect total cost.")
    if summarize(report) != report["summary"]:
        raise ValueError("Incorrect saved summary.")
    return {
        "new_requests": calls, "reused_in_sweep": reused, "reused_from_prior": reused_prior,
        "new_usage": dict(usage), "new_estimated_usd": cost,
        "prior_report_estimated_usd": report["config"]["prior_report_estimated_usd"],
    }


def noise_comparisons(report):
    results = {}
    rows = list(report["cases"].values())
    for mode in MODES:
        results[mode] = {}
        for arm in ARMS:
            if arm == "budgeted_qualifiers":
                continue
            pairs = [
                (row["arms"][mode]["budgeted_qualifiers"]["annotation_overlap"]["unannotated_word_fraction"],
                 row["arms"][mode][arm]["annotation_overlap"]["unannotated_word_fraction"])
                for row in rows
            ]
            pairs = [(a, b) for a, b in pairs if a is not None and b is not None]
            results[mode][arm] = paired([a for a, _ in pairs], [b for _, b in pairs]) if pairs else None
    return results


def subset_comparisons(report):
    results = {}
    rows = list(report["cases"].values())
    first_key = f"{report['config']['cases'][0][0]}:{report['config']['cases'][0][1]}"
    for mode in MODES:
        results[mode] = {}
        for name, group in (
            ("neighbor", [row for row in rows if row["category"] == "neighbor"]),
            ("excluding_smoke", [row for key, row in report["cases"].items() if key != first_key]),
        ):
            results[mode][name] = {
                arm: {
                    "correct": sum(row["arms"][mode][arm]["answer"]["decision"] == row["gold"] for row in group),
                    "cases": len(group),
                }
                for arm in ARMS
            }
    return results


def recall_comparisons(report):
    results = {}
    rows = list(report["cases"].values())
    for mode in MODES:
        results[mode] = {}
        for arm in ARMS:
            if arm == "budgeted_qualifiers":
                continue
            pairs = [
                (row["arms"][mode]["budgeted_qualifiers"]["retrieval"]["span_recall"],
                 row["arms"][mode][arm]["retrieval"]["span_recall"])
                for row in rows
            ]
            pairs = [(a, b) for a, b in pairs if a is not None and b is not None]
            results[mode][arm] = paired([a for a, _ in pairs], [b for _, b in pairs]) if pairs else None
    return results


def efficiency_comparisons(report):
    results = {}
    rows = list(report["cases"].values())
    for mode in MODES:
        results[mode] = {}
        for arm in ARMS:
            if arm == "budgeted_qualifiers":
                continue
            outcomes = Counter()
            token_differences = []
            for row in rows:
                left = row["arms"][mode]["budgeted_qualifiers"]
                right = row["arms"][mode][arm]
                left_correct = left["answer"]["decision"] == row["gold"]
                right_correct = right["answer"]["decision"] == row["gold"]
                outcome = "win" if left_correct and not right_correct else (
                    "loss" if right_correct and not left_correct else "tie"
                )
                difference = left["evidence_tokens"] - right["evidence_tokens"]
                size = "less" if difference < 0 else "more" if difference > 0 else "equal"
                outcomes[f"{outcome}_with_{size}_tokens"] += 1
                token_differences.append(difference)
            results[mode][arm] = {
                "counts": dict(outcomes),
                "mean_token_difference": statistics.fmean(token_differences),
            }
    return results


def qualifier_context_changes(report):
    return {
        mode: sum(
            row["arms"][mode]["budgeted"]["context_sha256"]
            != row["arms"][mode]["budgeted_qualifiers"]["context_sha256"]
            for row in report["cases"].values()
        )
        for mode in MODES
    }


def blind_packet(report, data):
    rng = random.Random(20261205)
    selected = []
    for category, size in (("neighbor", 2), ("other_contradiction", 1), ("not_mentioned", 1)):
        candidates = sorted(key for key, row in report["cases"].items() if row["category"] == category)
        selected.extend(rng.sample(candidates, size))
    docs = {doc["id"]: doc for doc in data["documents"]}
    packet = []
    for key in selected:
        row = report["cases"][key]
        doc = docs[row["document_id"]]
        for mode in ("cap_512", "cap_2048"):
            order = ["hybrid", "window_budgeted", "isthmus", "budgeted_qualifiers"]
            random.Random(f"20261205:{key}:{mode}").shuffle(order)
            packet.append({
                "case": key, "category": row["category"], "mode": mode,
                "hypothesis": row["hypothesis"], "gold": row["gold"],
                "annotated_evidence": [doc["text"][slice(*doc["spans"][i])] for i in row["gold_spans"]],
                "answers": {
                    name: {
                        "decision": row["arms"][mode][arm]["answer"],
                        "complete_document": row["arms"][mode][arm]["retrieval"]["complete_document"],
                        "sources": row["arms"][mode][arm]["sources"],
                    }
                    for name, arm in zip("ABCD", order)
                },
            })
    return {"seed": 20261205, "reviewer": "Assistant; not independent human or legal review", "cases": packet}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data/benchmarks/contract-nli/test.json"))
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--prior-report", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--blind-packet", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists() or args.blind_packet.exists():
        raise FileExistsError("Use new output paths.")
    raw = args.data.read_bytes()
    if hashlib.sha256(raw).hexdigest() != TEST_SHA256:
        raise ValueError("Unexpected ContractNLI test data.")
    data = json.loads(raw)
    report_bytes = args.report.read_bytes()
    report = json.loads(report_bytes)
    prior = None
    if report["config"]["prior_report_sha256"] is not None:
        if args.prior_report is None:
            raise ValueError("Provide the original prior report.")
        prior_bytes = args.prior_report.read_bytes()
        if hashlib.sha256(prior_bytes).hexdigest() != report["config"]["prior_report_sha256"]:
            raise ValueError("Prior report hash differs.")
        prior = json.loads(prior_bytes)
        prior_cost = sum(
            item["request"]["estimated_usd"]
            for row in prior["cases"].values() for group in row["arms"].values()
            for item in group.values() if "request" in item and "reused_from" not in item
        )
        if abs(prior_cost - report["config"]["prior_report_estimated_usd"]) > 1e-10:
            raise ValueError("Prior report cost differs.")
    result = {
        "source_sha256": hashlib.sha256(report_bytes).hexdigest(),
        "verification": verify(report, data, prior),
        "noise_paired_differences": noise_comparisons(report),
        "recall_paired_differences": recall_comparisons(report),
        "answer_vs_token_cost": efficiency_comparisons(report),
        "qualifier_context_changes": qualifier_context_changes(report),
        "subset_accuracy": subset_comparisons(report),
        "summary": report["summary"],
    }
    packet = blind_packet(report, data)
    packet["source_sha256"] = result["source_sha256"]
    args.output.write_text(json.dumps(result, indent=2), encoding="utf-8")
    args.blind_packet.write_text(json.dumps(packet, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(result["verification"], indent=2))


if __name__ == "__main__":
    main()
