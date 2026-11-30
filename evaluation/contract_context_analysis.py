"""Verify and summarize a completed ContractNLI context comparison."""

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

from evaluation.contract_context_benchmark import (
    ARMS, EXPECTED_DEV_SHA256, MODEL, MODES, evidence_coverage, validate_answer,
)
from isthmus.models import Chunk


def paired(left: list[float], right: list[float], *, seed: int = 20261201) -> dict:
    if len(left) != len(right) or not left:
        raise ValueError("Paired comparisons require equally sized nonempty inputs.")
    differences = [a - b for a, b in zip(left, right)]
    rng = random.Random(seed)
    means = sorted(
        statistics.fmean(rng.choices(differences, k=len(differences))) for _ in range(5000)
    )
    return {
        "n": len(differences),
        "mean_difference": statistics.fmean(differences),
        "bootstrap_95_percentile": [means[124], means[4874]],
        "wins": sum(value > 0 for value in differences),
        "losses": sum(value < 0 for value in differences),
        "ties": sum(value == 0 for value in differences),
    }


def analyze(report: dict, data: dict) -> dict:
    docs = {doc["id"]: doc for doc in data["documents"]}
    selected = report["config"]["cases"]
    keys = [f"{doc_id}:{label}" for doc_id, label, _ in selected]
    if len(set(keys)) != len(keys) or set(keys) != set(report["cases"]):
        raise ValueError("Report is incomplete or has duplicate case IDs.")
    if len({doc_id for doc_id, _, _ in selected}) != len(selected):
        raise ValueError("Expected one question per document.")
    encoding = tiktoken.encoding_for_model(MODEL)
    usage = Counter()
    estimated = 0.0
    for doc_id, label, category in selected:
        row = report["cases"][f"{doc_id}:{label}"]
        doc = docs[doc_id]
        annotation = doc["annotation_sets"][0]["annotations"][label]
        if (row["gold"] != annotation["choice"] or row["gold_spans"] != annotation["spans"]
                or row["category"] != category or row["hypothesis"] != data["labels"][label]["hypothesis"]):
            raise ValueError("Report disagrees with source annotations.")
        for mode, budget in MODES.items():
            if set(row["arms"][mode]) != set(ARMS):
                raise ValueError("Missing or unexpected arm.")
            for item in row["arms"][mode].values():
                payload = json.dumps(item["sources"], ensure_ascii=False)
                if (hashlib.sha256(payload.encode("utf-8")).hexdigest() != item["context_sha256"]
                        or len(encoding.encode(payload)) != item["evidence_tokens"]
                        or item["evidence_tokens"] > budget):
                    raise ValueError("Evidence hash, token count, or cap is invalid.")
                chunks = []
                offsets = {}
                for source in item["sources"]:
                    match = re.fullmatch(r"chars:(\d+)-(\d+)", source["location"])
                    if not match or source["document_id"] != f"contract:{doc_id}":
                        raise ValueError("Invalid source document or location.")
                    start, end = map(int, match.groups())
                    original_words = doc["text"][start:end].split()
                    words = source["content"].split()
                    if (not 0 <= start < end <= len(doc["text"])
                            or words != original_words[:len(words)] or not words
                            or source["chunk_id"] in offsets):
                        raise ValueError("Source content does not match the contract.")
                    offsets[source["chunk_id"]] = (start, end)
                    chunks.append(Chunk(source["chunk_id"], source["document_id"], "contract", source["content"], 1))
                if evidence_coverage(doc["text"], doc["spans"], annotation["spans"], chunks, offsets) != item["retrieval"]:
                    raise ValueError("Evidence coverage differs from the original contract.")
                request = item["request"]
                if request["model"] != MODEL or request["finish_reason"] != "stop":
                    raise ValueError("Unexpected or incomplete model response.")
                checked = validate_answer(request["raw"], {s["source_id"] for s in item["sources"]})
                if checked != item["answer"]:
                    raise ValueError("Saved answer does not match the raw response.")
                cost = (request["usage"]["input_tokens"] * 0.15 + request["usage"]["output_tokens"] * 0.60) / 1_000_000
                if abs(cost - request["estimated_usd"]) > 1e-12:
                    raise ValueError("Saved per-call cost is incorrect.")
                usage.update(request["usage"])
                estimated += cost
    if abs(estimated - report["estimated_usd"]) > 1e-10:
        raise ValueError("Total cost differs from saved calls.")

    summary = {}
    for mode in MODES:
        summary[mode] = {}
        for category in ("all", "neighbor", "other_contradiction", "not_mentioned"):
            rows = [
                row for row in report["cases"].values()
                if category == "all" or row["category"] == category
            ]
            arms = {}
            for arm in ARMS:
                answers = [row["arms"][mode][arm] for row in rows]
                recall = [item["retrieval"]["span_recall"] for item in answers
                          if item["retrieval"]["span_recall"] is not None]
                arms[arm] = {
                    "correct": sum(item["answer"]["decision"] == row["gold"] for row, item in zip(rows, answers)),
                    "cases": len(rows),
                    "mean_span_recall": statistics.fmean(recall) if recall else None,
                    "mean_tokens": statistics.fmean(item["evidence_tokens"] for item in answers),
                    "complete_documents": sum(item["retrieval"]["complete_document"] for item in answers),
                    "unsafe_absence_decisions": sum(
                        item["answer"]["decision"] == "NotMentioned" and not item["retrieval"]["complete_document"]
                        for item in answers
                    ),
                    "decisions": dict(Counter(item["answer"]["decision"] for item in answers)),
                }
            comparisons = {}
            for other in ARMS:
                if other == "isthmus":
                    continue
                comparisons[other] = paired(
                    [float(row["arms"][mode]["isthmus"]["answer"]["decision"] == row["gold"]) for row in rows],
                    [float(row["arms"][mode][other]["answer"]["decision"] == row["gold"]) for row in rows],
                )
            summary[mode][category] = {"arms": arms, "paired_accuracy": comparisons}
    return {"usage": dict(usage), "requests": len(keys) * len(MODES) * len(ARMS),
            "estimated_usd": estimated, "summary": summary}


def blind_packet(report: dict, data: dict) -> dict:
    docs = {doc["id"]: doc for doc in data["documents"]}
    selected = report["config"]["cases"]
    rng = random.Random(20261202)
    sample = []
    for category, size in (("neighbor", 2), ("other_contradiction", 1), ("not_mentioned", 1)):
        candidates = sorted((doc_id, label) for doc_id, label, name in selected if name == category)
        sample.extend(rng.sample(candidates, size))
    cases = []
    for doc_id, label in sample:
        row = report["cases"][f"{doc_id}:{label}"]
        doc = docs[doc_id]
        for mode in MODES:
            order = list(ARMS)
            random.Random(f"20261202:{doc_id}:{label}:{mode}").shuffle(order)
            answers = {}
            for name, arm in zip("ABCDE", order):
                item = row["arms"][mode][arm]
                cited = set(item["answer"]["citations"])
                answers[name] = {
                    "answer": item["answer"],
                    "complete_document": item["retrieval"]["complete_document"],
                    "cited_sources": [source for source in item["sources"] if source["source_id"] in cited],
                }
            cases.append({
                "document_id": doc_id, "label": label, "category": row["category"],
                "mode": mode, "hypothesis": row["hypothesis"], "gold": row["gold"],
                "annotated_evidence": [doc["text"][slice(*doc["spans"][i])] for i in row["gold_spans"]],
                "answers": answers,
            })
    return {"seed": 20261202, "reviewer": "Assistant; not independent human review", "cases": cases}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data/benchmarks/contract-nli/dev.json"))
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--blind-packet", type=Path)
    args = parser.parse_args()
    if args.output.exists() or (args.blind_packet is not None and args.blind_packet.exists()):
        raise FileExistsError("Use a new output path.")
    data = args.data.read_bytes()
    if hashlib.sha256(data).hexdigest() != EXPECTED_DEV_SHA256:
        raise ValueError("Unexpected benchmark data.")
    report_bytes = args.report.read_bytes()
    report, dataset = json.loads(report_bytes), json.loads(data)
    result = analyze(report, dataset)
    result["source_sha256"] = hashlib.sha256(report_bytes).hexdigest()
    args.output.write_text(json.dumps(result, indent=2), encoding="utf-8")
    if args.blind_packet is not None:
        packet = blind_packet(report, dataset)
        packet["source_sha256"] = result["source_sha256"]
        args.blind_packet.write_text(json.dumps(packet, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
