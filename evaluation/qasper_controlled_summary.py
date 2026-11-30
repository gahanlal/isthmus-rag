"""Summarize controlled QASPER contexts, token usage, and generation costs."""

from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import statistics

from evaluation.qasper_controlled_qa import ARMS, MATCHED_LIMIT, MODES, NATURAL_LIMIT


def summarize(report: dict) -> dict:
    cases = report["cases"]
    if set(cases) != set(report["config"]["question_ids"]):
        raise ValueError("Answer report is incomplete.")
    if not cases:
        raise ValueError("No completed cases.")
    rows = list(cases.values())
    stats = {}
    models = Counter()
    token_usage = Counter()
    cost = 0.0
    for mode in MODES:
        stats[mode] = {}
        for arm in ARMS:
            items = []
            for row in rows:
                item = row["arms"][mode][arm]
                if "answer" not in item or not item["model"].startswith("gpt-4o-mini"):
                    raise ValueError("Missing or unexpected model response.")
                limit = row["matched_token_cap"] if mode == "matched" else NATURAL_LIMIT
                if item["evidence_tokens"] > limit:
                    raise ValueError("Evidence tokens exceed their stated cap.")
                models[item["model"]] += 1
                token_usage.update(item["usage"])
                cost += item["estimated_usd"]
                items.append(item)
            metrics = [item["retrieval"]["evidence_item_recall"] for item in items
                       if item["retrieval"]["evidence_item_recall"] is not None]
            stats[mode][arm] = {
                "cases": len(items),
                "mean_evidence_tokens": statistics.fmean(item["evidence_tokens"] for item in items),
                "mean_evidence_recall": statistics.fmean(metrics) if metrics else None,
                "evidence_cases": len(metrics),
                "gold_paper_hits": sum(item["retrieval"]["document_hit"] for item in items),
                "citation_format_valid": sum(item["citation"]["format_valid"] for item in items),
                "median_generation_ms": statistics.median(item["generation_ms"] for item in items),
            }
    if abs(cost - report["estimated_usd"]) > 1e-8:
        raise ValueError("Stored total cost differs from per-call totals.")
    matched_differences = [
        max(item["evidence_tokens"] for item in row["arms"]["matched"].values())
        - min(item["evidence_tokens"] for item in row["arms"]["matched"].values())
        for row in rows
    ]
    return {
        "cases": len(rows),
        "strata": dict(Counter(row["answerability"] for row in rows)),
        "matched_cap_max": MATCHED_LIMIT,
        "matched_token_spread_max": max(matched_differences),
        "model_requests": dict(models),
        "token_usage": dict(token_usage),
        "estimated_usd": cost,
        "contexts": stats,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--summary", type=Path, required=True)
    args = parser.parse_args()
    if args.summary.exists():
        raise FileExistsError("Use a new summary path.")
    data = args.report.read_bytes()
    result = summarize(json.loads(data))
    result["source_sha256"] = hashlib.sha256(data).hexdigest()
    args.summary.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
