"""Create a blind review packet and summarize assistant-authored QA labels."""

from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import random

from evaluation.qasper_controlled_qa import ARMS, MODES


SEED = 20261204
LABELS = ("A", "B", "C", "D")
CORRECTNESS = {"correct", "partial", "incorrect", "abstained", "indeterminate"}
SUPPORT = {"supported", "unsupported", "abstained", "indeterminate"}


def blind_order(identifier: str, mode: str) -> list[str]:
    order = list(ARMS)
    random.Random(f"{SEED}:{identifier}:{mode}").shuffle(order)
    return order


def select_reviews(cases: dict) -> list[tuple[str, str]]:
    selected = [(identifier, "matched") for identifier in sorted(cases)]
    rng = random.Random(SEED)
    for category, count in (("answerable", 2), ("mixed", 1), ("unanswerable", 1)):
        identifiers = sorted(key for key, row in cases.items() if row["answerability"] == category)
        if len(identifiers) < count:
            raise ValueError(f"Not enough {category} cases for review.")
        selected.extend((identifier, "natural") for identifier in rng.sample(identifiers, count))
    return selected


def packet(report: dict) -> dict:
    if set(report["config"]["question_ids"]) != set(report["cases"]):
        raise ValueError("Answer report is incomplete.")
    rows = []
    for identifier, mode in select_reviews(report["cases"]):
        case = report["cases"][identifier]
        if any(arm not in case["arms"].get(mode, {}) or "answer" not in case["arms"][mode][arm] for arm in ARMS):
            raise ValueError(f"Missing answers for {identifier}/{mode}.")
        answers = {}
        for label, arm in zip(LABELS, blind_order(identifier, mode)):
            item = case["arms"][mode][arm]
            cited = set(item["citation"]["cited_ids"])
            answers[label] = {
                "answer": item["answer"],
                "unknown_citations": item["citation"]["unknown_ids"],
                "cited_sources": [source for source in item["sources"] if source["source_id"] in cited],
            }
        rows.append({
            "question_id": identifier, "mode": mode, "question": case["question"],
            "answerability": case["answerability"], "reference_paper": case["paper_title"],
            "reference_annotations": case["reference_annotations"], "answers": answers,
        })
    return {
        "reviewer": "Assistant; not an independent human reviewer.",
        "method": "Blind per-question arm labels. Judge reference agreement separately from support in cited passages. QASPER unanswerability is scoped to the reference paper, not the whole corpus.",
        "natural_sample_seed": SEED,
        "cases": rows,
    }


def summarize(report: dict, reviews: dict) -> dict:
    expected = set(select_reviews(report["cases"]))
    labels = reviews["cases"]
    keys = [(row["question_id"], row["mode"]) for row in labels]
    if len(keys) != len(set(keys)) or set(keys) != expected:
        raise ValueError("Review cases differ from the frozen review sample.")
    counts = {mode: {arm: {"correctness": Counter(), "support": Counter()} for arm in ARMS} for mode in MODES}
    pairs = {mode: {arm: Counter() for arm in ARMS if arm != "isthmus"} for mode in MODES}
    for row in labels:
        identifier, mode = row["question_id"], row["mode"]
        if set(row["labels"]) != set(LABELS):
            raise ValueError(f"Expected four blinded labels for {identifier}/{mode}.")
        by_arm = {}
        for label, arm in zip(LABELS, blind_order(identifier, mode)):
            value = row["labels"][label]
            if value.get("correctness") not in CORRECTNESS or value.get("support") not in SUPPORT:
                raise ValueError(f"Invalid review label for {identifier}/{mode}/{label}.")
            if not isinstance(value.get("reason"), str) or not value["reason"].strip():
                raise ValueError("Every review label needs a reason.")
            if report["cases"][identifier]["answerability"] == "unanswerable" and value["correctness"] != "indeterminate":
                raise ValueError("Paper-scoped unanswerable questions must be correctness-indeterminate.")
            by_arm[arm] = value
            counts[mode][arm]["correctness"][value["correctness"]] += 1
            counts[mode][arm]["support"][value["support"]] += 1
        if report["cases"][identifier]["answerability"] == "unanswerable":
            continue
        for other in pairs[mode]:
            left = by_arm["isthmus"]["correctness"]
            right = by_arm[other]["correctness"]
            if "indeterminate" in (left, right):
                pairs[mode][other]["indeterminate"] += 1
                continue
            left_correct, right_correct = left == "correct", right == "correct"
            pairs[mode][other]["win" if left_correct and not right_correct else
                               "loss" if right_correct and not left_correct else "tie"] += 1
    return {"counts": counts, "isthmus_vs_other_full_correctness": pairs}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--packet", type=Path, required=True)
    parser.add_argument("--reviews", type=Path)
    parser.add_argument("--summary", type=Path)
    args = parser.parse_args()
    data = args.report.read_bytes()
    report = json.loads(data)
    if args.reviews is None:
        if args.packet.exists():
            raise FileExistsError("Use a new blind packet path.")
        result = packet(report)
        result["source_sha256"] = hashlib.sha256(data).hexdigest()
        args.packet.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"Prepared {len(result['cases'])} blinded case/mode reviews.")
        return
    if args.summary is None or args.summary.exists():
        raise ValueError("Provide a new summary path.")
    blind = json.loads(args.packet.read_text(encoding="utf-8"))
    if blind["source_sha256"] != hashlib.sha256(data).hexdigest():
        raise ValueError("Source report differs from the blinded packet.")
    result = summarize(report, json.loads(args.reviews.read_text(encoding="utf-8")))
    result["source_sha256"] = blind["source_sha256"]
    result["reviewer"] = "Assistant; not independent human review."
    args.summary.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
