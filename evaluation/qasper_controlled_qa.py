"""Compare shared-hit context expansion on question-only QASPER validation QA."""

from __future__ import annotations

import argparse
from dataclasses import asdict, replace
import hashlib
import json
from pathlib import Path
import random
import time

from dotenv import load_dotenv
import tiktoken

from evaluation.crag_answer_qa import parse_answer, save
from evaluation.docugami_benchmark import DeterministicPlanner, TokenAwareMiniLM
from evaluation.qasper_answer_qa import reference_annotations
from evaluation.qasper_benchmark import (
    DATASET_REVISION, _paragraph_chunks, _score_result, build_questions,
    dataset_revision, index_corpus, load_split,
)
from evaluation.qasper_rag_comparison import citation_details, sources
from isthmus.evaluation.baselines import BaselineResult, _fixed_window
from isthmus.generation import CITATION_INSTRUCTION, OpenAIAnswerProvider, _SYSTEM_PROMPT
from isthmus.index import SQLiteIndex
from isthmus.pipeline import Isthmus, PipelineConfig


MODEL = "gpt-4o-mini-2024-07-18"
SEED = 20261203
COUNTS = {"answerable": 8, "mixed": 2, "unanswerable": 2}
ARMS = ("hybrid", "window", "graph", "isthmus")
MODES = ("matched", "natural")
MATCHED_LIMIT = 1024
NATURAL_LIMIT = 4096
ANSWER_LIMIT = 256
INPUT_RATE = 0.15
OUTPUT_RATE = 0.60


def sample_questions(records: list[dict]) -> list[tuple]:
    groups = {name: [] for name in COUNTS}
    for record in records:
        for question, wrapper in zip(build_questions(record), record["qas"]["answers"]):
            if question.answerability not in groups:
                continue
            if question.answerability != "unanswerable" and not question.evidence_items:
                continue
            groups[question.answerability].append((question, wrapper["answer"]))
    rng = random.Random(SEED)
    sample = []
    for name, count in COUNTS.items():
        candidates = sorted(groups[name], key=lambda item: item[0].question_id)
        if len(candidates) < count:
            raise ValueError(f"Not enough eligible {name} questions.")
        sample.extend(rng.sample(candidates, count))
    return sample


def evidence_tokens(chunks, documents, encoding) -> int:
    payload = json.dumps(sources(chunks, documents), ensure_ascii=False)
    return len(encoding.encode(payload))


def clip_context(chunks, documents, encoding, budget):
    """Keep ordered chunks and a final word prefix within the serialized-evidence token cap."""
    selected = []
    if evidence_tokens((), documents, encoding) > budget:
        raise ValueError("Evidence budget cannot hold an empty JSON array.")
    for chunk in chunks:
        candidate = tuple(selected + [chunk])
        if evidence_tokens(candidate, documents, encoding) <= budget:
            selected.append(chunk)
            continue
        words = chunk.content.split()
        low, high, best = 1, len(words), None
        while low <= high:
            middle = (low + high) // 2
            part = replace(chunk, content=" ".join(words[:middle]))
            if evidence_tokens(tuple(selected + [part]), documents, encoding) <= budget:
                best = part
                low = middle + 1
            else:
                high = middle - 1
        if best is not None:
            selected.append(best)
        break
    return tuple(selected)


def construct_contexts(index, pipeline, query):
    """Use one hybrid ranking for the plain, window, graph and full pipeline arms."""
    start = time.perf_counter()
    vector = index.embed_query(query)
    hits = index.search_hybrid(query, limit=pipeline.config.global_top_k, query_vector=vector)
    shared_ms = (time.perf_counter() - start) * 1000
    start = time.perf_counter()
    window = _fixed_window(index, hits)
    window_ms = (time.perf_counter() - start) * 1000
    start = time.perf_counter()
    result = pipeline.query(query, query_vector=vector, global_hits=hits)
    pipeline_ms = (time.perf_counter() - start) * 1000
    graph_ids = dict.fromkeys(
        chunk_id for package in result.evidence_packages for chunk_id in package.included_chunk_ids
    )
    contexts = {
        "hybrid": tuple(hit.chunk for hit in hits),
        "window": window,
        "graph": tuple(index.chunks[identifier] for identifier in graph_ids),
        "isthmus": result.context,
    }
    return contexts, {
        "shared_embedding_and_hybrid_ms": shared_ms,
        "window_expansion_only_ms": window_ms,
        "full_pipeline_after_shared_ms": pipeline_ms,
        "graph_context_reuses_full_pipeline_packages": True,
    }


def prepare_modes(contexts, documents, encoding):
    natural = {arm: clip_context(chunks, documents, encoding, NATURAL_LIMIT) for arm, chunks in contexts.items()}
    common_cap = min(MATCHED_LIMIT, *(evidence_tokens(chunks, documents, encoding) for chunks in natural.values()))
    matched = {arm: clip_context(chunks, documents, encoding, common_cap) for arm, chunks in natural.items()}
    return {"matched": matched, "natural": natural}, common_cap


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("data/benchmarks/qasper"))
    parser.add_argument("--database", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--max-estimated-usd", type=float, default=1.0)
    parser.add_argument("--case-limit", type=int)
    args = parser.parse_args()
    if args.max_estimated_usd <= 0 or (args.case_limit is not None and args.case_limit < 1):
        parser.error("Budget and case limit must be positive.")
    load_dotenv(".env")
    if dataset_revision(args.data_dir) != DATASET_REVISION:
        raise ValueError("Unexpected QASPER dataset revision.")
    splits = {name: load_split(args.data_dir, name) for name in ("train", "validation", "test")}
    cases = sample_questions(splits["validation"])
    if args.case_limit is not None:
        cases = cases[:args.case_limit]
    config = {
        "dataset_revision": DATASET_REVISION, "split": "validation", "seed": SEED,
        "question_ids": [question.question_id for question, _ in cases],
        "sampling": COUNTS, "case_limit": args.case_limit, "model": MODEL,
        "matched_cap": MATCHED_LIMIT, "natural_cap": NATURAL_LIMIT,
        "budget_scope": "tiktoken count of serialized evidence JSON including source metadata",
        "max_output_tokens": ANSWER_LIMIT, "temperature": 0, "max_estimated_usd": args.max_estimated_usd,
        "pricing_usd_per_million": [INPUT_RATE, OUTPUT_RATE],
        "pipeline": asdict(PipelineConfig()),
        "input_sha256": {
            str(path.relative_to(args.data_dir)): hashlib.sha256(path.read_bytes()).hexdigest()
            for name in splits for path in sorted((args.data_dir / name).glob("*.arrow"))
        },
    }
    if args.report.exists():
        report = json.loads(args.report.read_text(encoding="utf-8"))
        if report["config"] != config:
            raise ValueError("Existing report configuration differs; use a new report.")
    else:
        report = {"config": config, "cases": {}}
    encoding = tiktoken.encoding_for_model(MODEL)
    provider = TokenAwareMiniLM(preferred_providers=["CPUExecutionProvider"])
    answerer = OpenAIAnswerProvider(MODEL)
    spent = sum(
        answer["estimated_usd"]
        for row in report["cases"].values()
        for mode in row["arms"].values() for answer in mode.values() if "estimated_usd" in answer
    )
    with SQLiteIndex(provider, args.database) as index:
        index_corpus(index, [record for rows in splits.values() for record in rows], provider)
        paragraphs = _paragraph_chunks(index)
        pipeline = Isthmus(index, PipelineConfig(), query_planner=DeterministicPlanner())
        for question, annotations in cases:
            identifier = question.question_id
            row = report["cases"].setdefault(identifier, {
                "question_id": identifier, "question": question.query,
                "paper_title": index.documents[question.document_id].title,
                "gold_document_id": question.document_id, "answerability": question.answerability,
                "reference_annotations": reference_annotations(annotations), "arms": {},
            })
            if all(arm in row["arms"].get(mode, {}) and "answer" in row["arms"][mode][arm]
                   for mode in MODES for arm in ARMS):
                continue
            contexts, timing = construct_contexts(index, pipeline, question.query)
            modes, common_cap = prepare_modes(contexts, index.documents, encoding)
            row["matched_token_cap"] = common_cap
            row["retrieval_timing"] = timing
            for mode in MODES:
                row["arms"].setdefault(mode, {})
                for arm in ARMS:
                    chunks = modes[mode][arm]
                    evidence = sources(chunks, index.documents)
                    fingerprint = hashlib.sha256(json.dumps(evidence, ensure_ascii=False).encode("utf-8")).hexdigest()
                    existing = row["arms"][mode].get(arm)
                    if existing and existing["context_sha256"] != fingerprint:
                        raise ValueError(f"Context changed for {identifier}/{mode}/{arm}.")
                    if existing and "answer" in existing:
                        continue
                    if existing and "raw_response" in existing:
                        raise ValueError(f"Saved response needs inspection for {identifier}/{mode}/{arm}.")
                    result = BaselineResult(arm, chunks, tuple(dict.fromkeys(c.document_id for c in chunks)), 0.0)
                    row["arms"][mode][arm] = {
                        "sources": evidence, "context_sha256": fingerprint,
                        "evidence_tokens": evidence_tokens(chunks, index.documents, encoding),
                        "retrieval": _score_result(question, result, paragraphs.get(question.document_id, {}), context_size_matched=False),
                    }
                    save(args.report, report)
                    prompt = json.dumps({
                        "question": question.query, "evidence": evidence,
                        "instruction": f"Answer concisely using only the supplied evidence; abstain if insufficient. {CITATION_INSTRUCTION}",
                    }, ensure_ascii=False)
                    reserve = ((len(encoding.encode(prompt)) + len(encoding.encode(_SYSTEM_PROMPT)) + 100)
                               * INPUT_RATE + ANSWER_LIMIT * OUTPUT_RATE) / 1_000_000
                    if spent + reserve > args.max_estimated_usd:
                        raise RuntimeError("Estimated API cost would exceed the cap; report is resumable.")
                    started = time.perf_counter()
                    response = answerer.client.chat.completions.create(
                        model=MODEL, temperature=0, max_tokens=ANSWER_LIMIT,
                        messages=[{"role": "system", "content": _SYSTEM_PROMPT}, {"role": "user", "content": prompt}],
                    )
                    duration = (time.perf_counter() - started) * 1000
                    choice = response.choices[0]
                    if response.usage is None:
                        row["arms"][mode][arm].update({
                            "raw_response": choice.message.content, "finish_reason": choice.finish_reason,
                            "model": response.model, "usage_error": "API returned no usage.",
                        })
                        save(args.report, report)
                        raise ValueError("API did not return usage; cannot enforce the cost cap.")
                    usage = {"input_tokens": response.usage.prompt_tokens, "output_tokens": response.usage.completion_tokens}
                    cost = (usage["input_tokens"] * INPUT_RATE + usage["output_tokens"] * OUTPUT_RATE) / 1_000_000
                    spent += cost
                    row["arms"][mode][arm].update({
                        "model": response.model, "usage": usage, "estimated_usd": cost,
                        "generation_ms": duration, "raw_response": choice.message.content,
                        "finish_reason": choice.finish_reason,
                    })
                    save(args.report, report)
                    if not response.model.startswith("gpt-4o-mini"):
                        raise ValueError("API returned an unexpected model.")
                    if not choice.message.content or choice.finish_reason != "stop":
                        raise ValueError(f"Empty or truncated model response for {identifier}/{mode}/{arm}.")
                    text = parse_answer(choice.message.content)
                    row["arms"][mode][arm].update({"answer": text, "citation": citation_details(text, evidence)})
                    save(args.report, report)
            print(f"Completed {sum(all(len(v['arms'].get(mode, {})) == len(ARMS) and all('answer' in x for x in v['arms'][mode].values()) for mode in MODES) for v in report['cases'].values())}/{len(cases)}; estimated ${spent:.4f}", flush=True)
    report["estimated_usd"] = spent
    save(args.report, report)
    print(f"Finished {len(cases)} cases; estimated ${spent:.4f}.")


if __name__ == "__main__":
    main()
