"""Compare local context retrieval across evidence-grounded use cases."""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import csv
from dataclasses import asdict, replace
import hashlib
import json
from pathlib import Path
import random
import re
import statistics
import xml.etree.ElementTree as ET
import zipfile

import tiktoken

from evaluation.contract_context_analysis import paired
from evaluation.contract_context_benchmark import MODEL, build_chunks, evidence_coverage
from evaluation.contract_context_improved import MODES, annotation_overlap, contexts
from evaluation.contract_retrieval_only import ARMS
from evaluation.crag_answer_qa import save
from evaluation.docugami_benchmark import TokenAwareMiniLM
from evaluation.qasper_controlled_qa import clip_context, evidence_tokens
from evaluation.qasper_rag_comparison import sources
from isthmus.context import budget_neighborhoods
from isthmus.index import InMemoryIndex
from isthmus.ingestion import _qualifies_relationships
from isthmus.models import Chunk, Document, Relationship, RelationshipType
from isthmus.pipeline import PipelineConfig
from isthmus.query import understand_query


SEED = 20261207
SAMPLE_SIZE = 80
REGULATORY_SAMPLE_SIZE = 12
REGULATORY_DOCUMENTS = Path("data/benchmarks/obliqa/documents.zip")
REGULATORY_DOCUMENTS_SHA256 = "7f31af52e9bfacabfbe1f73c5bbd860afd93dd2aab72f05cb0608dd39ea1205d"
DATASETS = {
    "privacy": Path("data/benchmarks/privacyqa/policy_test_data.csv"),
    "finance": Path("data/benchmarks/finqa/test.json"),
    "technical": Path("data/benchmarks/techqa-rag/train.json"),
    "regulatory": Path("data/benchmarks/obliqa/test.json"),
    "medical": Path("data/benchmarks/medquad/medquad.zip"),
}
EXPECTED_SHA256 = {
    "privacy": "3822409246bfc733cdb17bb7bea85a92d906d76dae48763350c3306ee24a924a",
    "finance": "831dbfb2e785dbc227f895ce3f24046433467aec67b09db2bd6ac7692a8a30dc",
    "technical": "69d97231509482ed6bd5ec1c4bc0607acb82a88d11169eb8383592d0ca8b93c7",
    "regulatory": "ce04fcbb2db4bdf72305819d571aababa379b3522bb9a046c53c7d9168ec262f",
    "medical": "45aeef400844f3551a7862c3378cc9edf72818ef09d6c1d400f227207ee5179d",
}


def join_units(units):
    """Join source units while retaining exact character offsets."""
    pieces, offsets = [], []
    length = 0
    for unit in units:
        text = " ".join(unit.split())
        if not text:
            raise ValueError("Source evidence unit is empty.")
        if pieces:
            length += 1
        start = length
        pieces.append(text)
        length += len(text)
        offsets.append((start, length))
    return " ".join(pieces), offsets


def privacy_records(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream, delimiter="\t"))
    documents = defaultdict(dict)
    queries = defaultdict(list)
    for row in rows:
        match = re.search(r"_(\d+)$", row["SentID"])
        if not match:
            raise ValueError("PrivacyQA sentence ID lacks a numeric position.")
        position = int(match.group(1))
        existing = documents[row["DocID"]].get(position)
        if existing is not None and existing != row["Segment"]:
            raise ValueError("PrivacyQA policy sentence changed between questions.")
        documents[row["DocID"]][position] = row["Segment"]
        queries[row["QueryID"]].append((position, row))
    prepared = {}
    for document_id, sentences in documents.items():
        positions = sorted(sentences)
        if positions != list(range(len(positions))):
            raise ValueError("PrivacyQA policy sentence positions are not contiguous.")
        text, spans = join_units([sentences[position] for position in positions])
        prepared[document_id] = (text, spans)
    records = []
    for query_id, entries in queries.items():
        first = entries[0][1]
        if any(row["DocID"] != first["DocID"] or row["Query"] != first["Query"] for _, row in entries):
            raise ValueError("PrivacyQA query is inconsistent.")
        relevant = sorted({position for position, row in entries if row["Any_Relevant"] == "Relevant"})
        if relevant:
            text, spans = prepared[first["DocID"]]
            records.append({
                "id": query_id, "document_id": first["DocID"], "query": first["Query"],
                "text": text, "spans": [spans[position] for position in relevant],
            })
    return records


def finance_records(path):
    records = []
    for row in json.loads(path.read_text(encoding="utf-8")):
        table = row["table"]
        if not table:
            continue
        header = " | ".join(table[0])
        units, keys = [], []
        texts = row["pre_text"] + row["post_text"]
        for number, text in enumerate(row["pre_text"]):
            units.append(text)
            keys.append(f"text_{number}")
        for number, cells in enumerate(table):
            units.append(header if number == 0 else f"{header} | {' | '.join(cells)}")
            keys.append(f"table_{number}")
        for number, text in enumerate(row["post_text"], start=len(row["pre_text"])):
            units.append(text)
            keys.append(f"text_{number}")
        gold = row["qa"]["gold_inds"]
        for key, value in gold.items():
            kind, number = key.rsplit("_", 1)
            if kind == "text" and " ".join(texts[int(number)].split()).casefold() != " ".join(value.split()).casefold():
                raise ValueError("FinQA text evidence differs from the original report.")
            if key not in keys:
                raise ValueError("FinQA gold evidence key is missing.")
        text, spans = join_units(units)
        if gold:
            records.append({
                "id": row["id"], "document_id": row["filename"], "query": row["qa"]["question"],
                "text": text, "spans": [spans[keys.index(key)] for key in gold],
            })
    return records


def technical_records(path):
    records = []
    for row in json.loads(path.read_text(encoding="utf-8")):
        if row["is_impossible"] or len(row["contexts"]) != 1 or not row["answer"].strip():
            continue
        doc = row["contexts"][0]
        answer = row["answer"].split()
        pattern = r"\s+".join(re.escape(word) for word in answer)
        matches = list(re.finditer(pattern, doc["text"], flags=re.IGNORECASE))
        if len(matches) != 1:
            continue
        match = matches[0]
        records.append({
            "id": row["id"], "document_id": doc["filename"], "query": row["question"],
            "text": doc["text"], "spans": [(match.start(), match.end())],
        })
    return records


def regulatory_records(path, documents_path=REGULATORY_DOCUMENTS):
    if hashlib.sha256(documents_path.read_bytes()).hexdigest() != REGULATORY_DOCUMENTS_SHA256:
        raise ValueError("Unexpected regulatory document archive hash.")
    documents = {}
    with zipfile.ZipFile(documents_path) as archive:
        for name in archive.namelist():
            if name.startswith("StructuredRegulatoryDocuments/") and name.endswith(".json"):
                document_id = int(Path(name).stem)
                passages = json.loads(archive.read(name))
                if sum(len(passage["Passage"].split()) for passage in passages) > 4000:
                    continue
                nonempty = [passage for passage in passages if passage["Passage"].strip()]
                text, spans = join_units([passage["Passage"] for passage in nonempty])
                ids = [passage["ID"] for passage in nonempty]
                if len(ids) != len(set(ids)):
                    raise ValueError("Duplicate regulatory passage IDs.")
                documents[document_id] = (text, dict(zip(ids, spans)), {p["ID"]: p["Passage"] for p in nonempty})
    records = []
    for row in json.loads(path.read_text(encoding="utf-8")):
        document_ids = {passage["DocumentID"] for passage in row["Passages"]}
        if len(document_ids) != 1:
            continue
        document_id = next(iter(document_ids))
        if document_id not in documents:
            continue
        text, offsets, originals = documents[document_id]
        for passage in row["Passages"]:
            if originals.get(passage["ID"]) != passage["Passage"]:
                raise ValueError("Regulatory evidence differs from the original document.")
        records.append({
            "id": row["QuestionID"], "document_id": str(document_id), "query": row["Question"],
            "text": text, "spans": [offsets[passage["ID"]] for passage in row["Passages"]],
        })
    return records


def medical_records(path):
    records = []
    with zipfile.ZipFile(path) as archive:
        for name in sorted(archive.namelist()):
            if not name.startswith("MedQuAD-master/5_NIDDK_QA/") or not name.endswith(".xml"):
                continue
            document = ET.fromstring(archive.read(name))
            pairs = []
            for pair in document.findall(".//QAPair"):
                question, answer = pair.find("Question"), pair.find("Answer")
                if question is None or answer is None:
                    continue
                query = " ".join("".join(question.itertext()).split())
                response = " ".join("".join(answer.itertext()).split())
                if query and response:
                    pairs.append((question.attrib["qid"], query, response))
            if len(pairs) < 2:
                continue
            text, spans = join_units([part for _, query, answer in pairs for part in (query, answer)])
            records.extend({
                "id": identifier, "document_id": document.attrib["id"], "query": query,
                "text": text, "spans": [spans[2 * number + 1]],
            } for number, (identifier, query, _) in enumerate(pairs))
    return records


def sample_records(records, domain, counter):
    eligible = [record for record in records if counter(record["query"]) <= 256]
    rng = random.Random(SEED)
    rng.shuffle(eligible)
    selected, used, counts = [], set(), Counter()
    for record in eligible:
        if any(counter(requirement.description) > 256 for requirement in understand_query(record["query"]).requirements):
            continue
        document_id = record["document_id"]
        if domain == "privacy":
            if counts[document_id] >= 10:
                continue
        elif domain != "regulatory" and document_id in used:
            continue
        selected.append(record)
        used.add(document_id)
        counts[document_id] += 1
        if len(selected) == (REGULATORY_SAMPLE_SIZE if domain == "regulatory" else SAMPLE_SIZE):
            break
    if len(selected) != (REGULATORY_SAMPLE_SIZE if domain == "regulatory" else SAMPLE_SIZE):
        raise ValueError(f"Not enough eligible distinct {domain} examples.")
    if domain == "privacy" and len(counts) != 8:
        raise ValueError("PrivacyQA sample must cover all eight policies.")
    return selected


def index_document(document_id, chunks, provider):
    edges = []
    for left, right in zip(chunks, chunks[1:]):
        edges.extend((
            Relationship(left.id, right.id, RelationshipType.NEXT),
            Relationship(right.id, left.id, RelationshipType.PREVIOUS),
        ))
    edges.extend(_qualifies_relationships(list(chunks)))
    index = InMemoryIndex(provider)
    index.add_document(Document(document_id, document_id, "evidence"), chunks, edges)
    return index


def summarize(report):
    rows = list(report["cases"].values())
    summary = {}
    for mode in MODES:
        arms = {}
        for arm in ARMS:
            items = [row["arms"][mode][arm] for row in rows]
            recalls = [item["retrieval"]["span_recall"] for item in items]
            retrieved = sum(item["annotation_overlap"]["retrieved_words"] for item in items)
            annotated = sum(item["annotation_overlap"]["annotated_overlap_words"] for item in items)
            fractions = [item["annotation_overlap"]["unannotated_word_fraction"] for item in items
                         if item["annotation_overlap"]["unannotated_word_fraction"] is not None]
            arms[arm] = {
                "cases": len(items),
                "mean_evidence_tokens": statistics.fmean(item["evidence_tokens"] for item in items),
                "mean_annotated_span_recall": statistics.fmean(recalls),
                "all_annotated_spans_recovered": sum(
                    item["retrieval"]["all_annotated_spans_recovered"] for item in items
                ),
                "mean_unannotated_word_fraction": statistics.fmean(fractions) if fractions else None,
                "unannotated_word_fraction_micro": 1 - annotated / retrieved if retrieved else None,
                "complete_documents": sum(item["retrieval"]["complete_document"] for item in items),
            }
        comparisons = {}
        for other in ARMS:
            if other == "budgeted_qualifiers":
                continue
            comparisons[other] = {}
            for metric, field in (("span_recall", "retrieval"), ("unannotated_word_fraction", "annotation_overlap")):
                pairs = [(row["arms"][mode]["budgeted_qualifiers"][field][metric],
                          row["arms"][mode][other][field][metric]) for row in rows]
                pairs = [(a, b) for a, b in pairs if a is not None and b is not None]
                comparisons[other][metric] = paired([a for a, _ in pairs], [b for _, b in pairs]) if pairs else None
        summary[mode] = {"arms": arms, "paired_vs_budgeted_qualifiers": comparisons}
    return summary


def verify(report, records, counter):
    expected = {record["id"]: record for record in records}
    sample_size = REGULATORY_SAMPLE_SIZE if report["config"]["domain"] == "regulatory" else SAMPLE_SIZE
    if set(expected) != set(report["cases"]) or len(expected) != sample_size:
        raise ValueError("Incomplete or duplicated case selection.")
    encoding = tiktoken.encoding_for_model(MODEL)
    for identifier, record in expected.items():
        row = report["cases"][identifier]
        if (row["document_id"] != record["document_id"] or row["query"] != record["query"]
                or row["document_sha256"] != hashlib.sha256(record["text"].encode("utf-8")).hexdigest()
                or row["gold_spans"] != [list(span) for span in record["spans"]]):
            raise ValueError("Saved case does not match the dataset.")
        original_chunks, offsets = build_chunks(record["text"], record["document_id"], counter)
        originals = {chunk.id: chunk for chunk in original_chunks}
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
                chunks, seen = [], set()
                for position, source in enumerate(item["sources"], 1):
                    identifier = source["chunk_id"]
                    original = originals.get(identifier)
                    if (original is None or identifier in seen or source["source_id"] != f"S{position}"
                            or source["document_id"] != record["document_id"]
                            or source["document_title"] != record["document_id"]
                            or source["location"] != original.source_location
                            or not source["content"].split()
                            or source["content"].split() != original.content.split()[:len(source["content"].split())]):
                        raise ValueError("Source differs from reconstructed document.")
                    seen.add(identifier)
                    chunks.append(Chunk(identifier, record["document_id"], "evidence", source["content"], 1))
                span_ids = list(range(len(record["spans"])))
                if evidence_coverage(record["text"], record["spans"], span_ids, chunks, offsets) != item["retrieval"]:
                    raise ValueError("Evidence coverage mismatch.")
                if annotation_overlap(record["text"], record["spans"], span_ids, chunks, offsets) != item["annotation_overlap"]:
                    raise ValueError("Annotation overlap mismatch.")
    if summarize(report) != report["summary"]:
        raise ValueError("Summary differs from verified cases.")
    return {"cases": len(records), "contexts": len(records) * len(MODES) * len(ARMS), "api_calls": 0}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--domain", choices=DATASETS, required=True)
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--case-limit", type=int)
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    if args.case_limit is not None and args.case_limit < 1:
        parser.error("Case limit must be positive.")
    path = DATASETS[args.domain]
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    if digest != EXPECTED_SHA256[args.domain]:
        raise ValueError("Unexpected dataset hash.")
    loaders = {"privacy": privacy_records, "finance": finance_records, "technical": technical_records,
               "regulatory": regulatory_records, "medical": medical_records}
    provider = TokenAwareMiniLM(preferred_providers=["CPUExecutionProvider"])
    records = sample_records(loaders[args.domain](path), args.domain, provider.count_tokens)
    config = json.loads(json.dumps({
        "domain": args.domain, "data_sha256": digest, "seed": SEED, "cases": [record["id"] for record in records],
        "sample_size": len(records), "modes": MODES, "arms": ARMS, "model_calls": 0,
        **({"source_documents_sha256": REGULATORY_DOCUMENTS_SHA256,
            "sampling_limit": "single document; source document at most 4000 words"}
           if args.domain == "regulatory" else {}),
        "pipeline": asdict(PipelineConfig(global_top_k=3)),
        "budget_scope": "tiktoken count of serialized evidence JSON including metadata",
        "noise_proxy": "fraction of retrieved words outside annotated evidence; not necessarily irrelevant",
    }))
    if args.verify:
        report = json.loads(args.report.read_text(encoding="utf-8"))
        if report["config"] != config:
            raise ValueError("Report configuration changed.")
        print(json.dumps(verify(report, records, provider.count_tokens), indent=2))
        return
    if args.report.exists():
        report = json.loads(args.report.read_text(encoding="utf-8"))
        if report["config"] != config:
            raise ValueError("Report configuration changed.")
    else:
        report = {"config": config, "cases": {}}
    encoding = tiktoken.encoding_for_model(MODEL)
    indexes = {}
    for number, record in enumerate(records[:args.case_limit], 1):
        if record["id"] in report["cases"]:
            continue
        document_id = record["document_id"]
        if document_id not in indexes:
            chunks, offsets = build_chunks(record["text"], document_id, provider.count_tokens)
            chunks = tuple(replace(chunk, sector_id="evidence") for chunk in chunks)
            indexes[document_id] = (index_document(document_id, chunks, provider), offsets)
        index, offsets = indexes[document_id]
        options = contexts(index, record["query"])
        options["single"] = options["hybrid"][:1]
        span_ids = list(range(len(record["spans"])))
        row = {
            "document_id": document_id, "query": record["query"],
            "document_sha256": hashlib.sha256(record["text"].encode("utf-8")).hexdigest(),
            "gold_spans": record["spans"], "arms": {},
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
                    "retrieval": evidence_coverage(record["text"], record["spans"], span_ids, context, offsets),
                    "annotation_overlap": annotation_overlap(record["text"], record["spans"], span_ids, context, offsets),
                }
        report["cases"][record["id"]] = row
        save(args.report, report)
        print(f"{args.domain}: {number}/{len(records)}; no API calls", flush=True)
    if len(report["cases"]) == len(records):
        report["summary"] = summarize(report)
    save(args.report, report)


if __name__ == "__main__":
    main()
