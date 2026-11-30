"""Evaluate paragraph-level evidence retrieval on the local QASPER snapshot."""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass, replace
import hashlib
import json
from pathlib import Path
import random
import re
import statistics
import time
import unicodedata

from isthmus.embeddings import EmbeddingProvider, embed_many, token_limit
from isthmus.evaluation.baselines import BaselineResult, run_baselines
from isthmus.index import SQLiteIndex
from isthmus.ingestion import _qualifies_relationships, _split_text
from isthmus.models import Chunk, Document, QueryPlan, Relationship, RelationshipType
from isthmus.pipeline import Isthmus, PipelineConfig
from isthmus.query import understand_query


DATASET_REVISION = "06806e4608976fc2fac0a090ac425d5b2b29caf4"
DEFAULT_DATA_DIR = Path("data/benchmarks/qasper")
DEFAULT_DATABASE = Path("evaluation/results/qasper-minilm.sqlite")
DEFAULT_REPORT = Path("evaluation/results/qasper-retrieval.json")
MAX_WORDS_PER_CHUNK = 300
DOCUMENT_CHECKPOINT_SIZE = 25
EMBEDDING_BATCH_SIZE = 64
_PARAGRAPH_LOCATION = re.compile(r"section:(\d+):paragraph:(\d+)\Z")
_REVISION_PATTERN = re.compile(r"@([0-9a-f]{40})/")


@dataclass(frozen=True, slots=True)
class EvidenceLabel:
    normalized_text: str
    paragraph_ids: frozenset[tuple[int, int]]


@dataclass(frozen=True, slots=True)
class QasperQuestion:
    question_id: str
    document_id: str
    query: str
    answerability: str
    evidence_items: tuple[EvidenceLabel, ...]
    unmapped_evidence_items: int


def _normalize_text(text: str) -> str:
    """Normalize Unicode, case, and whitespace for exact evidence matching."""
    return " ".join(unicodedata.normalize("NFKC", text).casefold().split())


def load_split(data_dir: Path, split: str) -> list[dict]:
    """Read all local Arrow streams for a QASPER split without loading remote code."""
    import pyarrow.ipc as ipc

    split_dir = data_dir / split
    arrow_files = sorted(split_dir.glob("*.arrow"))
    if not arrow_files:
        raise FileNotFoundError(f"No Arrow files found for QASPER split {split}: {split_dir}")
    rows = []
    for path in arrow_files:
        with path.open("rb") as stream:
            rows.extend(ipc.open_stream(stream).read_all().to_pylist())
    return rows


def dataset_revision(data_dir: Path) -> str:
    """Return the common pinned Hugging Face revision recorded in split metadata."""
    revisions = set()
    for split in ("train", "validation", "test"):
        info_path = data_dir / split / "dataset_info.json"
        if not info_path.is_file():
            raise FileNotFoundError(f"Missing QASPER dataset metadata: {info_path}")
        info = json.loads(info_path.read_text(encoding="utf-8"))
        for source in info.get("download_checksums", {}):
            revisions.update(_REVISION_PATTERN.findall(source))
    if len(revisions) != 1:
        raise ValueError(f"Expected one pinned QASPER revision, found {sorted(revisions)}.")
    return revisions.pop()


def _paper_paragraphs(record: dict) -> tuple[tuple[str, ...], ...]:
    full_text = record.get("full_text")
    if not isinstance(full_text, dict):
        raise ValueError(f"QASPER paper {record.get('id')} has no full_text structure.")
    section_names = full_text.get("section_name") or []
    paragraphs = full_text.get("paragraphs") or []
    if len(section_names) != len(paragraphs):
        raise ValueError(f"QASPER paper {record.get('id')} has mismatched section arrays.")
    return tuple(
        tuple(text if isinstance(text, str) else "" for text in section)
        for section in paragraphs
    )


def prepare_document(
    record: dict,
    provider: EmbeddingProvider,
) -> tuple[Document, tuple[Chunk, ...], tuple[Relationship, ...]]:
    """Build ordered abstract and paragraph chunks for one QASPER paper."""
    paper_id = record.get("id")
    title = record.get("title")
    if not isinstance(paper_id, str) or not paper_id.strip():
        raise ValueError("QASPER paper id must be a non-empty string.")
    if not isinstance(title, str) or not title.strip():
        raise ValueError(f"QASPER paper {paper_id} has no title.")
    paper_id = paper_id.strip()
    title = title.strip()
    document_id = f"qasper:{paper_id}"
    abstract = record.get("abstract")
    if abstract is None:
        abstract = ""
    if not isinstance(abstract, str):
        raise ValueError(f"QASPER paper {paper_id} has an invalid abstract.")
    paragraphs = _paper_paragraphs(record)
    budget = token_limit(provider)
    chunk_specs: list[tuple[str, str, tuple[str, ...], str, str]] = []
    abstract_text = f"Title: {title}\nAbstract: {abstract}".strip()
    if abstract_text:
        for part_number, content in enumerate(
            _split_text(abstract_text, MAX_WORDS_PER_CHUNK, budget),
            start=1,
        ):
            chunk_specs.append(
                (content, "abstract", (title, "Abstract"), f"abstract:{part_number}", "abstract")
            )

    section_names = record["full_text"].get("section_name") or []
    for section_index, section_paragraphs in enumerate(paragraphs):
        section_name = section_names[section_index]
        if not isinstance(section_name, str) or not section_name.strip():
            section_name = f"Section {section_index + 1}"
        section_name = section_name.strip()
        for paragraph_index, paragraph in enumerate(section_paragraphs):
            for content in _split_text(paragraph, MAX_WORDS_PER_CHUNK, budget):
                chunk_specs.append(
                    (
                        content,
                        f"section-{section_index}",
                        (title, section_name),
                        f"section:{section_index}:paragraph:{paragraph_index}",
                        "paragraph",
                    )
                )
    if not chunk_specs:
        raise ValueError(f"QASPER paper {paper_id} has no extractable text.")

    document = Document(
        id=document_id,
        title=title,
        sector_id="qasper",
        revision_id=_document_revision(record, provider, paragraphs),
    )
    chunks = tuple(
        Chunk(
            id=f"{document_id}:c{sequence_number}",
            document_id=document_id,
            sector_id="qasper",
            content=content,
            sequence_number=sequence_number,
            section_id=section_id,
            heading_path=heading_path,
            source_location=source_location,
            chunk_type=chunk_type,
        )
        for sequence_number, (
            content,
            section_id,
            heading_path,
            source_location,
            chunk_type,
        ) in enumerate(chunk_specs, start=1)
    )
    relationships = []
    for previous, following in zip(chunks, chunks[1:]):
        relationships.extend(
            (
                Relationship(previous.id, following.id, RelationshipType.NEXT),
                Relationship(following.id, previous.id, RelationshipType.PREVIOUS),
            )
        )
    relationships.extend(_qualifies_relationships(list(chunks)))
    return document, chunks, tuple(relationships)


def _document_revision(
    record: dict,
    provider: EmbeddingProvider,
    paragraphs: tuple[tuple[str, ...], ...] | None = None,
) -> str:
    if paragraphs is None:
        paragraphs = _paper_paragraphs(record)
    payload = {
        "title": record["title"],
        "abstract": record.get("abstract") or "",
        "paragraphs": paragraphs,
        "max_words_per_chunk": MAX_WORDS_PER_CHUNK,
        "max_input_tokens": getattr(provider, "max_input_tokens", None),
    }
    return hashlib.sha256(
        json.dumps(payload, ensure_ascii=False, sort_keys=True).encode("utf-8")
    ).hexdigest()


def index_corpus(
    index: SQLiteIndex,
    records: list[dict],
    provider: EmbeddingProvider,
) -> None:
    """Index all papers in resumable groups and validate the existing snapshot."""
    records_by_id = {}
    for record in records:
        paper_id = record.get("id")
        if not isinstance(paper_id, str) or not paper_id.strip():
            raise ValueError("QASPER paper id must be a non-empty string.")
        document_id = f"qasper:{paper_id.strip()}"
        if document_id in records_by_id:
            raise ValueError(f"Duplicate QASPER paper id: {paper_id}")
        records_by_id[document_id] = record

    extras = set(index.documents) - set(records_by_id)
    if extras:
        raise ValueError(
            "The database contains papers outside this QASPER snapshot; use a dedicated database."
        )
    total_new = len(records_by_id) - len(index.documents)
    persisted = 0
    pending: list[tuple[Document, tuple[Chunk, ...], tuple[Relationship, ...]]] = []

    def persist_pending() -> None:
        nonlocal persisted
        if not pending:
            return
        flat_chunks = [chunk for _, chunks, _ in pending for chunk in chunks]
        for start in range(0, len(flat_chunks), EMBEDDING_BATCH_SIZE):
            batch = flat_chunks[start:start + EMBEDDING_BATCH_SIZE]
            embeddings = embed_many(provider, [chunk.content for chunk in batch])
            flat_chunks[start:start + len(batch)] = [
                replace(chunk, embedding=embedding)
                for chunk, embedding in zip(batch, embeddings)
            ]
        embedded_by_id = {chunk.id: chunk for chunk in flat_chunks}
        for document, chunks, relationships in pending:
            index.add_document(
                document,
                tuple(embedded_by_id[chunk.id] for chunk in chunks),
                relationships,
            )
            persisted += 1
            if persisted % DOCUMENT_CHECKPOINT_SIZE == 0 or persisted == total_new:
                print(f"Persisted {persisted}/{total_new} new QASPER papers", flush=True)
        pending.clear()

    for number, (document_id, record) in enumerate(records_by_id.items(), start=1):
        if document_id in index.documents:
            existing = index.documents[document_id]
            if (
                existing.title != record["title"].strip()
                or existing.revision_id != _document_revision(record, provider)
            ):
                raise ValueError(
                    f"Stored QASPER paper {document_id} differs from current data or chunking; "
                    "use a new database."
                )
            continue
        pending.append(prepare_document(record, provider))
        if number % 100 == 0:
            print(f"Prepared {number}/{len(records_by_id)} QASPER papers", flush=True)
        if len(pending) >= DOCUMENT_CHECKPOINT_SIZE:
            persist_pending()
    persist_pending()
    if set(index.documents) != set(records_by_id):
        raise ValueError("The indexed papers do not match the QASPER snapshot.")


def build_questions(record: dict) -> tuple[QasperQuestion, ...]:
    """Map answerable annotations to exact-normalized evidence paragraphs."""
    paper_id = record["id"]
    document_id = f"qasper:{paper_id}"
    paragraphs = _paper_paragraphs(record)
    paragraph_matches: dict[str, set[tuple[int, int]]] = defaultdict(set)
    for section_index, section in enumerate(paragraphs):
        for paragraph_index, paragraph in enumerate(section):
            paragraph_matches[_normalize_text(paragraph)].add(
                (section_index, paragraph_index)
            )

    qas = record.get("qas")
    if not isinstance(qas, dict):
        raise ValueError(f"QASPER paper {paper_id} has invalid qas data.")
    questions = qas.get("question") or []
    question_ids = qas.get("question_id") or []
    answer_wrappers = qas.get("answers") or []
    if not (len(questions) == len(question_ids) == len(answer_wrappers)):
        raise ValueError(f"QASPER paper {paper_id} has mismatched question arrays.")

    result = []
    for question_id, query, wrapper in zip(question_ids, questions, answer_wrappers):
        if not isinstance(question_id, str) or not question_id.strip():
            raise ValueError(f"QASPER paper {paper_id} has an invalid question id.")
        if not isinstance(query, str) or not query.strip():
            raise ValueError(f"QASPER question {question_id} has no query text.")
        if not isinstance(wrapper, dict):
            raise ValueError(f"QASPER question {question_id} has an invalid answer wrapper.")
        annotations = wrapper.get("answer") or ()
        states = [annotation.get("unanswerable") for annotation in annotations]
        if any(not isinstance(state, bool) for state in states):
            raise ValueError(f"QASPER question {question_id} has invalid answerability labels.")
        has_answerable = any(state is False for state in states)
        has_unanswerable = any(state is True for state in states)
        answerability = (
            "mixed" if has_answerable and has_unanswerable
            else "answerable" if has_answerable
            else "unanswerable" if states
            else "unknown"
        )

        evidence_by_text: dict[str, set[tuple[int, int]]] = defaultdict(set)
        unmapped = 0
        for annotation in annotations:
            if annotation["unanswerable"]:
                continue
            evidence_texts = annotation.get("evidence") or ()
            for evidence_text in evidence_texts:
                if not isinstance(evidence_text, str):
                    raise ValueError(f"QASPER question {question_id} has invalid evidence text.")
                normalized = _normalize_text(evidence_text)
                matches = paragraph_matches.get(normalized, set()) if normalized else set()
                if not matches:
                    unmapped += 1
                    continue
                evidence_by_text[normalized].update(matches)
        evidence_items = tuple(
            EvidenceLabel(text, frozenset(paragraph_ids))
            for text, paragraph_ids in sorted(evidence_by_text.items())
        )
        result.append(
            QasperQuestion(
                question_id=question_id.strip(),
                document_id=document_id,
                query=query.strip(),
                answerability=answerability,
                evidence_items=evidence_items,
                unmapped_evidence_items=unmapped,
            )
        )
    return tuple(result)


def _paragraph_chunks(
    index: SQLiteIndex,
) -> dict[str, dict[tuple[int, int], frozenset[str]]]:
    result: dict[str, dict[tuple[int, int], set[str]]] = defaultdict(
        lambda: defaultdict(set)
    )
    for chunk in index.chunks.values():
        match = _PARAGRAPH_LOCATION.fullmatch(chunk.source_location)
        if match:
            result[chunk.document_id][
                (int(match.group(1)), int(match.group(2)))
            ].add(chunk.id)
    return {
        document_id: {
            location: frozenset(chunk_ids)
            for location, chunk_ids in paragraphs.items()
        }
        for document_id, paragraphs in result.items()
    }


def _score_result(
    question: QasperQuestion,
    result: BaselineResult,
    paragraph_chunk_ids: dict[tuple[int, int], frozenset[str]],
    *,
    context_size_matched: bool,
) -> dict:
    retrieved_ids = {chunk.id for chunk in result.chunks}
    retrieved_docs = set(result.document_ids)
    retrieved_text = _normalize_text(
        " ".join(
            chunk.content
            for chunk in sorted(result.chunks, key=lambda item: (item.document_id, item.sequence_number))
        )
    )
    mapped_items = [
        item for item in question.evidence_items
        if all(paragraph_id in paragraph_chunk_ids for paragraph_id in item.paragraph_ids)
    ]
    recalled_items = [
        item for item in mapped_items
        if item.normalized_text in retrieved_text
    ]
    labeled_paragraphs = set().union(
        *(item.paragraph_ids for item in mapped_items)
    ) if mapped_items else set()
    retrieved_paragraphs = {
        paragraph_id for paragraph_id in labeled_paragraphs
        if paragraph_chunk_ids[paragraph_id] & retrieved_ids
    }
    complete_paragraphs = {
        paragraph_id for paragraph_id in labeled_paragraphs
        if paragraph_chunk_ids[paragraph_id] <= retrieved_ids
    }
    complete_evidence_set = bool(mapped_items) and len(recalled_items) == len(mapped_items)
    context_words = sum(len(chunk.content.split()) for chunk in result.chunks)
    gold_words = sum(len(item.normalized_text.split()) for item in mapped_items)
    recovered_words = sum(len(item.normalized_text.split()) for item in recalled_items)
    overlap = int(question.document_id in retrieved_docs)
    document_precision = overlap / len(retrieved_docs) if retrieved_docs else 0.0
    document_recall = float(overlap)
    document_f1 = (
        2 * document_precision * document_recall / (document_precision + document_recall)
        if document_precision + document_recall else 0.0
    )
    return {
        "question_id": question.question_id,
        "answerability": question.answerability,
        "baseline": result.name,
        "context_size_matched": context_size_matched,
        "evidence_items": len(mapped_items),
        "evidence_item_recall": len(recalled_items) / len(mapped_items) if mapped_items else None,
        "complete_evidence_set": float(complete_evidence_set) if mapped_items else None,
        "evidence_paragraph_hit_recall": (
            len(retrieved_paragraphs) / len(labeled_paragraphs)
            if labeled_paragraphs else None
        ),
        "complete_evidence_paragraph_recall": (
            len(complete_paragraphs) / len(labeled_paragraphs)
            if labeled_paragraphs else None
        ),
        "gold_evidence_word_precision": recovered_words / context_words if context_words else 0.0,
        "gold_evidence_word_recall": recovered_words / gold_words if gold_words else 0.0,
        "gold_evidence_words_per_1000_context_words": (
            recovered_words / context_words * 1000 if context_words else 0.0
        ),
        "document_hit": float(overlap),
        "document_precision": document_precision,
        "document_recall": document_recall,
        "document_f1": document_f1,
        "chunks_retrieved": len(retrieved_ids),
        "context_words": context_words,
        "latency_ms": result.latency_ms,
    }


def _summarize(rows: list[dict]) -> dict[str, dict[str, float | int | None]]:
    fields = (
        "evidence_item_recall",
        "complete_evidence_set",
        "evidence_paragraph_hit_recall",
        "complete_evidence_paragraph_recall",
        "gold_evidence_word_precision",
        "gold_evidence_word_recall",
        "gold_evidence_words_per_1000_context_words",
        "document_hit",
        "document_precision",
        "document_recall",
        "document_f1",
        "chunks_retrieved",
        "context_words",
    )
    summary = {}
    for baseline in sorted({row["baseline"] for row in rows}):
        baseline_rows = [row for row in rows if row["baseline"] == baseline]
        summary[baseline] = {
            "cases": len(baseline_rows),
            **{
                field: (
                    statistics.mean(values)
                    if (values := [
                        row[field] for row in baseline_rows if row[field] is not None
                    ])
                    else None
                )
                for field in fields
            },
            "median_latency_ms": statistics.median(
                row["latency_ms"] for row in baseline_rows
            ),
        }
    return summary


def _paired_bootstrap(
    rows: list[dict],
    left_baseline: str,
    right_baseline: str,
    fields: tuple[str, ...],
    *,
    resamples: int = 10_000,
    seed: int = 20261130,
) -> dict:
    """Estimate paired mean differences and percentile confidence intervals."""
    if resamples < 2:
        raise ValueError("resamples must be at least 2.")
    by_baseline: dict[str, dict[str, dict]] = defaultdict(dict)
    for row in rows:
        by_baseline[row["baseline"]][row["question_id"]] = row
    question_ids = sorted(
        set(by_baseline[left_baseline]) & set(by_baseline[right_baseline])
    )
    if not question_ids:
        raise ValueError(
            f"No paired questions for {left_baseline!r} and {right_baseline!r}."
        )

    rng = random.Random(seed)
    metrics = {}
    for field in fields:
        differences = [
            by_baseline[left_baseline][question_id][field]
            - by_baseline[right_baseline][question_id][field]
            for question_id in question_ids
            if (
                by_baseline[left_baseline][question_id][field] is not None
                and by_baseline[right_baseline][question_id][field] is not None
            )
        ]
        if not differences:
            raise ValueError(f"No paired values for metric {field!r}.")
        sample_size = len(differences)
        bootstrap_means = [
            statistics.mean(rng.choices(differences, k=sample_size))
            for _ in range(resamples)
        ]
        lower, upper = statistics.quantiles(
            bootstrap_means,
            n=40,
            method="inclusive",
        )[0::38]
        metrics[field] = {
            "paired_cases": sample_size,
            "mean_delta": statistics.mean(differences),
            "ci95": [lower, upper],
        }
    return {
        "left_minus_right": f"{left_baseline} minus {right_baseline}",
        "paired_questions": len(question_ids),
        "resamples": resamples,
        "seed": seed,
        "metrics": metrics,
    }


def evaluate(
    index: SQLiteIndex,
    questions: tuple[QasperQuestion, ...],
    config: PipelineConfig,
    *,
    question_limit: int | None = None,
) -> tuple[list[dict], list[dict], dict]:
    """Run retrieval ablations on answerable questions with mapped evidence."""
    eligible = [
        question for question in questions
        if question.answerability in ("answerable", "mixed") and question.evidence_items
    ]
    if question_limit is not None:
        if question_limit < 1:
            raise ValueError("question_limit must be positive.")
        eligible = eligible[:question_limit]
    if not eligible:
        raise ValueError("No answerable QASPER questions have mapped evidence.")

    pipeline = Isthmus(index, config, query_planner=DeterministicPlanner())
    paragraph_chunks_by_document = _paragraph_chunks(index)
    per_case = []
    started = time.perf_counter()
    for number, question in enumerate(eligible, start=1):
        baseline_results = run_baselines(index, question.query, config, pipeline)
        paragraph_chunks = paragraph_chunks_by_document.get(question.document_id, {})
        baseline_by_name = {result.name: result for result in baseline_results}
        per_case.extend(
            _score_result(
                question,
                result,
                paragraph_chunks,
                context_size_matched=False,
            )
            for result in baseline_results
        )
        if "F: hybrid BM25 + vector" in baseline_by_name and "E: document reranking" in baseline_by_name:
            from evaluation.docugami_benchmark import match_context_words_many

            matched = match_context_words_many(
                {
                    "hybrid": baseline_by_name["F: hybrid BM25 + vector"].chunks,
                    "isthmus": baseline_by_name["E: document reranking"].chunks,
                },
                config.global_token_budget,
            )
            for key, name in (
                ("hybrid", "F: hybrid BM25 + vector (size-matched)"),
                ("isthmus", "E: document reranking (size-matched)"),
            ):
                matched_result = BaselineResult(
                    name=name,
                    chunks=matched[key],
                    document_ids=tuple(dict.fromkeys(chunk.document_id for chunk in matched[key])),
                    latency_ms=baseline_by_name[
                        "F: hybrid BM25 + vector" if key == "hybrid" else "E: document reranking"
                    ].latency_ms,
                )
                per_case.append(
                    _score_result(
                        question,
                        matched_result,
                        paragraph_chunks,
                        context_size_matched=True,
                    )
                )
        if number % 25 == 0 or number == len(eligible):
            print(f"Evaluated {number}/{len(eligible)} QASPER questions", flush=True)
    summary = _summarize(per_case)
    metadata = {
        "eligible_questions": len(eligible),
        "question_limit": question_limit,
        "evaluation_seconds": time.perf_counter() - started,
        "summary": summary,
    }
    return per_case, eligible, metadata


class DeterministicPlanner:
    def plan(self, query: str) -> QueryPlan:
        """Create the repository's deterministic query plan without an LLM call."""
        return understand_query(query)


def _question_audit(questions: tuple[QasperQuestion, ...]) -> dict:
    answerability = Counter(question.answerability for question in questions)
    categories = Counter()
    for question in questions:
        if question.answerability not in ("answerable", "mixed"):
            continue
        paragraph_ids = (
            set().union(*(item.paragraph_ids for item in question.evidence_items))
            if question.evidence_items else set()
        )
        section_ids = {section_id for section_id, _ in paragraph_ids}
        if not paragraph_ids:
            categories["no_mapped_evidence"] += 1
        elif len(paragraph_ids) == 1:
            categories["one_paragraph"] += 1
        elif len(section_ids) == 1:
            categories["multiple_paragraphs_same_section"] += 1
        else:
            categories["multiple_sections"] += 1
    return {
        "total_questions": len(questions),
        "answerability": dict(sorted(answerability.items())),
        "answerable_with_mapped_evidence": sum(
            question.answerability in ("answerable", "mixed") and bool(question.evidence_items)
            for question in questions
        ),
        "answerable_without_mapped_evidence": sum(
            question.answerability in ("answerable", "mixed") and not question.evidence_items
            for question in questions
        ),
        "unmapped_evidence_references": sum(
            question.unmapped_evidence_items for question in questions
        ),
        "evidence_paragraph_distribution": {
            "one_paragraph": categories["one_paragraph"],
            "multiple_paragraphs_same_section": categories[
                "multiple_paragraphs_same_section"
            ],
            "multiple_sections": categories["multiple_sections"],
            "no_mapped_evidence": categories["no_mapped_evidence"],
        },
    }


def main() -> None:
    """Index local QASPER papers and write a retrieval-only evaluation report."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument("--database", type=Path, default=DEFAULT_DATABASE)
    parser.add_argument("--report", type=Path, default=DEFAULT_REPORT)
    parser.add_argument(
        "--evaluation-split",
        choices=("validation", "test"),
        default="test",
        help="Evaluate one split; keep test for the final held-out result.",
    )
    parser.add_argument(
        "--embedding-model",
        default="sentence-transformers/all-MiniLM-L6-v2",
    )
    parser.add_argument(
        "--embedding-backend",
        choices=("transformers", "onnx"),
        default="transformers",
    )
    parser.add_argument(
        "--execution-provider",
        choices=("cpu", "directml"),
        default="cpu",
    )
    parser.add_argument(
        "--question-limit",
        type=int,
        help="Evaluate only the first N eligible questions (intended for smoke tests).",
    )
    parser.add_argument("--global-top-k", type=int, default=30)
    parser.add_argument("--candidate-document-pool", type=int, default=5)
    parser.add_argument("--fallback-document-pool", type=int, default=10)
    parser.add_argument("--max-selected-documents", type=int, default=5)
    parser.add_argument(
        "--document-selection-policy",
        choices=("fixed_target", "marginal_coverage", "retrieval_rank"),
        default="marginal_coverage",
    )
    parser.add_argument(
        "--context-selection-policy",
        choices=("marginal_gain", "marginal_gain_per_token"),
        default="marginal_gain",
    )
    args = parser.parse_args()

    if args.question_limit is not None and args.question_limit < 1:
        parser.error("--question-limit must be positive.")
    if args.global_top_k < 1:
        parser.error("--global-top-k must be positive.")
    for option in (
        "candidate_document_pool",
        "fallback_document_pool",
        "max_selected_documents",
    ):
        if getattr(args, option) < 1:
            parser.error(f"--{option.replace('_', '-')} must be positive.")
    data_dir = args.data_dir.resolve()
    actual_revision = dataset_revision(data_dir)
    if actual_revision != DATASET_REVISION:
        raise ValueError(
            f"Expected QASPER revision {DATASET_REVISION}, found {actual_revision}."
        )
    split_rows = {
        split: load_split(data_dir, split)
        for split in ("train", "validation", "test")
    }
    corpus_by_id = {}
    for split, rows in split_rows.items():
        for record in rows:
            paper_id = record["id"]
            if paper_id in corpus_by_id:
                raise ValueError(f"QASPER paper {paper_id} occurs in multiple splits.")
            corpus_by_id[paper_id] = record
    if len(corpus_by_id) != 1585:
        raise ValueError(
            f"Expected 1,585 distinct QASPER papers, found {len(corpus_by_id)}."
        )

    if args.embedding_backend == "transformers":
        if args.execution_provider != "cpu":
            parser.error("DirectML requires --embedding-backend onnx.")
        from evaluation.docugami_benchmark import TransformersMiniLM

        provider = TransformersMiniLM(args.embedding_model)
        actual_providers = ["CPU"]
    else:
        from evaluation.docugami_benchmark import TokenAwareMiniLM

        preferred_providers = (
            ["DmlExecutionProvider", "CPUExecutionProvider"]
            if args.execution_provider == "directml"
            else ["CPUExecutionProvider"]
        )
        provider = TokenAwareMiniLM(preferred_providers=preferred_providers)
        available_providers = provider.model.ort.get_available_providers()
        unavailable = set(preferred_providers) - set(available_providers)
        if unavailable:
            raise RuntimeError(
                f"Requested ONNX providers are unavailable: {sorted(unavailable)}."
            )
        actual_providers = provider.model.model.get_providers()
        if args.execution_provider == "directml" and "DmlExecutionProvider" not in actual_providers:
            raise RuntimeError("ONNX Runtime did not initialize the DirectML provider.")
    config = PipelineConfig(
        global_top_k=args.global_top_k,
        candidate_document_pool=args.candidate_document_pool,
        fallback_document_pool=args.fallback_document_pool,
        max_selected_documents=args.max_selected_documents,
        document_selection_policy=args.document_selection_policy,
        context_selection_policy=args.context_selection_policy,
        retrieval_mode="hybrid",
    )
    evaluation_questions = tuple(
        question
        for record in split_rows[args.evaluation_split]
        for question in build_questions(record)
    )
    with SQLiteIndex(provider, args.database) as index:
        index_started = time.perf_counter()
        index_corpus(index, list(corpus_by_id.values()), provider)
        indexing_seconds = time.perf_counter() - index_started
        per_case, eligible, evaluation = evaluate(
            index,
            evaluation_questions,
            config,
            question_limit=args.question_limit,
        )
        paired_fields = (
            "document_hit",
            "evidence_item_recall",
            "complete_evidence_set",
            "evidence_paragraph_hit_recall",
            "complete_evidence_paragraph_recall",
            "gold_evidence_word_precision",
            "gold_evidence_word_recall",
            "context_words",
        )
        report = {
            "dataset": "allenai/qasper",
            "dataset_revision": actual_revision,
            "license": "CC BY 4.0",
            "corpus_splits": {
                split: {"papers": len(rows)}
                for split, rows in split_rows.items()
            },
            "evaluation_split": args.evaluation_split,
            "evaluation_questions": _question_audit(evaluation_questions),
            "embedding_model": provider.provider_id,
            "embedding_backend": args.embedding_backend,
            "execution_providers": actual_providers,
            "embedding_api_calls": 0,
            "answer_generation": "disabled; retrieval-only evaluation",
            "retrieval_mode": config.retrieval_mode,
            "global_top_k": config.global_top_k,
            "pipeline_config": asdict(config),
            "index_database": str(args.database.resolve()),
            "indexing_seconds": indexing_seconds,
            "index_documents": len(index.documents),
            "index_chunks": len(index.chunks),
            "eligible_questions_evaluated": len(eligible),
            "question_limit": args.question_limit,
            "evaluation_seconds": evaluation["evaluation_seconds"],
            "summary": evaluation["summary"],
            "paired_bootstrap": {
                "method": "paired percentile bootstrap; left minus right",
                "comparisons": {
                    "isthmus_vs_hybrid": _paired_bootstrap(
                        per_case,
                        "E: document reranking",
                        "F: hybrid BM25 + vector",
                        paired_fields,
                    ),
                    "size_matched_isthmus_vs_hybrid": _paired_bootstrap(
                        per_case,
                        "E: document reranking (size-matched)",
                        "F: hybrid BM25 + vector (size-matched)",
                        paired_fields,
                    ),
                },
            },
            "per_case": per_case,
        }
    args.report.parent.mkdir(parents=True, exist_ok=True)
    temporary_report = args.report.with_suffix(args.report.suffix + ".tmp")
    temporary_report.write_text(
        json.dumps(report, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    temporary_report.replace(args.report)
    print(json.dumps({
        "report": str(args.report),
        "index_documents": report["index_documents"],
        "index_chunks": report["index_chunks"],
        "eligible_questions_evaluated": report["eligible_questions_evaluated"],
        "summary": report["summary"],
    }, indent=2))


if __name__ == "__main__":
    main()
