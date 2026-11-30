import json
from types import SimpleNamespace

import pytest

from evaluation.qasper_rag_comparison import (
    ARMS, citation_details, complete, judge_format, parse_judgment,
    reference_answers, retrieve, review_packet, token_f1,
)
from isthmus.models import Chunk, SearchHit


def test_reference_f1_excludes_unanswerable_and_removes_citations():
    annotations = [
        {"unanswerable": True},
        {"unanswerable": False, "yes_no": False, "extractive_spans": [], "free_form_answer": ""},
    ]
    assert reference_answers(annotations) == ["no"]
    assert token_f1("No [S1]", ["no"]) == 1
    assert token_f1("Yes [S1]", ["no"]) == 0
    assert token_f1("Anything", []) is None


def test_citations_report_unknown_identifiers():
    sources = [{"source_id": "S1"}]
    assert citation_details("Answer [S1]", sources)["format_valid"]
    assert citation_details("Answer [S1] [S2]", sources)["unknown_ids"] == ["S2"]
    assert not citation_details("Uncited answer", sources)["format_valid"]


def test_matching_uses_same_context_size_for_all_arms():
    chunks = [Chunk(str(i), str(i), "sector", text, i) for i, text in enumerate(
        ("one two three four", "five six seven"), 1
    )]
    hits = tuple(SearchHit(chunk, 0.9, i) for i, chunk in enumerate(chunks, 1))

    class Index:
        def embed_query(self, query):
            return (1.0,)

        def search_by_vector(self, vector, limit):
            return hits

        def search_hybrid(self, query, limit, query_vector, dense_hits):
            return hits

    class Pipeline:
        config = SimpleNamespace(global_top_k=30)

        def query(self, query, query_vector, global_hits):
            return SimpleNamespace(context=(chunks[1],))

    class Reranker:
        def rerank(self, query, candidates, limit):
            return tuple(reversed(candidates))

    contexts, times = retrieve(Index(), Pipeline(), Reranker(), "question")
    assert set(contexts) == set(ARMS)
    assert {sum(len(c.content.split()) for c in value) for value in contexts.values()} == {3}
    assert all(value >= 0 for value in times.values())
    assert contexts["hybrid_rerank"][0].id == chunks[1].id


def test_budget_checks_and_request_usage():
    requests = []

    def create(**kwargs):
        requests.append(kwargs)
        return SimpleNamespace(
            model=kwargs["model"], usage=SimpleNamespace(prompt_tokens=20, completion_tokens=5),
            choices=[SimpleNamespace(message=SimpleNamespace(content="answer"), finish_reason="stop")],
        )

    provider = SimpleNamespace(client=SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create))))
    with pytest.raises(RuntimeError, match="budget"):
        complete(provider, "gpt-4o-2024-08-06", "system", "prompt", 1024, 3.0, 3.0)
    with pytest.raises(RuntimeError, match="budget"):
        complete(provider, "gpt-4o-2024-08-06", "system", "prompt", 1024, 0, 0.011, judge_format())
    result = complete(provider, "gpt-4o-2024-08-06", "system", "prompt", 1024, 0, 3.0)
    assert result["usage"] == {"input_tokens": 20, "output_tokens": 5}
    assert requests[0]["max_tokens"] == 1024
    assert result["estimated_usd"] == pytest.approx((20 * 2.5 + 5 * 10) / 1_000_000)


def test_judgment_schema_and_blinded_review_do_not_expose_arm_names():
    item = {"correctness": "correct", "support": "supported", "reason": "supported"}
    judgment = {label: item for label in ("A", "B", "C", "D")}
    assert parse_judgment(json.dumps(judgment)) == judgment
    with pytest.raises(ValueError, match="four"):
        parse_judgment(json.dumps({"A": item}))
    schema = judge_format()["json_schema"]["schema"]
    assert schema["required"] == ["A", "B", "C", "D"]
    row = {
        "question_id": "q", "question": "Q?", "paper_title": "Paper",
        "answerability": "answerable", "reference_annotations": [], "judgment": True,
        "blind_order": list(ARMS),
        "arms": {
            arm: {"answer": "text [S1]", "citation": {"cited_ids": ["S1"], "unknown_ids": [], "format_valid": True},
                  "sources": [{"source_id": "S1", "content": "evidence"},
                              {"source_id": "S2", "content": "additional context"}]}
            for arm in ARMS
        },
    }
    packet = review_packet({"cases": {"q": row}})
    assert set(packet["cases"][0]["answers"]) == {"A", "B", "C", "D"}
    assert packet["cases"][0]["answers"]["A"]["cited_source_ids"] == ["S1"]
    assert len(packet["cases"][0]["answers"]["A"]["retrieved_passages"]) == 2
    assert not any(arm in json.dumps(packet) for arm in ARMS)
