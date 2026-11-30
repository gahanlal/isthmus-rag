from pathlib import Path

import pytest

from evaluation.crag_answer_qa import contexts_for_case, parse_answer, save, validate_judgment


class SmallProvider:
    provider_id = "crag-test"
    max_input_tokens = 20

    def count_tokens(self, text):
        return len(text.split())

    def embed_many(self, texts):
        return tuple((1.0, 0.0) for _ in texts)

    def embed(self, text):
        return (1.0, 0.0)


def test_contexts_are_word_matched_and_use_only_snippets():
    case = {
        "interaction_id": "id",
        "query": "What happened?",
        "search_results": [
            {"page_snippet": "A short snippet describes an event.", "page_result": "HTML must not appear."},
            {"page_snippet": "Another source describes the event differently.", "page_result": "Not evidence."},
        ],
    }
    contexts = contexts_for_case(case, SmallProvider())
    counts = [sum(len(chunk.content.split()) for chunk in chunks) for chunks in contexts.values()]
    assert counts[0] == counts[1] > 0
    assert all("HTML" not in chunk.content for chunks in contexts.values() for chunk in chunks)


def test_invalid_answer_and_judgment_are_rejected():
    with pytest.raises(ValueError, match="invalid answer"):
        parse_answer('{"answer": ""}')
    with pytest.raises(ValueError, match="blind labels"):
        validate_judgment({"A": {}})
    with pytest.raises(ValueError, match="invalid support"):
        validate_judgment({
            "A": {"correctness": "correct", "support": "unknown", "reason": "x"},
            "B": {"correctness": "correct", "support": "supported", "reason": "x"},
        })


def test_checkpoint_retries_transient_replace_denial(tmp_path, monkeypatch):
    original = Path.replace
    attempts = []

    def replace(path, target):
        attempts.append(path)
        if len(attempts) == 1:
            raise PermissionError("temporarily locked")
        return original(path, target)

    monkeypatch.setattr(Path, "replace", replace)
    monkeypatch.setattr("evaluation.crag_answer_qa.time.sleep", lambda _: None)
    target = tmp_path / "report.json"
    save(target, {"saved": True})
    assert len(attempts) == 2
    assert '"saved": true' in target.read_text(encoding="utf-8")


def test_checkpoint_surfaces_persistent_replace_denial(tmp_path, monkeypatch):
    def deny(path, target):
        raise PermissionError("locked")

    monkeypatch.setattr(Path, "replace", deny)
    monkeypatch.setattr("evaluation.crag_answer_qa.time.sleep", lambda _: None)
    with pytest.raises(PermissionError, match="locked"):
        save(tmp_path / "report.json", {"saved": True})
