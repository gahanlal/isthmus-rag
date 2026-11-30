from types import SimpleNamespace

import pytest

import evaluation.qasper_answer_qa as qa


def test_stratified_sample_is_deterministic(monkeypatch):
    monkeypatch.setattr(qa, "SAMPLE_COUNTS", {"answerable": 1, "mixed": 1, "unanswerable": 1})
    def annotation(unanswerable):
        return {"unanswerable": unanswerable, "evidence": []}

    record = {
        "id": "paper", "full_text": {"section_name": [], "paragraphs": []},
        "qas": {
            "question": ["a", "m", "u"], "question_id": ["a", "m", "u"],
            "answers": [
                {"answer": [annotation(False)]},
                {"answer": [annotation(False), annotation(True)]},
                {"answer": [annotation(True)]},
            ],
        },
    }
    first = qa.sample_questions([record])
    assert [question.answerability for question, _ in first] == ["answerable", "mixed", "unanswerable"]
    assert first == qa.sample_questions([record])
    assert qa.reference_annotations(first[2][1])[0]["unanswerable_from_paper"] is True


def test_qasper_judge_accepts_indeterminate_but_rejects_invalid_labels():
    item = {"correctness": "indeterminate", "support": "supported", "reason": "other source"}
    assert qa.validate_judgment({"A": item, "B": item})["A"] == item
    with pytest.raises(ValueError, match="correctness"):
        qa.validate_judgment({"A": {**item, "correctness": "unknown"}, "B": item})


def test_answer_request_has_explicit_token_budget():
    calls = []

    def create(**kwargs):
        calls.append(kwargs)
        return SimpleNamespace(
            usage=SimpleNamespace(prompt_tokens=5, completion_tokens=3),
            choices=[SimpleNamespace(message=SimpleNamespace(content='{"answer":"ok"}'))],
        )

    provider = SimpleNamespace(client=SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create))))
    raw, usage = qa.generate_bounded(provider, "question")
    assert raw == '{"answer":"ok"}'
    assert usage == {"input_tokens": 5, "output_tokens": 3}
    assert calls[0]["max_tokens"] == qa.MAX_ANSWER_TOKENS


def test_reference_audit_never_marks_unanswerable_reference_correct(tmp_path):
    question = SimpleNamespace(question_id="q", answerability="unanswerable")
    report = {"cases": {"q": {"answerability": "unanswerable", "usage": {}}}}
    qa.audit_references(report, [(question, [])], {}, None, tmp_path / "report.json")
    assert report["cases"]["q"]["reference_audit"]["hybrid"]["correctness"] == "indeterminate"
    assert report["reference_audit_summary"]["unanswerable"]["isthmus"]["indeterminate"] == 1


def test_reference_audit_validates_direct_and_wrapped_judgments():
    import json

    item = {"correctness": "incorrect", "reason": "Not the designated paper"}
    labels = {"A": item, "B": item}
    assert qa.parse_reference_judgment(json.dumps(labels)) == labels
    assert qa.parse_reference_judgment(json.dumps({"answers": labels})) == labels
    with pytest.raises(ValueError, match="exactly A and B"):
        qa.parse_reference_judgment(json.dumps({"answers": {"A": item}}))
