"""Test answer generation, citation validation, and provider selection."""

import json

import pytest

from isthmus.demo import build_demo
from isthmus.generation import OpenAIAnswerProvider, generate_answer
from conftest import FakeEmbeddingProvider


class FakeAnswerProvider:
    def __init__(self, response, assessment='{"supported": true}'):
        """Initialize the fake answer and assessment responses."""
        self.response = response
        self.assessment = assessment
        self.prompt = None
        self.assessment_prompt = None

    def generate(self, prompt):
        """Return the configured JSON answer response."""
        self.prompt = json.loads(prompt)
        return self.response

    def assess(self, prompt):
        """Return the configured JSON citation assessment."""
        self.assessment_prompt = json.loads(prompt)
        return self.assessment


def test_generate_answer_resolves_citations_to_retrieved_sources():
    """Verify that generate answer resolves citations to retrieved sources."""
    pipeline = build_demo(FakeEmbeddingProvider())
    result = pipeline.query("What are the travel reimbursement rules?")
    provider = FakeAnswerProvider('{"answer": "Travel is reimbursed [S1]."}')

    answer = generate_answer(result, pipeline.index.documents, provider)

    assert answer.citations[0].chunk_id == result.context[0].id
    assert answer.citations[0].location == result.context[0].source_location
    assert provider.prompt["question"] == result.query_plan.original_query
    assert "[S1]" in provider.prompt["instruction"]
    assert provider.prompt["evidence"][0]["content"] == result.context[0].content
    assert provider.assessment_prompt["answer"] == answer.text
    assert provider.assessment_prompt["evidence"][0]["content"] == result.context[0].content


def test_generate_answer_accepts_code_fenced_json():
    pipeline = build_demo(FakeEmbeddingProvider())
    result = pipeline.query("travel reimbursement")
    provider = FakeAnswerProvider(
        '```json\n{"answer": "Travel is reimbursed [S1]."}\n```', '```\n{"supported": true}\n```'
    )
    assert generate_answer(result, pipeline.index.documents, provider).text == "Travel is reimbursed [S1]."


@pytest.mark.parametrize("assessment", [
    '{"supported": false}', '{"supported": "true"}', '{}', 'not json',
])
def test_generate_answer_rejects_failed_or_invalid_assessment(assessment):
    """Verify that generate answer rejects failed or invalid assessment."""
    pipeline = build_demo(FakeEmbeddingProvider())
    result = pipeline.query("travel reimbursement")
    provider = FakeAnswerProvider('{"answer": "Unsupported claim [S1]."}', assessment)
    with pytest.raises(ValueError, match="assessment"):
        generate_answer(result, pipeline.index.documents, provider)


@pytest.mark.parametrize("response", [
    '{"answer": "Invented source [S999]."}',
    '{"answer": "Uncited factual claim."}',
    '{"answer": "Insufficient evidence to answer the question. Travel is reimbursed."}',
    '{"answer": 123}',
    'not json',
])
def test_generate_answer_rejects_invalid_or_unverifiable_citations(response):
    """Verify that generate answer rejects invalid or unverifiable citations."""
    pipeline = build_demo(FakeEmbeddingProvider())
    result = pipeline.query("travel reimbursement")
    with pytest.raises(ValueError):
        generate_answer(result, pipeline.index.documents, FakeAnswerProvider(response))


def test_generate_answer_with_no_context_does_not_call_model():
    """Verify that generate answer with no context does not call model."""
    pipeline = build_demo(FakeEmbeddingProvider())
    result = pipeline.query("travel")
    from dataclasses import replace

    provider = FakeAnswerProvider("invalid")
    answer = generate_answer(replace(result, context=()), pipeline.index.documents, provider)
    assert "Insufficient evidence" in answer.text
    assert provider.prompt is None


def test_generate_answer_accepts_explicit_uncited_abstention():
    pipeline = build_demo(FakeEmbeddingProvider())
    result = pipeline.query("travel reimbursement")
    provider = FakeAnswerProvider('{"answer": "Insufficient evidence to answer the question."}')

    answer = generate_answer(result, pipeline.index.documents, provider)

    assert answer.text == "Insufficient evidence to answer the question."
    assert answer.citations == ()
    assert provider.assessment_prompt is None


def test_citation_assessment_only_receives_cited_passages():
    pipeline = build_demo(FakeEmbeddingProvider())
    result = pipeline.query("What are the travel reimbursement rules?")
    assert len(result.context) > 1
    provider = FakeAnswerProvider('{"answer": "Travel is reimbursed [S1]."}')

    generate_answer(result, pipeline.index.documents, provider)

    assert [item["source_id"] for item in provider.assessment_prompt["evidence"]] == ["S1"]
    assert provider.assessment_prompt["evidence"][0]["document_title"]


def test_strict_assessment_includes_uncited_context_and_limits_absence_claims():
    pipeline = build_demo(FakeEmbeddingProvider())
    result = pipeline.query("What are the travel reimbursement rules?")
    assert len(result.context) > 1
    provider = FakeAnswerProvider('{"answer": "Travel is reimbursed [S1]."}')

    generate_answer(result, pipeline.index.documents, provider, strict_evidence=True)

    assert len(provider.assessment_prompt["evidence"]) == len(result.context)
    assert "uncited qualifications" in provider.assessment_prompt["instruction"]
    assert "document-wide absence" in provider.prompt["instruction"]


def test_openai_answer_provider_uses_selected_model(monkeypatch):
    """Verify that openai answer provider uses selected model."""
    from types import SimpleNamespace

    calls = []

    class Client:
        def __init__(self, **kwargs):
            """Initialize the test double and its configured state."""
            self.chat = SimpleNamespace(completions=self)

        def create(self, **kwargs):
            """Return a configured fake response for the test request."""
            calls.append(kwargs)
            return SimpleNamespace(
                choices=[SimpleNamespace(message=SimpleNamespace(content='{"answer":"ok [S1]"}'))],
                usage=SimpleNamespace(prompt_tokens=10, completion_tokens=2),
            )

    monkeypatch.setattr("isthmus.generation.OpenAI", Client)
    monkeypatch.setenv("ISTHMUS_ANSWER_API_KEY", "test")
    provider = OpenAIAnswerProvider("my-model")
    assert provider.generate("prompt") == '{"answer":"ok [S1]"}'
    assert provider.last_usage == {"input_tokens": 10, "output_tokens": 2}
    assert provider.last_latency_ms is not None
    provider.assess("assessment")
    assert calls[0]["model"] == "my-model"
    assert "supported" in calls[1]["messages"][0]["content"]
    assert calls[1]["messages"][1]["content"] == "assessment"


def test_anthropic_answer_provider_uses_selected_model(monkeypatch):
    """Verify that anthropic answer provider uses selected model."""
    from types import SimpleNamespace
    from isthmus.generation import AnthropicAnswerProvider

    calls = []

    class Client:
        def __init__(self, **kwargs):
            """Initialize the test double and its configured state."""
            self.messages = self

        def create(self, **kwargs):
            """Return a configured fake response for the test request."""
            calls.append(kwargs)
            return SimpleNamespace(content=[SimpleNamespace(type="text", text='{"answer":"ok [S1]"}')])

    monkeypatch.setattr("isthmus.generation.Anthropic", Client)
    monkeypatch.setenv("ISTHMUS_ANSWER_API_KEY", "test")
    provider = AnthropicAnswerProvider("chosen-model")
    assert provider.generate("prompt") == '{"answer":"ok [S1]"}'
    provider.assess("assessment")
    assert calls[0]["model"] == "chosen-model"
    assert "supported" in calls[1]["system"]
    assert calls[1]["messages"][0]["content"] == "assessment"
