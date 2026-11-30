import tiktoken

from evaluation.qasper_controlled_qa import clip_context, evidence_tokens, prepare_modes
from isthmus.models import Chunk, Document


def test_context_budget_counts_metadata_and_truncates_at_word_boundaries():
    encoding = tiktoken.get_encoding("o200k_base")
    documents = {"doc": Document("doc", "A descriptive title", "sector")}
    chunks = (Chunk("one", "doc", "sector", "alpha beta gamma delta epsilon " * 50, 1),)
    budget = 75

    clipped = clip_context(chunks, documents, encoding, budget)

    assert 0 < len(clipped[0].content.split()) < len(chunks[0].content.split())
    assert evidence_tokens(clipped, documents, encoding) <= budget
    assert clipped[0].content.split() == chunks[0].content.split()[:len(clipped[0].content.split())]


def test_matched_caps_include_shortest_natural_context():
    encoding = tiktoken.get_encoding("o200k_base")
    documents = {"doc": Document("doc", "Title", "sector")}
    long = (Chunk("long", "doc", "sector", "long word " * 300, 1),)
    short = (Chunk("short", "doc", "sector", "brief passage", 2),)
    contexts = {"hybrid": long, "window": long, "graph": long, "isthmus": short}

    modes, cap = prepare_modes(contexts, documents, encoding)

    assert cap == evidence_tokens(short, documents, encoding)
    assert all(evidence_tokens(chunks, documents, encoding) <= cap for chunks in modes["matched"].values())
    assert modes["natural"]["isthmus"] == short
