"""Test the deterministic answer scoring used in the Excel comparison."""

import pytest

pytest.importorskip("openpyxl")

from evaluation.answer_comparison import label_match, numeric_match


@pytest.mark.parametrize("answer,reference,executed,expected", [
    ("FINAL: 14.5%", "14%", 0.14464, 1.0),
    ("FINAL: 0.1446", "14%", 0.14464, 1.0),
    ("FINAL: $1,094 million", "1094", 1094.0, 1.0),
    ("FINAL: (25)", "-25", -25.0, 1.0),
    ("FINAL: 9400", "94", 94.0, 0.0),
    ("FINAL: Yes", "yes", "yes", 1.0),
    ("The change is 94.", "94", 94.0, 0.0),
])
def test_numeric_match(answer, reference, executed, expected):
    assert numeric_match(answer, reference, executed) == expected


def test_label_match_requires_exactly_the_reference_label():
    assert label_match("Not Mentioned.", "NotMentioned") == 1.0
    assert label_match("Entailment or Contradiction", "Entailment") == 0.0
