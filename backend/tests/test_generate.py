"""Tests for core/generate.py. Run from backend/:  python -m pytest

No LLM calls: we build Answer objects by hand and check format_context / validate_citations.
"""

from core.generate import format_context, validate_citations
from core.models import Answer, Chunk, Citation


def make_chunk(text, page, page_end=None):
    return Chunk(
        chunk_id="t:0", doc_id="t", strategy="test", text=text,
        page=page, page_end=page_end or page, start_char=0, end_char=len(text),
    )


CHUNKS = [
    make_chunk("Transformers use multiple attention heads.", page=7),
    make_chunk("The residual stream carries each token\nup through the layers.", page=8, page_end=9),
]


# ---------- format_context ----------
def test_format_context():
    assert format_context(CHUNKS) == (
        "[1] (p.7) Transformers use multiple attention heads.\n\n"
        "[2] (p.8-9) The residual stream carries each token\nup through the layers."
    )


def test_format_context_empty():
    assert format_context([]) == ""


# ---------- validate_citations ----------
def answer_with(*citations):
    return Answer(answer="...", citations=list(citations))


def test_good_citations_have_no_problems():
    answer = answer_with(
        Citation(source_id=1, quote="multiple attention heads"),
        Citation(source_id=2, quote="carries each token up through"),  # line break in chunk, space in quote
    )
    assert validate_citations(answer, CHUNKS) == []


def test_quote_matching_ignores_case():
    answer = answer_with(Citation(source_id=1, quote="TRANSFORMERS use multiple"))
    assert validate_citations(answer, CHUNKS) == []


def test_source_id_out_of_range():
    for bad_id in [0, 3, -1]:
        problems = validate_citations(answer_with(Citation(source_id=bad_id, quote="x")), CHUNKS)
        assert len(problems) == 1
        assert "does not exist" in problems[0]


def test_made_up_quote():
    problems = validate_citations(answer_with(Citation(source_id=1, quote="attention is all you need")), CHUNKS)
    assert len(problems) == 1
    assert "quote not found" in problems[0]


def test_quote_from_the_wrong_source():
    # the quote is real, but it's in source 2, not source 1
    problems = validate_citations(answer_with(Citation(source_id=1, quote="residual stream")), CHUNKS)
    assert len(problems) == 1


def test_no_citations_is_fine():
    assert validate_citations(answer_with(), CHUNKS) == []
