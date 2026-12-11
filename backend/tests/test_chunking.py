"""Tests for core/chunking.py. Run from backend/:  python -m pytest"""

import pytest

from core.chunking import PAGE_SEPARATOR, build_full_text, chunk_fixed, page_for_offset


def test_build_full_text_small_example():
    pages = [{"page": 1, "text": "abc"}, {"page": 2, "text": "de"}]
    full_text, page_starts = build_full_text(pages)
    assert full_text == "abc" + PAGE_SEPARATOR + "de"
    assert page_starts == [0, 4]


def test_every_page_found_at_its_start():
    pages = [{"page": 1, "text": "first page"}, {"page": 2, "text": ""}, {"page": 3, "text": "third"}]
    full_text, page_starts = build_full_text(pages)
    for p, start in zip(pages, page_starts):
        assert full_text[start:start + len(p["text"])] == p["text"]


def test_single_page_has_no_separator():
    full_text, page_starts = build_full_text([{"page": 1, "text": "only"}])
    assert full_text == "only"
    assert page_starts == [0]


# ---------- page_for_offset ----------
# page 1 = offsets 0..3, page 2 = 4..9, page 3 = 10+
STARTS = [0, 4, 10]


@pytest.mark.parametrize(
    "offset, expected_page",
    [
        (0, 1),    # start of document
        (2, 1),    # middle of page 1
        (3, 1),    # last char of page 1
        (4, 2),    # exactly where page 2 starts  (classic off-by-one)
        (9, 2),    # last char of page 2           (the other edge)
        (10, 3),   # exactly where page 3 starts
        (500, 3),  # far past the end -> last page, no crash
    ],
)
def test_page_for_offset(offset, expected_page):
    assert page_for_offset(offset, STARTS) == expected_page


def test_page_for_offset_rejects_negative():
    with pytest.raises(ValueError):
        page_for_offset(-1, STARTS)


def test_page_for_offset_agrees_with_build_full_text():
    pages = [{"page": 1, "text": "abc"}, {"page": 2, "text": "de"}]
    full_text, starts = build_full_text(pages)
    assert page_for_offset(full_text.index("d"), starts) == 2
    assert page_for_offset(full_text.index("c"), starts) == 1


# ---------- chunk_fixed ----------
# Three small pages so chunks cross page boundaries
PAGES = [
    {"page": 1, "text": "The cat sat on the mat."},
    {"page": 2, "text": "Dogs like to run in the park."},
    {"page": 3, "text": "Birds sing early."},
]


def test_chunk_fixed_small_example():
    full_text, starts = build_full_text([{"page": 1, "text": "abcdefghij"}])
    chunks = chunk_fixed(full_text, starts, size=4)
    assert [c.text for c in chunks] == ["abcd", "efgh", "ij"]  # last one is shorter


def test_chunks_join_back_to_full_text():
    # With no overlap, gluing all chunk texts together must give the original text
    full_text, starts = build_full_text(PAGES)
    for size in [1, 5, 10, 33, 1000]:
        chunks = chunk_fixed(full_text, starts, size=size)
        assert "".join(c.text for c in chunks) == full_text


def test_chunk_pages_are_correct():
    full_text, starts = build_full_text(PAGES)
    for c in chunk_fixed(full_text, starts, size=10):
        assert c.page == page_for_offset(c.start_char, starts)
        assert c.page_end == page_for_offset(c.end_char - 1, starts)
        assert full_text[c.start_char:c.end_char] == c.text


def test_chunk_fixed_empty_text():
    assert chunk_fixed("", [0], size=10) == []


@pytest.mark.parametrize("size, overlap", [(0, 0), (10, -1), (10, 10), (10, 20)])
def test_chunk_fixed_rejects_bad_settings(size, overlap):
    with pytest.raises(ValueError):
        chunk_fixed("some text", [0], size=size, overlap=overlap)


# ---------- overlap ----------
def test_chunk_fixed_overlap_small_example():
    full_text, starts = build_full_text([{"page": 1, "text": "abcdefghij"}])
    chunks = chunk_fixed(full_text, starts, size=4, overlap=1)
    assert [c.text for c in chunks] == ["abcd", "defg", "ghij"]


@pytest.mark.parametrize("size, overlap", [(10, 3), (20, 5), (8, 7)])
def test_each_chunk_starts_overlap_before_previous_ends(size, overlap):
    full_text, starts = build_full_text(PAGES)
    chunks = chunk_fixed(full_text, starts, size=size, overlap=overlap)
    for prev, cur in zip(chunks, chunks[1:]):
        assert cur.start_char == prev.end_char - overlap
        # and the shared characters really are the same text
        assert cur.text[:overlap] == prev.text[-overlap:]
    # nothing is lost: first chunk starts at 0, last chunk reaches the end
    assert chunks[0].start_char == 0
    assert chunks[-1].end_char == len(full_text)


def test_strategy_name():
    full_text, starts = build_full_text(PAGES)
    assert chunk_fixed(full_text, starts, size=500)[0].strategy == "fixed_500"
    assert chunk_fixed(full_text, starts, size=50, overlap=10)[0].strategy == "fixed_50_10"
