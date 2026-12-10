"""Tests for core/cleaning.py, using tiny made-up strings you can check by eye.

Run from backend/:  python -m pytest
"""

from core.cleaning import clean_pages, clean_text, fix_hyphenation, remove_header


# ---------- helpers ----------

def clean(text: str, page: int = 5, words=(), hyphenated=()) -> str:
    """clean_text with an optional small vocabulary."""
    return clean_text(text, page, set(words), set(hyphenated))


# ---------- headers ----------

def test_removes_even_page_header():
    text = "4\nCHAPTER 7\n•\nTRANSFORMERS AND PRETRAINING\nreal text"
    assert remove_header(text, page=4) == "real text"


def test_removes_odd_page_header():
    text = "7.1\n•\nATTENTION\n5\nreal text"
    assert remove_header(text, page=5) == "real text"


def test_removes_exercises_header():
    text = "EXERCISES\n31\nreal text"
    assert remove_header(text, page=31) == "real text"


def test_removes_page_one_front_matter():
    text = "Speech and Language Processing.\nCopyright © 2026.\nDraft of August 19, 2026.\nCHAPTER\n7"
    assert remove_header(text, page=1) == "CHAPTER\n7"


def test_keeps_text_without_header():
    text = "just a normal first line\nand a second one"
    assert remove_header(text, page=5) == text


# ---------- characters ----------

def test_curly_quotes_become_straight():
    assert clean("we’ll say “hello”") == "we'll say \"hello\""


def test_ligature_is_expanded():
    assert clean("ﬁne") == "fine"


# ---------- line breaks and spaces ----------

def test_line_breaks_become_spaces():
    assert clean("line one\nline two") == "line one line two"


def test_repeated_spaces_are_collapsed():
    assert clean("too    many   spaces") == "too many spaces"


# ---------- hyphenation ----------

def test_split_word_is_joined():
    assert fix_hyphenation("repre-\nsentation", set(), set()) == "representation"


def test_known_hyphenated_word_keeps_hyphen():
    # "feed-forward" appears elsewhere in the document with a hyphen
    assert fix_hyphenation("feed-\nforward", set(), {"feed-forward"}) == "feed-forward"


def test_compound_of_two_real_words_keeps_hyphen():
    assert fix_hyphenation("encoder-\ndecoder", {"encoder", "decoder"}, set()) == "encoder-decoder"


def test_uppercase_continuation_keeps_hyphen():
    # a capitalised second half is usually a name, not a split word
    assert fix_hyphenation("Das-\nSarma", set(), set()) == "Das-Sarma"


# ---------- whole pipeline ----------

def test_clean_pages_end_to_end():
    pages = [
        {"page": 4, "text": "4\nCHAPTER 7\n•\nTITLE\nThe trans-\nformer uses we’ll\nattention."},
    ]
    assert clean_pages(pages) == [
        {"page": 4, "text": "The transformer uses we'll attention."},
    ]
