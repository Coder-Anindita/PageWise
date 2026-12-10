"""Clean raw PDF page text. The rules come from docs/notes.md ("PDF noise")."""

import re

# Typographic characters -> plain ASCII, so eval quote matching doesn't fail on ’ vs '
CHAR_MAP = {
    "‘": "'", "’": "'",    # ‘ ’
    "“": '"', "”": '"',    # “ ”
    "ﬁ": "fi", "ﬂ": "fl",  # ﬁ ﬂ ligatures
    " ": " ",                   # non-breaking space
}


def remove_header(text: str, page: int) -> str:
    """Drop the running header / front matter at the top of a page."""
    lines = text.split("\n")

    # Page 1: copyright/draft notice ends with the line "Draft of <date>."
    if page == 1:
        for i, line in enumerate(lines):
            if line.startswith("Draft of"):
                return "\n".join(lines[i + 1:])
        return text

    # "4 / CHAPTER 7 / • / TITLE"   or   "7.1 / • / ATTENTION / 5"
    if "•" in lines[1:3] and str(page) in lines[:4]:
        return "\n".join(lines[4:])

    # "EXERCISES / 31"
    if len(lines) > 1 and lines[1].strip() == str(page):
        return "\n".join(lines[2:])

    return text


def build_vocab(texts: list[str]) -> tuple[set[str], set[str]]:
    """Words and hyphenated words that appear *inside* lines across the document.

    Used to decide whether a line-break hyphen is real ("instruction-tuning")
    or just a word split by the printer ("repre-sentation").
    """
    words, hyphenated = set(), set()
    for text in texts:
        text = re.sub(r"\w+-\n\w+", " ", text)  # skip the split halves themselves ("repre", "sentation")
        for line in text.split("\n"):
            words.update(w.lower() for w in re.findall(r"\w+", line))
            hyphenated.update(h.lower() for h in re.findall(r"\w+-\w+", line))
    return words, hyphenated


def fix_hyphenation(text: str, words: set[str], hyphenated: set[str]) -> str:
    """Rejoin words split across lines: 'repre-\\nsentation' -> 'representation'."""

    def join(match: re.Match) -> str:
        left, right = match.group(1), match.group(2)
        if f"{left}-{right}".lower() in hyphenated:  # seen elsewhere with a hyphen -> keep it
            return f"{left}-{right}"
        if (left + right).lower() in words:          # seen elsewhere as one word -> join
            return left + right
        if len(left) > 2 and left.lower() in words and right.lower() in words:
            return f"{left}-{right}"                 # both halves are real words -> compound
        if right[0].islower():                       # unknown: lowercase continuation -> join
            return left + right
        return f"{left}-{right}"                     # e.g. "GPT-\n4" -> keep hyphen

    return re.sub(r"(\w+)-\n(\w+)", join, text)


def clean_text(text: str, page: int, words: set[str], hyphenated: set[str]) -> str:
    text = remove_header(text, page)                          # 1. header / front matter
    for bad, good in CHAR_MAP.items():                        # 2. quotes, ligatures
        text = text.replace(bad, good)
    text = fix_hyphenation(text, words, hyphenated)           # 3. split words
    text = text.replace("\n", " ")                            # 4. line breaks -> spaces
    text = re.sub(r"[ \t]+", " ", text).strip()               # 5. collapse spaces
    return text


def clean_pages(pages: list[dict]) -> list[dict]:
    """Clean every page. Takes and returns [{"page": n, "text": ...}, ...]."""
    words, hyphenated = build_vocab([p["text"] for p in pages])
    return [
        {"page": p["page"], "text": clean_text(p["text"], p["page"], words, hyphenated)}
        for p in pages
    ]


if __name__ == "__main__":
    # Run from backend/:  python -m core.cleaning
    from pathlib import Path
    from core.loader import load_pdf

    project_root = Path(__file__).resolve().parents[2]
    raw = load_pdf(project_root / "data" / "Book_on_llms.pdf")
    clean = clean_pages(raw)

    print("=== PAGE 5 BEFORE ===\n", raw[4]["text"][:500])
    print("\n=== PAGE 5 AFTER ===\n", clean[4]["text"][:500])
