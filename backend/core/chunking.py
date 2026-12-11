"""Split the cleaned document into chunks."""

import bisect
import json
from pathlib import Path

from core.models import Chunk, make_chunk_id

PAGE_SEPARATOR = "\n"  # put between pages in full_text, so words from two pages don't glue together


def build_full_text(pages: list[dict]) -> tuple[str, list[int]]:
    """Join cleaned pages into one string and remember where each page starts.

    pages:  [{"page": 1, "text": "..."}, {"page": 2, "text": "..."}, ...]  (in order)
    returns (full_text, page_starts) where page_starts[i] is the offset in
    full_text where pages[i] begins.

    Example: pages "abc" (p.1) and "de" (p.2)
        full_text   = "abc\\nde"
        page_starts = [0, 4]
    """
    parts: list[str] = []
    page_starts: list[int] = []
    offset = 0
    for i, p in enumerate(pages):
        if i > 0:
            parts.append(PAGE_SEPARATOR)
            offset += len(PAGE_SEPARATOR)
        page_starts.append(offset)
        parts.append(p["text"])
        offset += len(p["text"])
    return "".join(parts), page_starts


def page_for_offset(offset: int, page_starts: list[int]) -> int:
    """Return the 1-based page number that contains character `offset`.

    It's the last page whose start is <= offset.
    bisect_right counts how many page starts are <= offset, and that count
    is exactly the 1-based page number.

    Example: page_starts = [0, 4, 10]
        offset 0..3 -> 1,  offset 4..9 -> 2,  offset 10+ -> 3
    """
    if offset < 0:
        raise ValueError(f"offset must be >= 0, got {offset}")
    return bisect.bisect_right(page_starts, offset)


def chunk_fixed(
    full_text: str,
    page_starts: list[int],
    size: int,
    overlap: int = 0,
    doc_id: str = "book",
) -> list[Chunk]:
    """Cut full_text into pieces of `size` characters.

    Each new chunk starts `overlap` characters before the previous one ended,
    so text at a boundary shows up in both chunks.
    The last chunk can be shorter than `size`.

    Example: full_text = "abcdefghij", size = 4
        overlap 0 -> "abcd", "efgh", "ij"
        overlap 1 -> "abcd", "defg", "ghij"
    """
    if size <= 0:
        raise ValueError(f"size must be > 0, got {size}")
    if overlap < 0 or overlap >= size:
        # overlap >= size would make the next chunk start at or before
        # the current one, and the loop would never finish
        raise ValueError(f"overlap must be between 0 and size-1, got {overlap}")

    # Name the strategy, e.g. "fixed_500" or "fixed_1000_150"
    strategy = f"fixed_{size}" if overlap == 0 else f"fixed_{size}_{overlap}"

    chunks: list[Chunk] = []
    start = 0
    while start < len(full_text):
        end = min(start + size, len(full_text))  # don't go past the end
        chunks.append(
            Chunk(
                chunk_id=make_chunk_id(doc_id, strategy, len(chunks)),
                doc_id=doc_id,
                strategy=strategy,
                text=full_text[start:end],
                page=page_for_offset(start, page_starts),         # page of the first char
                page_end=page_for_offset(end - 1, page_starts),   # page of the last char
                start_char=start,
                end_char=end,
            )
        )
        if end == len(full_text):
            break  # that was the last chunk
        start = end - overlap  # step back by `overlap` for the next chunk
    return chunks


def save_chunks(chunks: list[Chunk], path: Path) -> None:
    """Write chunks to a JSON file (a list of dicts), creating the folder if needed."""
    path.parent.mkdir(parents=True, exist_ok=True)
    data = [c.model_dump() for c in chunks]
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    # Run from backend/:  python -m core.chunking
    from pathlib import Path

    from core.cleaning import clean_pages
    from core.loader import load_pdf

    project_root = Path(__file__).resolve().parents[2]
    pages = clean_pages(load_pdf(project_root / "data" / "Book_on_llms.pdf"))
    full_text, page_starts = build_full_text(pages)

    print("full_text length:", len(full_text))
    print("pages:", len(page_starts))
    print("first 5 page_starts:", page_starts[:5])

    # Check: slicing full_text at page_starts gives back each page exactly
    for i, p in enumerate(pages):
        start = page_starts[i]
        assert full_text[start:start + len(p["text"])] == p["text"], f"mismatch on page {p['page']}"
    print("check passed: every page can be found again at its page_start")

    print("\npage_for_offset(0)     ->", page_for_offset(0, page_starts), " (expect 1)")
    print("page_for_offset(2000)  ->", page_for_offset(2000, page_starts), " (expect 2, page 2 starts at 1925)")
    print("page_for_offset(93000) ->", page_for_offset(93000, page_starts), "(expect 34)")

    # Baseline chunks (DECISIONS D14): fixed_500, no overlap
    chunks = chunk_fixed(full_text, page_starts, size=500)
    out_path = project_root / "data" / "chunks" / "fixed_500.json"
    save_chunks(chunks, out_path)
    print(f"\nsaved {len(chunks)} chunks to {out_path}")

    # Print the first 10 so you can read them yourself
    for c in chunks[:10]:
        print(f"\n--- {c.chunk_id}  pages {c.page}-{c.page_end}  chars {c.start_char}-{c.end_char}")
        print(c.text)
