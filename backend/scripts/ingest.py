"""Put a document into Qdrant: load -> clean -> chunk -> embed -> upsert.

Run from backend/:
    python -m scripts.ingest --strategy fixed_500
    python -m scripts.ingest --strategy fixed_1000_150     (size 1000, overlap 150)

Safe to run again: the same chunks overwrite themselves, so the count doesn't grow.
"""

import argparse
from pathlib import Path

from core.chunking import build_full_text, chunk_fixed, save_chunks
from core.cleaning import clean_pages
from core.embed import embed_chunks_file
from core.loader import load_pdf
from core.store import count_chunks, ensure_collection, get_client, upsert_chunks

PROJECT_ROOT = Path(__file__).resolve().parents[2]
PDF_PATH = PROJECT_ROOT / "data" / "Book_on_llms.pdf"


def parse_strategy(strategy: str) -> tuple[int, int]:
    """'fixed_500' -> (500, 0),  'fixed_1000_150' -> (1000, 150)."""
    parts = strategy.split("_")
    if parts[0] != "fixed" or len(parts) not in (2, 3):
        raise ValueError(f"unknown strategy {strategy!r}, expected fixed_<size> or fixed_<size>_<overlap>")
    size = int(parts[1])
    overlap = int(parts[2]) if len(parts) == 3 else 0
    return size, overlap


def main() -> None:
    parser = argparse.ArgumentParser(description="Ingest the PDF into Qdrant")
    parser.add_argument("--strategy", default="fixed_500", help="e.g. fixed_500 or fixed_1000_150")
    args = parser.parse_args()
    size, overlap = parse_strategy(args.strategy)

    # 1. Load + clean (same steps as Stage 2)
    pages = clean_pages(load_pdf(PDF_PATH))
    print(f"loaded {len(pages)} pages")

    # 2. Chunk, and save the chunks to data/chunks/<strategy>.json
    full_text, page_starts = build_full_text(pages)
    chunks = chunk_fixed(full_text, page_starts, size=size, overlap=overlap)
    json_path = PROJECT_ROOT / "data" / "chunks" / f"{args.strategy}.json"
    save_chunks(chunks, json_path)
    print(f"made {len(chunks)} chunks")

    # 3. Embed (reuses data/chunks/<strategy>.npy if it's already there -> no API cost)
    vectors = embed_chunks_file(json_path)

    # 4. Upsert into Qdrant
    client = get_client()
    ensure_collection(client)
    upsert_chunks(client, chunks, vectors)

    # 5. Check: Qdrant should hold exactly one point per chunk for this strategy
    stored = count_chunks(client, strategy=args.strategy)
    print(f"Qdrant now has {stored} chunks for {args.strategy} (expect {len(chunks)})")


if __name__ == "__main__":
    main()
