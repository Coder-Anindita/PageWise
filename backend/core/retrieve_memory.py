"""Find the chunks that best match a question, all in memory (no database yet)."""

import json
from pathlib import Path

import numpy as np

from core.embed import embed_query
from core.models import Chunk


def search(query: str, chunks: list[Chunk], vectors: np.ndarray, k: int = 5, embedder=None) -> list[tuple[Chunk, float]]:
    """Return the k chunks most similar to `query`, best first, as (chunk, score).

    chunks[i] and vectors[i] must belong together (row i = vector of chunk i).
    score = cosine similarity between the query vector and the chunk vector.
    """
    if len(chunks) != len(vectors):
        raise ValueError(f"{len(chunks)} chunks but {len(vectors)} vectors")
    if k <= 0:
        raise ValueError(f"k must be > 0, got {k}")
    if len(chunks) == 0:
        return []

    q = np.asarray(embed_query(query, embedder=embedder), dtype=float)
    vectors = np.asarray(vectors, dtype=float)

    # Cosine similarity of the query with EVERY chunk at once:
    #   vectors @ q                     -> dot product with each row
    #   divided by |each row| * |q|     -> same formula as core/similarity.py
    scores = (vectors @ q) / (np.linalg.norm(vectors, axis=1) * np.linalg.norm(q))

    # Indexes sorted by score, highest first; keep the first k
    # (kind="stable" so ties keep document order and results don't change between runs)
    top = np.argsort(-scores, kind="stable")[:k]
    return [(chunks[i], float(scores[i])) for i in top]


def load_chunks_and_vectors(strategy: str) -> tuple[list[Chunk], np.ndarray]:
    """Load data/chunks/<strategy>.json and the matching .npy (made by core/embed.py)."""
    folder = Path(__file__).resolve().parents[2] / "data" / "chunks"
    chunks = [Chunk(**c) for c in json.loads((folder / f"{strategy}.json").read_text(encoding="utf-8"))]
    vectors = np.load(folder / f"{strategy}.npy")
    return chunks, vectors


if __name__ == "__main__":
    # Run from backend/:  python -m core.retrieve_memory   (one tiny API call for the question)
    chunks, vectors = load_chunks_and_vectors("fixed_500")
    question = "What is multi-head attention?"
    print("Q:", question)
    for rank, (chunk, score) in enumerate(search(question, chunks, vectors, k=3), start=1):
        print(f"\n#{rank}  score {score:.3f}  page {chunk.page}  ({chunk.chunk_id})")
        print(chunk.text[:200] + "...")
