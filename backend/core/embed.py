"""Turn texts into embedding vectors, in batches."""

import json
from pathlib import Path

import numpy as np
from dotenv import load_dotenv
from langchain_openai import OpenAIEmbeddings

EMBEDDING_MODEL = "text-embedding-3-small"  # DECISIONS D5: never change mid-experiment
BATCH_SIZE = 100


def embed_texts(texts: list[str], batch_size: int = BATCH_SIZE, embedder=None) -> list[list[float]]:
    """Embed every text and return one vector per text, in the same order.

    Texts are sent to the API in groups of `batch_size`, so we make a few
    calls instead of one huge one (too big for one request) or one per text (slow).

    Example: 250 texts, batch_size 100 -> 3 calls: [0:100], [100:200], [200:250]

    embedder: anything with an embed_documents(list[str]) method.
              Leave it out to use OpenAI. Tests pass a fake one so they cost nothing.
    """
    if batch_size <= 0:
        raise ValueError(f"batch_size must be > 0, got {batch_size}")
    if not texts:
        return []  # nothing to embed, don't call the API

    if embedder is None:
        load_dotenv()  # reads OPENAI_API_KEY from backend/.env
        embedder = OpenAIEmbeddings(model=EMBEDDING_MODEL)

    vectors: list[list[float]] = []
    for i in range(0, len(texts), batch_size):
        batch = texts[i:i + batch_size]                # at most batch_size texts
        vectors.extend(embedder.embed_documents(batch))  # add this batch's vectors in order

    # Safety check: every text must have exactly one vector
    if len(vectors) != len(texts):
        raise RuntimeError(f"got {len(vectors)} vectors for {len(texts)} texts")
    return vectors


def embed_query(text: str, embedder=None) -> list[float]:
    """Embed one question (same model as the chunks, otherwise scores mean nothing)."""
    if embedder is None:
        load_dotenv()
        embedder = OpenAIEmbeddings(model=EMBEDDING_MODEL)
    return embedder.embed_query(text)


def embed_chunks_file(json_path: Path, force: bool = False, embedder=None) -> np.ndarray:
    """Embed the chunks in a JSON file and save the vectors next to it as .npy.

    data/chunks/fixed_500.json -> data/chunks/fixed_500.npy
    Row i of the .npy is the vector for chunk i of the .json.

    If the .npy already exists (and has one row per chunk) it is loaded instead,
    so we don't pay to embed the same chunks again. Pass force=True to redo it.
    """
    json_path = Path(json_path)
    npy_path = json_path.with_suffix(".npy")
    chunks = json.loads(json_path.read_text(encoding="utf-8"))

    # Reuse saved vectors if they match the chunks
    if npy_path.exists() and not force:
        vectors = np.load(npy_path)
        if len(vectors) == len(chunks):
            print(f"loaded saved vectors from {npy_path.name} (no API call)")
            return vectors
        print(f"{npy_path.name} has {len(vectors)} rows but there are {len(chunks)} chunks -> embedding again")

    texts = [c["text"] for c in chunks]
    # float32 is precise enough for embeddings and uses half the space of float64
    vectors = np.array(embed_texts(texts, embedder=embedder), dtype=np.float32)
    np.save(npy_path, vectors)
    print(f"embedded {len(texts)} chunks and saved to {npy_path.name}")
    return vectors


if __name__ == "__main__":
    # Run from backend/:  python -m core.embed
    # First run calls OpenAI (a fraction of a cent); later runs just load the .npy
    project_root = Path(__file__).resolve().parents[2]
    vectors = embed_chunks_file(project_root / "data" / "chunks" / "fixed_500.json")
    print("shape:", vectors.shape, " (rows = chunks, columns = 1536)")
