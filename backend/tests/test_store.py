"""Tests for core/store.py and core/retrieve.py. Run from backend/:  python -m pytest

Uses QdrantClient(":memory:"): a throwaway Qdrant inside Python. Same calls as
Qdrant Cloud, but no server, no API key, nothing saved. Vectors are tiny (3 numbers).
"""

import numpy as np
import pytest
from qdrant_client import QdrantClient

from core.models import Chunk
from core.retrieve import retrieve
from core.retrieve_memory import search
from core.store import count_chunks, ensure_collection, point_id, upsert_chunks

# In-memory Qdrant warns that payload indexes do nothing locally; that's expected here
pytestmark = pytest.mark.filterwarnings("ignore:Payload indexes have no effect")


class FakeEmbedder:
    def __init__(self, vector):
        self.vector = vector

    def embed_query(self, text):
        return self.vector


def make_chunks(strategy, n):
    return [
        Chunk(chunk_id=f"book:{strategy}:{i}", doc_id="book", strategy=strategy, text=f"text {i}",
              page=i + 1, page_end=i + 1, start_char=i * 10, end_char=i * 10 + len(f"text {i}"))
        for i in range(n)
    ]


VECTORS = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [1.0, 1.0, 0.0]], dtype=np.float32)
QUERY = [1.0, 0.1, 0.0]  # closest to chunk 0, then chunk 2, then chunk 1


@pytest.fixture
def client():
    client = QdrantClient(":memory:")
    ensure_collection(client, size=3)
    yield client
    client.close()


def test_ensure_collection_twice_keeps_data(client):
    upsert_chunks(client, make_chunks("a", 3), VECTORS)
    ensure_collection(client, size=3)  # second call must not wipe anything
    assert count_chunks(client) == 3


def test_point_id_is_stable():
    assert point_id("book:fixed_500:0") == point_id("book:fixed_500:0")
    assert point_id("book:fixed_500:0") != point_id("book:fixed_500:1")


def test_upsert_twice_does_not_duplicate(client):
    chunks = make_chunks("a", 3)
    upsert_chunks(client, chunks, VECTORS)
    upsert_chunks(client, chunks, VECTORS)
    assert count_chunks(client) == 3


def test_upsert_in_small_batches(client):
    upsert_chunks(client, make_chunks("a", 3), VECTORS, batch_size=2)  # 2 + 1
    assert count_chunks(client) == 3


def test_upsert_rejects_mismatch(client):
    with pytest.raises(ValueError):
        upsert_chunks(client, make_chunks("a", 2), VECTORS)


def test_count_by_strategy(client):
    upsert_chunks(client, make_chunks("a", 3), VECTORS)
    upsert_chunks(client, make_chunks("b", 2), VECTORS[:2])
    assert count_chunks(client, strategy="a") == 3
    assert count_chunks(client, strategy="b") == 2
    assert count_chunks(client) == 5


def test_retrieve_best_first_and_full_chunk_back(client):
    chunks = make_chunks("a", 3)
    upsert_chunks(client, chunks, VECTORS)
    results = retrieve(client, "q", k=3, strategy="a", embedder=FakeEmbedder(QUERY))
    assert [c.chunk_id for c, _ in results] == ["book:a:0", "book:a:2", "book:a:1"]
    assert results[0][0] == chunks[0]  # payload rebuilt into the same Chunk


def test_retrieve_only_searches_one_strategy(client):
    upsert_chunks(client, make_chunks("a", 3), VECTORS)
    upsert_chunks(client, make_chunks("b", 3), VECTORS)
    results = retrieve(client, "q", k=10, strategy="b", embedder=FakeEmbedder(QUERY))
    assert len(results) == 3
    assert all(c.strategy == "b" for c, _ in results)


def test_retrieve_matches_in_memory_search(client):
    # task 61 in miniature: Qdrant and numpy must agree on order and scores
    chunks = make_chunks("a", 3)
    upsert_chunks(client, chunks, VECTORS)
    qdrant = retrieve(client, "q", k=3, strategy="a", embedder=FakeEmbedder(QUERY))
    memory = search("q", chunks, VECTORS, k=3, embedder=FakeEmbedder(QUERY))
    assert [c.chunk_id for c, _ in qdrant] == [c.chunk_id for c, _ in memory]
    for (_, qs), (_, ms) in zip(qdrant, memory):
        assert qs == pytest.approx(ms, abs=1e-5)
