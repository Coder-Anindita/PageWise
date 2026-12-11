"""Tests for core/retrieve_memory.py. Run from backend/:  python -m pytest

Uses tiny 2-d "embeddings" and a fake embedder, so no API calls.
"""

import numpy as np
import pytest

from core.models import Chunk
from core.retrieve_memory import search
from core.similarity import cosine_similarity


class FakeEmbedder:
    """embed_query returns whatever vector we gave it."""

    def __init__(self, query_vector):
        self.query_vector = query_vector

    def embed_query(self, text):
        return self.query_vector


def make_chunks(n):
    return [
        Chunk(chunk_id=f"t:{i}", doc_id="t", strategy="test", text="x", page=1, page_end=1, start_char=i, end_char=i + 1)
        for i in range(n)
    ]


# 4 chunk vectors pointing in different directions
VECTORS = np.array([
    [1.0, 0.0],   # chunk 0: same direction as the query -> best
    [0.0, 1.0],   # chunk 1: right angle -> 0
    [1.0, 1.0],   # chunk 2: 45 degrees -> 0.707, second best
    [-1.0, 0.0],  # chunk 3: opposite -> worst
])
QUERY = [2.0, 0.0]


def test_best_first():
    results = search("q", make_chunks(4), VECTORS, k=4, embedder=FakeEmbedder(QUERY))
    assert [c.chunk_id for c, _ in results] == ["t:0", "t:2", "t:1", "t:3"]


def test_returns_only_k():
    results = search("q", make_chunks(4), VECTORS, k=2, embedder=FakeEmbedder(QUERY))
    assert len(results) == 2


def test_k_bigger_than_chunks_returns_all():
    results = search("q", make_chunks(4), VECTORS, k=10, embedder=FakeEmbedder(QUERY))
    assert len(results) == 4


def test_scores_match_cosine_similarity():
    # the fast all-at-once formula must agree with the simple one from task 34
    results = search("q", make_chunks(4), VECTORS, k=4, embedder=FakeEmbedder(QUERY))
    for chunk, score in results:
        i = int(chunk.chunk_id.split(":")[1])
        assert score == pytest.approx(cosine_similarity(VECTORS[i], QUERY))


def test_empty_chunks():
    assert search("q", [], np.empty((0, 2)), k=3, embedder=FakeEmbedder(QUERY)) == []


def test_rejects_mismatched_chunks_and_vectors():
    with pytest.raises(ValueError):
        search("q", make_chunks(3), VECTORS, k=2, embedder=FakeEmbedder(QUERY))
