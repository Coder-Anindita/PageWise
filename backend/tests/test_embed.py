"""Tests for core/embed.py. Run from backend/:  python -m pytest

These use a fake embedder, so they never call OpenAI and cost nothing.
"""

import json

import pytest

from core.embed import embed_chunks_file, embed_texts


class FakeEmbedder:
    """Pretends to embed: each text becomes [its length], and it records every call."""

    def __init__(self):
        self.calls = []  # the size of each batch it was given

    def embed_documents(self, texts):
        self.calls.append(len(texts))
        return [[float(len(t))] for t in texts]


@pytest.mark.parametrize("n", [1, 99, 100, 101, 250])
def test_n_texts_give_n_vectors(n):
    texts = ["x" * i for i in range(n)]
    vectors = embed_texts(texts, embedder=FakeEmbedder())
    assert len(vectors) == n


def test_batches_of_100():
    fake = FakeEmbedder()
    embed_texts(["hi"] * 250, embedder=fake)
    assert fake.calls == [100, 100, 50]


def test_order_is_kept():
    # vector i must belong to text i, otherwise search results point to the wrong chunk
    texts = ["a", "bb", "ccc", "dddd", "eeeee"]
    vectors = embed_texts(texts, batch_size=2, embedder=FakeEmbedder())
    assert vectors == [[1.0], [2.0], [3.0], [4.0], [5.0]]


def test_empty_list_makes_no_calls():
    fake = FakeEmbedder()
    assert embed_texts([], embedder=fake) == []
    assert fake.calls == []


def test_rejects_bad_batch_size():
    with pytest.raises(ValueError):
        embed_texts(["hi"], batch_size=0, embedder=FakeEmbedder())


# ---------- embed_chunks_file ----------
def write_chunks(path, texts):
    path.write_text(json.dumps([{"text": t} for t in texts]), encoding="utf-8")


def test_saves_one_row_per_chunk(tmp_path):
    json_path = tmp_path / "fixed_test.json"
    write_chunks(json_path, ["a", "bb", "ccc"])
    vectors = embed_chunks_file(json_path, embedder=FakeEmbedder())
    assert (tmp_path / "fixed_test.npy").exists()
    assert vectors.shape == (3, 1)
    assert vectors[:, 0].tolist() == [1.0, 2.0, 3.0]  # row i belongs to chunk i


def test_second_run_reuses_saved_vectors(tmp_path):
    json_path = tmp_path / "fixed_test.json"
    write_chunks(json_path, ["a", "bb"])
    embed_chunks_file(json_path, embedder=FakeEmbedder())

    fake = FakeEmbedder()
    embed_chunks_file(json_path, embedder=fake)
    assert fake.calls == []  # loaded from .npy, no embedding calls


def test_reembeds_if_chunk_count_changed(tmp_path):
    json_path = tmp_path / "fixed_test.json"
    write_chunks(json_path, ["a", "bb"])
    embed_chunks_file(json_path, embedder=FakeEmbedder())

    write_chunks(json_path, ["a", "bb", "ccc"])  # chunks changed -> old .npy is stale
    fake = FakeEmbedder()
    vectors = embed_chunks_file(json_path, embedder=fake)
    assert fake.calls == [3]
    assert len(vectors) == 3
