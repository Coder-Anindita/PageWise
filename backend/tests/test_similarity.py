"""Tests for core/similarity.py. Run from backend/:  python -m pytest"""

import pytest

from core.similarity import cosine_similarity


@pytest.mark.parametrize(
    "a, b, expected",
    [
        ([1, 0], [1, 0], 1.0),      # same vector
        ([1, 0], [5, 0], 1.0),      # length doesn't matter, only direction
        ([1, 0], [0, 1], 0.0),      # right angle -> unrelated
        ([1, 0], [-1, 0], -1.0),    # opposite
        ([1, 1], [1, 0], 0.7071),   # 45 degrees -> cos 45 = 1/sqrt(2)
    ],
)
def test_cosine_similarity(a, b, expected):
    assert cosine_similarity(a, b) == pytest.approx(expected, abs=1e-4)


def test_order_does_not_matter():
    a, b = [1, 2, 3], [4, -5, 6]
    assert cosine_similarity(a, b) == pytest.approx(cosine_similarity(b, a))


def test_rejects_different_lengths():
    with pytest.raises(ValueError):
        cosine_similarity([1, 2], [1, 2, 3])


def test_rejects_zero_vector():
    with pytest.raises(ValueError):
        cosine_similarity([0, 0], [1, 2])
