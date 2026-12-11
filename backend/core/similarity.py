"""How similar are two embeddings? (used for search later)"""

import numpy as np


def cosine_similarity(a, b) -> float:
    """Cosine of the angle between vectors a and b.

    1.0  -> same direction (same meaning)
    0.0  -> unrelated (at a right angle)
    -1.0 -> opposite direction

    Only the direction matters, not the length:
        cos = (a . b) / (|a| * |b|)

    a and b can be lists or numpy arrays of the same length.
    """
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    if a.shape != b.shape:
        raise ValueError(f"vectors must have the same length, got {a.shape} and {b.shape}")

    norm_a = np.linalg.norm(a)  # length of a
    norm_b = np.linalg.norm(b)  # length of b
    if norm_a == 0 or norm_b == 0:
        # a zero vector has no direction, so the angle is undefined
        raise ValueError("cannot compare a zero vector")

    return float(np.dot(a, b) / (norm_a * norm_b))


if __name__ == "__main__":
    # Run from backend/:  python -m core.similarity
    print(cosine_similarity([1, 0], [1, 0]))   # 1.0  same direction
    print(cosine_similarity([1, 0], [5, 0]))   # 1.0  longer, but same direction
    print(cosine_similarity([1, 0], [0, 1]))   # 0.0  right angle
    print(cosine_similarity([1, 0], [-1, 0]))  # -1.0 opposite
