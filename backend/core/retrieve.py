"""Find the chunks that best match a question, from Qdrant.

Same idea and same output as core/retrieve_memory.py, but Qdrant does the
cosine search instead of numpy.
"""

from qdrant_client import QdrantClient, models

from core.embed import embed_query
from core.models import Chunk
from core.store import COLLECTION


def retrieve(client: QdrantClient, query: str, k: int = 5, strategy: str = "fixed_500", embedder=None) -> list[tuple[Chunk, float]]:
    """Return the k chunks (of one chunking strategy) most similar to `query`, best first.

    client: from core.store.get_client() (tests pass an in-memory one).
    embedder: leave out for OpenAI; tests pass a fake one.
    """
    if k <= 0:
        raise ValueError(f"k must be > 0, got {k}")

    # 1. Turn the question into a vector (same model as the chunks)
    query_vector = embed_query(query, embedder=embedder)

    # 2. Ask Qdrant for the k nearest chunk vectors, only among this strategy's chunks
    response = client.query_points(
        collection_name=COLLECTION,
        query=query_vector,
        limit=k,
        query_filter=models.Filter(
            must=[models.FieldCondition(key="strategy", match=models.MatchValue(value=strategy))]
        ),
        with_payload=True,  # we need the chunk fields back, not just IDs
    )

    # 3. Each point's payload holds all chunk fields -> rebuild the Chunk
    return [(Chunk(**point.payload), point.score) for point in response.points]
