"""Talk to Qdrant: connect, create the collection, save chunks + vectors."""

import os
import uuid

import numpy as np
from dotenv import load_dotenv
from qdrant_client import QdrantClient, models

from core.models import Chunk

COLLECTION = "pagewise_chunks"  # one collection for all documents and strategies
EMBEDDING_DIM = 1536            # size of a text-embedding-3-small vector (D5)


def get_client() -> QdrantClient:
    """Connect to Qdrant Cloud using QDRANT_URL and QDRANT_API_KEY from backend/.env.

    Each call makes a new connection, so call it once and pass the client around.
    """
    load_dotenv()
    url = os.getenv("QDRANT_URL")
    api_key = os.getenv("QDRANT_API_KEY")
    if not url or not api_key:
        raise RuntimeError("Set QDRANT_URL and QDRANT_API_KEY in backend/.env (see .env.example)")
    return QdrantClient(url=url, api_key=api_key)


def ensure_collection(client: QdrantClient, name: str = COLLECTION, size: int = EMBEDDING_DIM) -> None:
    """Create the collection if it doesn't exist yet. Safe to call many times (never wipes data)."""
    if client.collection_exists(name):
        return

    client.create_collection(
        collection_name=name,
        # every vector has `size` numbers, and we compare them with cosine (like our numpy search)
        vectors_config=models.VectorParams(size=size, distance=models.Distance.COSINE),
    )
    # Indexes on the fields we filter by. Qdrant Cloud needs these before it lets you filter.
    for field in ["strategy", "doc_id"]:
        client.create_payload_index(name, field_name=field, field_schema=models.PayloadSchemaType.KEYWORD)


def point_id(chunk_id: str) -> str:
    """Turn a chunk_id into a Qdrant point ID (Qdrant only accepts numbers or UUIDs).

    uuid5 always gives the same UUID for the same text, so ingesting the same
    chunk twice overwrites the old point instead of adding a duplicate.
    """
    return str(uuid.uuid5(uuid.NAMESPACE_URL, chunk_id))


def upsert_chunks(
    client: QdrantClient,
    chunks: list[Chunk],
    vectors: np.ndarray,
    name: str = COLLECTION,
    batch_size: int = 100,
) -> None:
    """Save chunks with their vectors. "Upsert" = insert, or update if the ID already exists.

    chunks[i] goes with vectors[i]. The chunk's fields are stored as the point's
    "payload", so search results come back with the text, page, etc.
    """
    if len(chunks) != len(vectors):
        raise ValueError(f"{len(chunks)} chunks but {len(vectors)} vectors")

    points = [
        models.PointStruct(
            id=point_id(chunk.chunk_id),
            vector=vector.tolist(),             # numpy row -> plain Python list
            payload=chunk.model_dump(),         # all chunk fields: text, page, start_char, ...
        )
        for chunk, vector in zip(chunks, vectors)
    ]

    # Send in batches: one huge request over the internet can time out
    for i in range(0, len(points), batch_size):
        client.upsert(collection_name=name, points=points[i:i + batch_size])


def count_chunks(client: QdrantClient, strategy: str | None = None, name: str = COLLECTION) -> int:
    """How many chunks are stored (optionally only for one strategy)."""
    query_filter = None
    if strategy is not None:
        query_filter = models.Filter(
            must=[models.FieldCondition(key="strategy", match=models.MatchValue(value=strategy))]
        )
    return client.count(collection_name=name, count_filter=query_filter, exact=True).count



