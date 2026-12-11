"""Task 55: can we reach Qdrant Cloud? Connect and list the collections.

Run from backend/:  python -m scratch.07_qdrant
Needs QDRANT_URL and QDRANT_API_KEY in backend/.env.
Expect an empty list the first time (before running scripts/ingest.py).
"""

from core.store import get_client

client = get_client()
collections = client.get_collections().collections
print("collections:", [c.name for c in collections])
