"""Task 61: does Qdrant find the same chunks as our in-memory numpy search?

Run from backend/ (after scripts.ingest):  python -m scratch.07b_compare
"""

from core.retrieve import retrieve
from core.retrieve_memory import load_chunks_and_vectors, search
from core.store import get_client

# The same 5 questions as scratch/05_search.py (task 40)
QUESTIONS = [
    "Why do transformers need positional embeddings?",
    "What is the residual stream?",
    "How does temperature sampling work?",
    "Which paper introduced layer normalization?",
    "What is the capital of France?",
]

client = get_client()
chunks, vectors = load_chunks_and_vectors("fixed_500")

for question in QUESTIONS:
    memory = search(question, chunks, vectors, k=3)
    qdrant = retrieve(client, question, k=3, strategy="fixed_500")

    memory_ids = [chunk.chunk_id for chunk, score in memory]
    qdrant_ids = [chunk.chunk_id for chunk, score in qdrant]

    print("Q:", question)
    print("   memory:", memory_ids)
    print("   qdrant:", qdrant_ids)
    print("   ✓ same" if memory_ids == qdrant_ids else "   ✗ DIFFERENT")
    print()
