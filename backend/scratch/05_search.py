"""Try a few questions against the fixed_500 chunks and look at what comes back.

Run from backend/:  python -m scratch.05_search
(5 tiny API calls, one per question; the chunk vectors are loaded from the .npy)
"""

from core.retrieve_memory import load_chunks_and_vectors, search

# A mix on purpose: concepts, a specific term, a bibliography question,
# and one question the chapter can't answer (to see what a "bad" score looks like)
QUESTIONS = [
    "Why do transformers need positional embeddings?",
    "What is the residual stream?",
    "How does temperature sampling work?",
    "Which paper introduced layer normalization?",
    "What is the capital of France?",  # not in the chapter -> scores should be low
]

chunks, vectors = load_chunks_and_vectors("fixed_500")
print(f"searching {len(chunks)} chunks\n")

for question in QUESTIONS:
    print("=" * 80)
    print("Q:", question)
    for rank, (chunk, score) in enumerate(search(question, chunks, vectors, k=3), start=1):
        # show the page range if the chunk crosses a page break
        pages = f"p.{chunk.page}" if chunk.page == chunk.page_end else f"p.{chunk.page}-{chunk.page_end}"
        preview = chunk.text[:150].replace("\n", " ")
        print(f"  #{rank}  {score:.3f}  {pages:<8} {preview}...")
    print()
