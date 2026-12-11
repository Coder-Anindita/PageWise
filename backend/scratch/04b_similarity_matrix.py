"""Do embeddings capture meaning? Compare 4 sentences with each other.

Sentences 0 and 1 mean the same thing but share almost no words.
Sentences 2 and 3 are about something else entirely.
If embeddings capture meaning, the 0-1 pair should score highest.

Run from backend/:  python -m scratch.04b_similarity_matrix
(use -m so Python can find the core/ package)
"""

from dotenv import load_dotenv
from langchain_openai import OpenAIEmbeddings

from core.similarity import cosine_similarity

load_dotenv()

sentences = [
    "The cat is sleeping on the sofa.",            # 0  same meaning as 1
    "A kitten is napping on the couch.",           # 1  same meaning as 0, different words
    "The stock market fell sharply today.",        # 2  unrelated
    "I need to renew my passport before July.",    # 3  unrelated
]

# DECISIONS D5: always the same embedding model
embeddings = OpenAIEmbeddings(model="text-embedding-3-small")

# embed_documents embeds a list of strings in one call -> one vector per string
vectors = embeddings.embed_documents(sentences)

# Build the matrix: row i, column j = similarity of sentence i and sentence j
n = len(sentences)
matrix = [[cosine_similarity(vectors[i], vectors[j]) for j in range(n)] for i in range(n)]

# Print it as a table
print("Sentences:")
for i, s in enumerate(sentences):
    print(f"  {i}: {s}")
print("\n      " + "".join(f"{j:>7}" for j in range(n)))
for i in range(n):
    print(f"  {i}:  " + "".join(f"{matrix[i][j]:7.3f}" for j in range(n)))

# Find the most similar pair, skipping the diagonal (a sentence vs itself is always 1.0)
# j > i so each pair is checked once
best_i, best_j = max(
    ((i, j) for i in range(n) for j in range(i + 1, n)),
    key=lambda pair: matrix[pair[0]][pair[1]],
)
print(f"\nMost similar pair: {best_i} and {best_j}  (score {matrix[best_i][best_j]:.3f})")
print("✓ the same-meaning pair scores highest" if (best_i, best_j) == (0, 1) else "✗ unexpected pair")
