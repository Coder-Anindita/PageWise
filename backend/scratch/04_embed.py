"""Turn a piece of text into an embedding (a list of numbers).

Run from backend/:  python scratch/04_embed.py
"""

from dotenv import load_dotenv
from langchain_openai import OpenAIEmbeddings

load_dotenv()  # reads OPENAI_API_KEY from backend/.env

# DECISIONS D5: always use this embedding model, never change it mid-experiment
embeddings = OpenAIEmbeddings(model="text-embedding-3-small")

# embed_query embeds one string -> one vector (a list of floats)
vector = embeddings.embed_query("hello")

print(len(vector))   # expect 1536 (the size of every text-embedding-3-small vector)
print(vector[:5])    # first few numbers, just to see what it looks like
