"""First end-to-end RAG: question -> search -> generate -> answer with citations.

Run from backend/:  python -m scratch.06_rag
(per question: 1 embedding call + 1 chat call)
"""

from core.generate import generate, page_label, validate_citations
from core.prompts import NOT_FOUND
from core.retrieve import retrieve
from core.store import get_client

K = 5  # how many chunks to give the LLM

QUESTIONS = [
    # The PDF answers these (task 48)
    "What is the residual stream?",
    "How does temperature sampling change the output of a language model?",
    "Why do transformers use multiple attention heads?",
    # The PDF does NOT answer these (task 49) -> expect NOT_FOUND
    "What is the capital of France?",
    "How many parameters does GPT-4 have?",
]

client = get_client()  # connect to Qdrant once, reuse for every question

for question in QUESTIONS:
    print("=" * 80)
    print("Q:", question)

    # 1. Retrieve: find the K best chunks in Qdrant
    results = retrieve(client, question, k=K, strategy="fixed_500")
    top_chunks = [chunk for chunk, _score in results]

    # 2. Generate: the LLM answers only from those chunks
    answer = generate(question, top_chunks)
    print("\nA:", answer.answer)

    # 3. Show each citation with its page, so we can check it by hand
    if answer.citations:
        print("\nCitations:")
        for c in answer.citations:
            if 1 <= c.source_id <= len(top_chunks):
                page = page_label(top_chunks[c.source_id - 1])
            else:
                page = "?"  # bad source_id, validate_citations will warn
            print(f'  [{c.source_id}] ({page}) "{c.quote}"')

    # 4. Validate: do the citations point to real sources and real quotes?
    problems = validate_citations(answer, top_chunks)
    if answer.answer.strip() == NOT_FOUND:
        print("\n-> not found in the document")
    elif not problems:
        print("\n-> all citations check out")
    print()
