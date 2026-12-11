"""Answer a question from retrieved chunks, with citations."""

from dotenv import load_dotenv
from langchain_openai import ChatOpenAI

from core.models import Answer, Chunk
from core.prompts import RAG_PROMPT

CHAT_MODEL = "gpt-6.2-sol"  # DECISIONS D6


def page_label(chunk: Chunk) -> str:
    """'p.12', or 'p.12-13' when the chunk crosses a page break."""
    if chunk.page == chunk.page_end:
        return f"p.{chunk.page}"
    return f"p.{chunk.page}-{chunk.page_end}"


def format_context(chunks: list[Chunk]) -> str:
    """Turn chunks into numbered sources for the prompt.

    [1] (p.12) ...text...

    [2] (p.15-16) ...text...

    Numbers start at 1, so source n is chunks[n - 1].
    """
    blocks = [f"[{n}] ({page_label(chunk)}) {chunk.text}" for n, chunk in enumerate(chunks, start=1)]
    return "\n\n".join(blocks)  # blank line between sources


def generate(question: str, chunks: list[Chunk], model=None) -> Answer:
    """Ask the LLM to answer `question` using only `chunks`.

    Returns an Answer (answer text + citations), because of with_structured_output.
    model: leave out to use OpenAI; tests can pass a fake.
    """
    if model is None:
        load_dotenv()
        model = ChatOpenAI(model=CHAT_MODEL)

    chain = RAG_PROMPT | model.with_structured_output(Answer)
    return chain.invoke({"context": format_context(chunks), "question": question})


def normalize(text: str) -> str:
    """Lowercase and squash all whitespace to single spaces, for quote matching.

    The model often changes a line break into a space or capitalizes the first
    word of a quote; that shouldn't count as a fake quote.
    """
    return " ".join(text.lower().split())


def validate_citations(answer: Answer, chunks: list[Chunk]) -> list[str]:
    """Check the citations and return a list of problems (empty list = all good).

    1. every source_id must point to one of the chunks we sent (1..len(chunks))
    2. every quote must really appear in the chunk it points to
    Each problem is also printed as a warning.
    """
    problems: list[str] = []
    for citation in answer.citations:
        n = citation.source_id

        # Check 1: does source [n] exist?
        if not 1 <= n <= len(chunks):
            problems.append(f"[{n}] does not exist (only sources 1-{len(chunks)} were given)")
            continue  # no chunk to check the quote against

        # Check 2: is the quote really in that chunk?
        if normalize(citation.quote) not in normalize(chunks[n - 1].text):
            problems.append(f'[{n}] quote not found in its source: "{citation.quote}"')

    for problem in problems:
        print("WARNING:", problem)
    return problems


if __name__ == "__main__":
    # Run from backend/:  python -m core.generate
    # Task 43 check: what the LLM will see for one question (no LLM call here)
    from core.retrieve_memory import load_chunks_and_vectors, search

    chunks, vectors = load_chunks_and_vectors("fixed_500")
    results = search("What is the residual stream?", chunks, vectors, k=5)
    print(format_context([chunk for chunk, _score in results]))
