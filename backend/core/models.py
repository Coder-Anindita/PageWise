"""Data shapes shared across the project."""

from pydantic import BaseModel, Field, model_validator


class Chunk(BaseModel):
    """One piece of the document that gets embedded and retrieved.

    start_char / end_char are positions in the document's full cleaned text
    (all pages joined). They let the eval check exactly which text a chunk
    covers, and let us find the page(s) for citations.
    """

    chunk_id: str = Field(description='Unique id, e.g. "book:fixed_1000_150:42"')
    doc_id: str = Field(description='Which document, e.g. "book"')
    strategy: str = Field(description='How it was chunked, e.g. "fixed_1000_150"')
    text: str
    page: int = Field(ge=1, description="Page where the chunk starts (1-based)")
    page_end: int = Field(ge=1, description="Page where the chunk ends (same as page if it fits on one)")
    start_char: int = Field(ge=0, description="Start offset in the full text (inclusive)")
    end_char: int = Field(description="End offset in the full text (exclusive)")

    @model_validator(mode="after")
    def check_consistency(self) -> "Chunk":
        if self.end_char <= self.start_char:
            raise ValueError("end_char must be greater than start_char")
        if len(self.text) != self.end_char - self.start_char:
            raise ValueError("text length must equal end_char - start_char")
        if self.page_end < self.page:
            raise ValueError("page_end must be >= page")
        return self


class Citation(BaseModel):
    """One piece of evidence the LLM used for its answer."""

    source_id: int = Field(description="Number of the source in the context, e.g. 2 for [2]")
    quote: str = Field(description="Short sentence copied word for word from that source")


class Answer(BaseModel):
    """What the LLM returns (we ask for this shape with with_structured_output)."""

    answer: str = Field(description="The answer, with [n] markers after the facts that come from source n")
    citations: list[Citation] = Field(description="The sources used. Empty if the answer is not in the document")


def make_chunk_id(doc_id: str, strategy: str, index: int) -> str:
    """Stable id: same document + strategy + position -> same id every run."""
    return f"{doc_id}:{strategy}:{index}"


if __name__ == "__main__":
    # Run from backend/:  python -m core.models
    c = Chunk(
        chunk_id=make_chunk_id("book", "fixed_1000_150", 0),
        doc_id="book",
        strategy="fixed_1000_150",
        text="Attention is a weighted sum.",
        page=5,
        page_end=5,
        start_char=100,
        end_char=128,
    )
    print(c)

    try:
        Chunk(**{**c.model_dump(), "end_char": 50})
    except ValueError as e:
        print("\nBad chunk rejected as expected:", e.errors()[0]["msg"])
