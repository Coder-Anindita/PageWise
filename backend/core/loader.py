"""Load a PDF into a list of pages: [{"page": 1, "text": "..."}, ...]."""

from pathlib import Path

from langchain_community.document_loaders import PyMuPDFLoader


def load_pdf(path: str | Path) -> list[dict]:
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"PDF not found: {path}")

    docs = PyMuPDFLoader(str(path)).load()  # one Document per page

    pages = []
    for doc in docs:
        pages.append({
            "page": doc.metadata["page"] + 1,  # LangChain counts from 0, people count from 1
            "text": doc.page_content,
        })
    return pages


if __name__ == "__main__":
    # Run from backend/:  python -m core.loader
    # Build the path from this file's location, so it works from any folder:
    # loader.py -> core/ -> backend/ -> PageWise/  then  data/Book_on_llms.pdf
    project_root = Path(__file__).resolve().parents[2]
    pages = load_pdf(project_root / "data" / "Book_on_llms.pdf")
    print(len(pages))

    print("\nFirst page:")
    print(pages[4])
    
