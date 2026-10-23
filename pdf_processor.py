"""Turn an uploaded PDF into page-tagged text chunks."""

from pathlib import Path

import fitz  # PyMuPDF
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

from config import CHUNK_OVERLAP, CHUNK_SIZE, MAX_PAGES


class PDFError(ValueError):
    """The file can't be turned into searchable text. The message is safe to show users."""


def load_pages(pdf_path: str | Path, source_name: str, max_pages: int = MAX_PAGES) -> list[Document]:
    """Return one Document per page that has text, tagged with its 1-based page number.

    `source_name` is the user-facing filename. Chainlit stores uploads under a
    random name, so the path itself isn't useful for citations.
    """
    try:
        doc = fitz.open(pdf_path, filetype="pdf")
    except (fitz.FileDataError, RuntimeError) as exc:
        raise PDFError("The file isn't a readable PDF.") from exc

    with doc:
        if doc.needs_pass:
            raise PDFError("The PDF is password-protected.")
        if doc.page_count > max_pages:
            raise PDFError(f"The PDF has {doc.page_count} pages; the limit is {max_pages}.")

        pages = [
            Document(page_content=text, metadata={"source": source_name, "page": number})
            for number, page in enumerate(doc, start=1)
            if (text := page.get_text().strip())
        ]

    if not pages:
        raise PDFError("No text could be extracted. Scanned PDFs need OCR, which isn't supported yet.")
    return pages


def split_pages(pages: list[Document]) -> list[Document]:
    """Split pages into overlapping chunks. Page metadata is copied onto every chunk."""
    splitter = RecursiveCharacterTextSplitter(chunk_size=CHUNK_SIZE, chunk_overlap=CHUNK_OVERLAP)
    return splitter.split_documents(pages)


def load_and_split(pdf_path: str | Path, source_name: str) -> list[Document]:
    return split_pages(load_pages(pdf_path, source_name))
