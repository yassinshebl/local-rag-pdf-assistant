"""Tests for PDF parsing and chunking. These don't need Ollama."""

import fitz
import pytest

from pdf_processor import PDFError, load_and_split, load_pages


def make_pdf(path, pages):
    doc = fitz.open()
    for text in pages:
        page = doc.new_page()
        if text:
            page.insert_text((72, 72), text)
    doc.save(path)
    doc.close()
    return path


def test_pages_are_numbered_from_one_and_blank_pages_skipped(tmp_path):
    pdf = make_pdf(tmp_path / "doc.pdf", ["first page", "", "third page"])

    pages = load_pages(pdf, "report.pdf")

    assert [p.metadata["page"] for p in pages] == [1, 3]
    assert all(p.metadata["source"] == "report.pdf" for p in pages)


def test_chunks_keep_page_metadata(tmp_path):
    long_text = "\n".join(f"Line {i} of filler text for chunking." for i in range(60))
    pdf = make_pdf(tmp_path / "doc.pdf", [long_text, "short second page"])

    chunks = load_and_split(pdf, "doc.pdf")

    assert len(chunks) > 2
    assert {c.metadata["page"] for c in chunks} == {1, 2}


def test_pdf_without_text_is_rejected(tmp_path):
    pdf = make_pdf(tmp_path / "scan.pdf", ["", ""])

    with pytest.raises(PDFError, match="No text"):
        load_pages(pdf, "scan.pdf")


def test_non_pdf_is_rejected(tmp_path):
    fake = tmp_path / "fake.pdf"
    fake.write_bytes(b"this is not a pdf")

    with pytest.raises(PDFError, match="readable PDF"):
        load_pages(fake, "fake.pdf")


def test_encrypted_pdf_is_rejected(tmp_path):
    doc = fitz.open()
    doc.new_page().insert_text((72, 72), "secret")
    path = tmp_path / "locked.pdf"
    doc.save(path, encryption=fitz.PDF_ENCRYPT_AES_256, user_pw="pw", owner_pw="pw")
    doc.close()

    with pytest.raises(PDFError, match="password"):
        load_pages(path, "locked.pdf")


def test_page_limit(tmp_path):
    pdf = make_pdf(tmp_path / "big.pdf", ["x"] * 5)

    with pytest.raises(PDFError, match="limit is 3"):
        load_pages(pdf, "big.pdf", max_pages=3)
