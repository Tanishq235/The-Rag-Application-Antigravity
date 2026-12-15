"""Unit tests for PDF validation, extraction, cleaning, and text chunking."""

from __future__ import annotations

import pymupdf as fitz
import pytest

from config.settings import Settings
from models.schemas import ProcessingStage
from src.document_processor import (
    DocumentProcessingError,
    DocumentProcessor,
    clean_extracted_text,
    compute_document_fingerprint,
)
from src.text_chunker import TextChunker


def _build_pdf_bytes(pages_text: list[str], title: str | None = None) -> bytes:
    """Create an in-memory PDF with the provided page texts using PyMuPDF."""
    doc = fitz.open()
    if title:
        doc.set_metadata({"title": title})
    for text in pages_text:
        page = doc.new_page()
        if text:
            page.insert_textbox(fitz.Rect(50, 50, 540, 750), text, fontsize=11)
    pdf_bytes = doc.tobytes()
    doc.close()
    return pdf_bytes


def _build_image_only_pdf_bytes() -> bytes:
    """Create a PDF containing an embedded raster image and no extractable text."""
    doc = fitz.open()
    page = doc.new_page()
    pix = fitz.Pixmap(fitz.csRGB, fitz.IRect(0, 0, 50, 50), False)
    pix.set_rect(pix.irect, (200, 200, 200))
    page.insert_image(fitz.Rect(50, 50, 150, 150), pixmap=pix)
    pdf_bytes = doc.tobytes()
    doc.close()
    return pdf_bytes


def test_valid_pdf_extraction_preserves_page_metadata() -> None:
    pdf_bytes = _build_pdf_bytes(
        [
            "Page one introduces Retrieval-Augmented Generation and vector indexing.",
            "Page two explains semantic search with ChromaDB and local embeddings.",
        ],
        title="RAG Overview",
    )
    processor = DocumentProcessor(Settings(max_file_size_mb=5))
    processed = processor.process_pdf(
        filename="rag_guide.pdf",
        file_bytes=pdf_bytes,
        mime_type="application/pdf",
    )

    assert processed.metadata.filename == "rag_guide.pdf"
    assert processed.metadata.title == "RAG Overview"
    assert processed.metadata.page_count == 2
    assert processed.metadata.extracted_page_count == 2
    assert processed.metadata.document_id == compute_document_fingerprint(pdf_bytes)
    assert [p.page_number for p in processed.pages] == [1, 2]
    assert "Retrieval-Augmented Generation" in processed.pages[0].text
    assert "ChromaDB" in processed.pages[1].text


def test_invalid_extension_and_mime_rejected() -> None:
    processor = DocumentProcessor(Settings())

    with pytest.raises(DocumentProcessingError) as exc_ext:
        processor.process_pdf("notes.txt", b"%PDF-1.4 fake", mime_type="text/plain")
    assert exc_ext.value.stage == ProcessingStage.UPLOADING

    with pytest.raises(DocumentProcessingError) as exc_mime:
        processor.process_pdf("notes.pdf", b"%PDF-1.4 fake", mime_type="text/plain")
    assert exc_mime.value.stage == ProcessingStage.UPLOADING


def test_empty_and_corrupted_pdf_rejected() -> None:
    processor = DocumentProcessor(Settings())

    with pytest.raises(DocumentProcessingError):
        processor.process_pdf("empty.pdf", b"", mime_type="application/pdf")

    with pytest.raises(DocumentProcessingError) as exc_corrupt:
        processor.process_pdf(
            "corrupt.pdf",
            b"%PDF-1.4\nnot-a-valid-pdf-stream-at-all",
            mime_type="application/pdf",
        )
    assert exc_corrupt.value.stage == ProcessingStage.PROCESSING_PDF


def test_oversized_pdf_rejected() -> None:
    processor = DocumentProcessor(Settings(max_file_size_mb=1))
    oversized = b"%PDF-1.4" + (b"0" * (1024 * 1024 + 100))

    with pytest.raises(DocumentProcessingError) as exc_size:
        processor.process_pdf("large.pdf", oversized, mime_type="application/pdf")
    assert "limit" in exc_size.value.user_message.lower()


def test_blank_and_scanned_pdfs_produce_clear_errors() -> None:
    processor = DocumentProcessor(Settings())

    blank_pdf = _build_pdf_bytes([""])
    with pytest.raises(DocumentProcessingError) as exc_blank:
        processor.process_pdf("blank.pdf", blank_pdf, mime_type="application/pdf")
    assert exc_blank.value.stage == ProcessingStage.EXTRACTING_TEXT

    scanned_pdf = _build_image_only_pdf_bytes()
    with pytest.raises(DocumentProcessingError) as exc_scan:
        processor.process_pdf("scanned.pdf", scanned_pdf, mime_type="application/pdf")
    assert "scanned" in exc_scan.value.user_message.lower()


def test_clean_extracted_text_handles_hyphenation_and_whitespace() -> None:
    raw = "Intro-\nduction\t\tto   RAG\n\n\n\nNext   section."
    cleaned = clean_extracted_text(raw)
    assert cleaned == "Introduction to RAG\n\nNext section."


def test_text_chunker_splits_with_overlap_and_preserves_metadata() -> None:
    long_page_1 = " ".join([f"Sentence {i} explains vector embeddings." for i in range(40)])
    long_page_2 = " ".join([f"Paragraph {i} covers ChromaDB retrieval." for i in range(40)])
    pdf_bytes = _build_pdf_bytes([long_page_1, long_page_2])

    settings = Settings(chunk_size=300, chunk_overlap=60)
    processed = DocumentProcessor(settings).process_pdf("chunks.pdf", pdf_bytes)
    chunks = TextChunker(settings).chunk_document(processed)

    assert len(chunks) >= 4
    assert all(chunk.document_id == processed.metadata.document_id for chunk in chunks)
    assert all(chunk.source_filename == "chunks.pdf" for chunk in chunks)
    assert any(chunk.page_number == 1 for chunk in chunks)
    assert any(chunk.page_number == 2 for chunk in chunks)
    assert [chunk.chunk_index for chunk in chunks] == list(range(len(chunks)))
    assert len({chunk.chunk_id for chunk in chunks}) == len(chunks)
