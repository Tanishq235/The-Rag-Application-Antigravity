"""PDF validation, text extraction, cleaning, and fingerprinting service."""

from __future__ import annotations

import hashlib
import re
from pathlib import Path
from typing import Optional

import pymupdf as fitz  # PyMuPDF

from config.settings import Settings, get_settings
from models.schemas import (
    DocumentMetadata,
    PageContent,
    ProcessedDocument,
    ProcessingStage,
)

ALLOWED_MIME_TYPES = frozenset({"application/pdf", "application/x-pdf"})


class DocumentProcessingError(Exception):
    """Domain exception carrying a user-safe message and failing stage."""

    def __init__(
        self,
        message: str,
        stage: ProcessingStage = ProcessingStage.PROCESSING_PDF,
    ) -> None:
        super().__init__(message)
        self.user_message = message
        self.stage = stage


def compute_document_fingerprint(file_bytes: bytes) -> str:
    """Compute a deterministic SHA-256 fingerprint for an uploaded PDF."""
    return hashlib.sha256(file_bytes).hexdigest()


def clean_extracted_text(raw_text: str) -> str:
    """Clean extraction artifacts and excessive whitespace while preserving meaning."""
    if not raw_text:
        return ""

    # Remove null bytes and normalize line endings
    text = raw_text.replace("\x00", "").replace("\r\n", "\n").replace("\r", "\n")
    # Rejoin hyphenated line breaks commonly produced by PDF column wrapping
    text = re.sub(r"(\w)-\n(\w)", r"\1\2", text)
    # Collapse horizontal whitespace runs while preserving paragraph structure
    text = re.sub(r"[ \t\f\v]+", " ", text)
    # Strip trailing spaces on each line
    lines = [line.strip() for line in text.split("\n")]
    # Collapse 3+ consecutive blank lines into a single blank line
    cleaned_lines: list[str] = []
    blank_run = 0
    for line in lines:
        if not line:
            blank_run += 1
            if blank_run <= 1:
                cleaned_lines.append("")
        else:
            blank_run = 0
            cleaned_lines.append(line)

    return "\n".join(cleaned_lines).strip()


class DocumentProcessor:
    """Validates uploaded PDF files and extracts page-level text via PyMuPDF."""

    def __init__(self, settings: Optional[Settings] = None) -> None:
        self.settings = settings or get_settings()

    def validate_upload(
        self,
        filename: str,
        file_bytes: bytes,
        mime_type: Optional[str] = None,
    ) -> None:
        """Validate extension, MIME type, non-empty content, and size limits."""
        if not filename or not filename.strip():
            raise DocumentProcessingError(
                "Missing filename. Please upload a valid PDF document.",
                stage=ProcessingStage.UPLOADING,
            )

        ext = Path(filename.strip()).suffix.lower()
        if ext != ".pdf":
            raise DocumentProcessingError(
                f"Unsupported file type '{ext or 'unknown'}'. Only .pdf files are accepted.",
                stage=ProcessingStage.UPLOADING,
            )

        if mime_type is not None and mime_type.strip():
            normalized_mime = mime_type.split(";")[0].strip().lower()
            if normalized_mime not in ALLOWED_MIME_TYPES:
                raise DocumentProcessingError(
                    f"Invalid MIME type '{normalized_mime}'. Expected a PDF document (application/pdf).",
                    stage=ProcessingStage.UPLOADING,
                )

        if not file_bytes:
            raise DocumentProcessingError(
                "The uploaded file is empty (0 bytes). Please upload a valid PDF.",
                stage=ProcessingStage.UPLOADING,
            )

        if len(file_bytes) > self.settings.max_file_size_bytes:
            size_mb = len(file_bytes) / (1024 * 1024)
            raise DocumentProcessingError(
                f"File size ({size_mb:.1f} MB) exceeds the {self.settings.max_file_size_mb} MB limit.",
                stage=ProcessingStage.UPLOADING,
            )

        if not file_bytes.lstrip().startswith(b"%PDF-"):
            raise DocumentProcessingError(
                "The uploaded file does not appear to be a valid PDF document.",
                stage=ProcessingStage.PROCESSING_PDF,
            )

    def process_pdf(
        self,
        filename: str,
        file_bytes: bytes,
        mime_type: Optional[str] = None,
    ) -> ProcessedDocument:
        """Validate and extract cleaned page-by-page content from a PDF."""
        self.validate_upload(filename=filename, file_bytes=file_bytes, mime_type=mime_type)
        document_id = compute_document_fingerprint(file_bytes)
        safe_filename = Path(filename.strip()).name

        try:
            pdf_doc = fitz.open(stream=file_bytes, filetype="pdf")
        except Exception as exc:
            raise DocumentProcessingError(
                "Unable to open this PDF. The file may be corrupted or malformed.",
                stage=ProcessingStage.PROCESSING_PDF,
            ) from exc

        try:
            if pdf_doc.needs_pass:
                raise DocumentProcessingError(
                    "This PDF is password-protected. Please upload an unlocked PDF.",
                    stage=ProcessingStage.PROCESSING_PDF,
                )

            page_count = pdf_doc.page_count
            if page_count == 0:
                raise DocumentProcessingError(
                    "The PDF contains zero pages.",
                    stage=ProcessingStage.PROCESSING_PDF,
                )

            raw_title = (pdf_doc.metadata or {}).get("title") or ""
            doc_title = raw_title.strip() or None

            extracted_pages: list[PageContent] = []
            has_images = False

            for idx in range(page_count):
                page = pdf_doc.load_page(idx)
                if not has_images and page.get_images(full=False):
                    has_images = True
                cleaned = clean_extracted_text(page.get_text("text"))
                if cleaned:
                    extracted_pages.append(
                        PageContent(
                            page_number=idx + 1,
                            text=cleaned,
                            char_count=len(cleaned),
                        )
                    )
        except DocumentProcessingError:
            raise
        except Exception as exc:
            raise DocumentProcessingError(
                "Failed while extracting text from the PDF document.",
                stage=ProcessingStage.EXTRACTING_TEXT,
            ) from exc
        finally:
            pdf_doc.close()

        total_characters = sum(p.char_count for p in extracted_pages)
        if not extracted_pages or total_characters < 20:
            if has_images:
                raise DocumentProcessingError(
                    "This PDF appears to contain scanned images without extractable text. "
                    "Please upload a text-based PDF (OCR is not enabled).",
                    stage=ProcessingStage.EXTRACTING_TEXT,
                )
            raise DocumentProcessingError(
                "No extractable text was found in this PDF. Please upload a PDF with readable text.",
                stage=ProcessingStage.EXTRACTING_TEXT,
            )

        metadata = DocumentMetadata(
            document_id=document_id,
            filename=safe_filename,
            file_size_bytes=len(file_bytes),
            page_count=page_count,
            extracted_page_count=len(extracted_pages),
            total_characters=total_characters,
            chunk_count=0,
            already_indexed=False,
            title=doc_title,
        )
        return ProcessedDocument(metadata=metadata, pages=extracted_pages)
