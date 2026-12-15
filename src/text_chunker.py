"""Overlapping text chunking service preserving page and document metadata."""

from __future__ import annotations

from typing import Optional

from langchain_text_splitters import RecursiveCharacterTextSplitter

from config.settings import Settings, get_settings
from models.schemas import ProcessedDocument, TextChunk


class TextChunker:
    """Splits extracted PDF pages into overlapping semantic chunks."""

    def __init__(self, settings: Optional[Settings] = None) -> None:
        self.settings = settings or get_settings()
        overlap = min(self.settings.chunk_overlap, max(0, self.settings.chunk_size - 1))
        self._splitter = RecursiveCharacterTextSplitter(
            chunk_size=self.settings.chunk_size,
            chunk_overlap=overlap,
            length_function=len,
            separators=["\n\n", "\n", ". ", "? ", "! ", "; ", ", ", " ", ""],
        )

    def chunk_document(self, document: ProcessedDocument) -> list[TextChunk]:
        """Split all extracted pages into overlapping TextChunk objects."""
        chunks: list[TextChunk] = []
        global_index = 0
        doc_id = document.metadata.document_id
        filename = document.metadata.filename

        for page in document.pages:
            split_texts = self._splitter.split_text(page.text)
            for fragment in split_texts:
                cleaned = fragment.strip()
                if not cleaned:
                    continue
                chunk_id = f"{doc_id[:16]}_p{page.page_number}_c{global_index}"
                chunks.append(
                    TextChunk(
                        chunk_id=chunk_id,
                        document_id=doc_id,
                        source_filename=filename,
                        page_number=page.page_number,
                        chunk_index=global_index,
                        text=cleaned,
                    )
                )
                global_index += 1

        return chunks
