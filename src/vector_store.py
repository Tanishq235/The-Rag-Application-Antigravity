"""Persistent ChromaDB vector store with document isolation and deduplication."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Optional

import chromadb

from config.settings import Settings, get_settings
from models.schemas import RetrievedChunk, TextChunk

COLLECTION_NAME = "intelliquiz_documents"


class VectorStoreError(Exception):
    """Raised when ChromaDB storage or query operations fail."""

    def __init__(self, message: str) -> None:
        super().__init__(message)
        self.user_message = message


class VectorStore:
    """Manages persistent local ChromaDB storage with strict document_id isolation."""

    def __init__(
        self,
        settings: Optional[Settings] = None,
        persist_directory: Optional[Path | str] = None,
    ) -> None:
        self.settings = settings or get_settings()
        target_dir = Path(persist_directory) if persist_directory else self.settings.chroma_path
        target_dir.mkdir(parents=True, exist_ok=True)
        self._persist_dir = target_dir

        try:
            self._client = chromadb.PersistentClient(path=str(self._persist_dir))
            self._collection = self._get_or_create_collection()
        except Exception as exc:
            raise VectorStoreError("Failed to initialize local ChromaDB vector store.") from exc

    def _get_or_create_collection(self) -> Any:
        return self._client.get_or_create_collection(
            name=COLLECTION_NAME,
            metadata={"hnsw:space": "cosine"},
        )

    def has_document(self, document_id: str) -> bool:
        """Return True if chunks for this document fingerprint are already indexed."""
        try:
            res = self._collection.get(
                where={"document_id": document_id},
                limit=1,
                include=[],
            )
            return bool(res and res.get("ids"))
        except Exception as exc:
            raise VectorStoreError("Failed to check document index status in ChromaDB.") from exc

    def get_document_chunk_count(self, document_id: str) -> int:
        """Return the number of indexed chunks belonging to document_id."""
        try:
            res = self._collection.get(
                where={"document_id": document_id},
                include=[],
            )
            return len(res.get("ids") or [])
        except Exception as exc:
            raise VectorStoreError("Failed to count document chunks in ChromaDB.") from exc

    def add_chunks(
        self,
        chunks: list[TextChunk],
        embeddings: list[list[float]],
        batch_size: int = 100,
    ) -> int:
        """Insert document chunks and embeddings if the document is not already indexed."""
        if not chunks:
            return 0
        if len(chunks) != len(embeddings):
            raise VectorStoreError("Chunk count does not match embedding vector count.")

        document_id = chunks[0].document_id
        if self.has_document(document_id):
            return self.get_document_chunk_count(document_id)

        try:
            for start in range(0, len(chunks), batch_size):
                batch_chunks = chunks[start : start + batch_size]
                batch_embeddings = embeddings[start : start + batch_size]
                self._collection.upsert(
                    ids=[c.chunk_id for c in batch_chunks],
                    embeddings=batch_embeddings,
                    documents=[c.text for c in batch_chunks],
                    metadatas=[
                        {
                            "document_id": c.document_id,
                            "source_filename": c.source_filename,
                            "page_number": c.page_number,
                            "chunk_index": c.chunk_index,
                            "chunk_id": c.chunk_id,
                        }
                        for c in batch_chunks
                    ],
                )
            return len(chunks)
        except Exception as exc:
            raise VectorStoreError("Failed to index document embeddings in ChromaDB.") from exc

    def query_similar(
        self,
        document_id: str,
        query_embedding: list[float],
        top_k: int = 10,
    ) -> list[RetrievedChunk]:
        """Run metadata-filtered similarity search strictly within document_id."""
        available = self.get_document_chunk_count(document_id)
        if available == 0:
            return []

        effective_k = min(max(1, top_k), available)
        try:
            res = self._collection.query(
                query_embeddings=[query_embedding],
                n_results=effective_k,
                where={"document_id": document_id},
                include=["documents", "metadatas", "distances"],
            )
        except Exception as exc:
            raise VectorStoreError("Vector similarity search failed in ChromaDB.") from exc

        ids = (res.get("ids") or [[]])[0]
        docs = (res.get("documents") or [[]])[0]
        metas = (res.get("metadatas") or [[]])[0]
        dists = (res.get("distances") or [[]])[0]

        results: list[RetrievedChunk] = []
        for idx, chunk_id in enumerate(ids):
            meta = metas[idx] if idx < len(metas) and metas[idx] else {}
            text = docs[idx] if idx < len(docs) else ""
            dist = dists[idx] if idx < len(dists) and dists[idx] is not None else 1.0
            similarity = max(0.0, min(1.0, 1.0 - float(dist)))
            results.append(
                RetrievedChunk(
                    chunk_id=str(meta.get("chunk_id") or chunk_id),
                    document_id=str(meta.get("document_id") or document_id),
                    source_filename=str(meta.get("source_filename") or "document.pdf"),
                    page_number=int(meta.get("page_number") or 1),
                    chunk_index=int(meta.get("chunk_index") or 0),
                    text=text,
                    score=similarity,
                )
            )
        return results

    def get_all_document_chunks(self, document_id: str) -> list[RetrievedChunk]:
        """Fetch all stored chunks for a document sorted by page and chunk order."""
        try:
            res = self._collection.get(
                where={"document_id": document_id},
                include=["documents", "metadatas"],
            )
        except Exception as exc:
            raise VectorStoreError("Failed to retrieve document chunks from ChromaDB.") from exc

        ids = res.get("ids") or []
        docs = res.get("documents") or []
        metas = res.get("metadatas") or []

        chunks: list[RetrievedChunk] = []
        for idx, chunk_id in enumerate(ids):
            meta = metas[idx] if idx < len(metas) and metas[idx] else {}
            text = docs[idx] if idx < len(docs) else ""
            chunks.append(
                RetrievedChunk(
                    chunk_id=str(meta.get("chunk_id") or chunk_id),
                    document_id=str(meta.get("document_id") or document_id),
                    source_filename=str(meta.get("source_filename") or "document.pdf"),
                    page_number=int(meta.get("page_number") or 1),
                    chunk_index=int(meta.get("chunk_index") or 0),
                    text=text,
                    score=None,
                )
            )

        chunks.sort(key=lambda c: (c.page_number, c.chunk_index))
        return chunks

    def delete_document(self, document_id: str) -> None:
        """Delete all vectors associated with a single document_id."""
        try:
            self._collection.delete(where={"document_id": document_id})
        except Exception as exc:
            raise VectorStoreError("Failed to delete document vectors from ChromaDB.") from exc

    def clear_all(self) -> None:
        """Remove all stored document vectors by recreating the local collection."""
        try:
            self._client.delete_collection(name=COLLECTION_NAME)
            self._collection = self._get_or_create_collection()
        except Exception as exc:
            raise VectorStoreError("Failed to clear local vector store.") from exc
