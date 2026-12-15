"""Unit tests for embeddings, persistent ChromaDB vector store, and RAG retrieval."""

from __future__ import annotations

import hashlib
import math
from pathlib import Path

import pytest

from config.settings import Settings
from models.schemas import TextChunk
from src.embedding_service import EmbeddingService, cosine_similarity
from src.retriever import RAGRetriever, RetrievalError, maximal_marginal_relevance
from src.vector_store import VectorStore


class DeterministicHashEncoder:
    """Fast, offline deterministic encoder implementing EncoderProtocol for tests."""

    def __init__(self, dims: int = 32) -> None:
        self.dims = dims

    def encode(
        self,
        sentences: list[str],
        normalize_embeddings: bool = True,
        show_progress_bar: bool = False,
    ) -> list[list[float]]:
        vectors: list[list[float]] = []
        for text in sentences:
            vec = [0.0] * self.dims
            for token in text.lower().split():
                digest = hashlib.md5(token.encode("utf-8")).digest()
                bucket = int.from_bytes(digest[:2], "big") % self.dims
                sign = 1.0 if digest[2] % 2 == 0 else -1.0
                vec[bucket] += sign
            if normalize_embeddings:
                norm = math.sqrt(sum(v * v for v in vec)) or 1.0
                vec = [v / norm for v in vec]
            vectors.append(vec)
        return vectors


def _make_chunks(doc_id: str, filename: str, page_texts: list[tuple[int, str]]) -> list[TextChunk]:
    return [
        TextChunk(
            chunk_id=f"{doc_id[:12]}_p{page}_c{idx}",
            document_id=doc_id,
            source_filename=filename,
            page_number=page,
            chunk_index=idx,
            text=text,
        )
        for idx, (page, text) in enumerate(page_texts)
    ]


def test_embedding_and_chromadb_insertion_and_deduplication(tmp_path: Path) -> None:
    settings = Settings(chroma_persist_dir=str(tmp_path / "chroma"))
    emb_service = EmbeddingService(settings=settings, encoder=DeterministicHashEncoder())
    store = VectorStore(settings=settings, persist_directory=tmp_path / "chroma")

    doc_id = "doc_alpha_12345678"
    chunks = _make_chunks(
        doc_id,
        "alpha.pdf",
        [
            (1, "Retrieval Augmented Generation improves LLM accuracy using external context."),
            (2, "ChromaDB stores vector embeddings persistently on local disk."),
        ],
    )
    vectors = emb_service.embed_texts([c.text for c in chunks])

    inserted = store.add_chunks(chunks, vectors)
    assert inserted == 2
    assert store.has_document(doc_id)
    assert store.get_document_chunk_count(doc_id) == 2

    # Attempting to re-index the same document fingerprint must not duplicate vectors
    inserted_again = store.add_chunks(chunks, vectors)
    assert inserted_again == 2
    assert store.get_document_chunk_count(doc_id) == 2


def test_document_isolation_prevents_cross_document_contamination(tmp_path: Path) -> None:
    settings = Settings(chroma_persist_dir=str(tmp_path / "chroma"), retrieval_top_k=5)
    emb_service = EmbeddingService(settings=settings, encoder=DeterministicHashEncoder())
    store = VectorStore(settings=settings, persist_directory=tmp_path / "chroma")

    chunks_a = _make_chunks(
        "doc_a_0000000001",
        "physics.pdf",
        [
            (1, "Quantum entanglement describes non-local particle correlations."),
            (2, "Wave-particle duality is fundamental to quantum mechanics."),
        ],
    )
    chunks_b = _make_chunks(
        "doc_b_0000000002",
        "cooking.pdf",
        [
            (1, "Sourdough bread fermentation relies on wild yeast and lactobacilli."),
            (2, "Baking temperatures shape crust caramelization."),
        ],
    )

    store.add_chunks(chunks_a, emb_service.embed_texts([c.text for c in chunks_a]))
    store.add_chunks(chunks_b, emb_service.embed_texts([c.text for c in chunks_b]))

    retriever = RAGRetriever(vector_store=store, embedding_service=emb_service, settings=settings)
    retrieved_a = retriever.retrieve_context(document_id="doc_a_0000000001", top_k=5)

    assert len(retrieved_a) == 2
    assert all(c.document_id == "doc_a_0000000001" for c in retrieved_a)
    assert all(c.source_filename == "physics.pdf" for c in retrieved_a)


def test_empty_retrieval_raises_error(tmp_path: Path) -> None:
    settings = Settings(chroma_persist_dir=str(tmp_path / "chroma"))
    emb_service = EmbeddingService(settings=settings, encoder=DeterministicHashEncoder())
    store = VectorStore(settings=settings, persist_directory=tmp_path / "chroma")
    retriever = RAGRetriever(vector_store=store, embedding_service=emb_service, settings=settings)

    with pytest.raises(RetrievalError):
        retriever.retrieve_context(document_id="missing_doc_99999999")


def test_mmr_prefers_diverse_chunks_over_near_duplicates() -> None:
    encoder = DeterministicHashEncoder()
    emb_service = EmbeddingService(encoder=encoder)

    chunks = _make_chunks(
        "doc_mmr_12345678",
        "notes.pdf",
        [
            (1, "python vector database semantic search embeddings"),
            (1, "python vector database semantic search embeddings duplicate"),
            (2, "gemini structured json validation pydantic schema"),
        ],
    )
    q_emb = emb_service.embed_query("python vector database semantic search schema")
    c_embs = emb_service.embed_texts([c.text for c in chunks])

    selected = maximal_marginal_relevance(
        query_embedding=q_emb,
        candidates=chunks,
        candidate_embeddings=c_embs,
        top_k=2,
        lambda_mult=0.5,
    )
    selected_pages = {c.page_number for c in selected}
    assert len(selected) == 2
    assert selected_pages == {1, 2}
    assert cosine_similarity(q_emb, q_emb) == pytest.approx(1.0)
