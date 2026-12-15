"""Diverse RAG retrieval combining semantic similarity, MMR, and page coverage."""

from __future__ import annotations

from typing import Optional

from config.settings import Settings, get_settings
from models.schemas import RetrievedChunk
from src.embedding_service import EmbeddingService, cosine_similarity
from src.vector_store import VectorStore

DEFAULT_RETRIEVAL_QUERIES: tuple[str, ...] = (
    "core concepts definitions key principles and main subject",
    "architecture methodology process steps mechanisms and how it works",
    "examples practical applications benefits limitations and conclusions",
)


class RetrievalError(Exception):
    """Raised when RAG retrieval fails or returns insufficient content."""

    def __init__(self, message: str) -> None:
        super().__init__(message)
        self.user_message = message


def maximal_marginal_relevance(
    query_embedding: list[float],
    candidates: list[RetrievedChunk],
    candidate_embeddings: list[list[float]],
    top_k: int,
    lambda_mult: float = 0.65,
) -> list[RetrievedChunk]:
    """Select diverse yet relevant chunks using Maximal Marginal Relevance (MMR)."""
    if not candidates or top_k <= 0:
        return []
    if len(candidates) <= top_k:
        return list(candidates)

    query_sims = [
        cosine_similarity(query_embedding, emb) for emb in candidate_embeddings
    ]
    selected_indices: list[int] = []
    remaining_indices = list(range(len(candidates)))

    # Pick the single most query-relevant chunk first
    best_first = max(remaining_indices, key=lambda i: query_sims[i])
    selected_indices.append(best_first)
    remaining_indices.remove(best_first)

    while len(selected_indices) < top_k and remaining_indices:
        best_idx = remaining_indices[0]
        best_mmr = float("-inf")
        for idx in remaining_indices:
            max_sim_to_selected = max(
                cosine_similarity(candidate_embeddings[idx], candidate_embeddings[sel])
                for sel in selected_indices
            )
            mmr_score = (
                lambda_mult * query_sims[idx]
                - (1.0 - lambda_mult) * max_sim_to_selected
            )
            if mmr_score > best_mmr:
                best_mmr = mmr_score
                best_idx = idx

        selected_indices.append(best_idx)
        remaining_indices.remove(best_idx)

    return [candidates[i] for i in selected_indices]


class RAGRetriever:
    """Retrieves diverse, non-redundant PDF chunks scoped strictly to one document."""

    def __init__(
        self,
        vector_store: VectorStore,
        embedding_service: EmbeddingService,
        settings: Optional[Settings] = None,
    ) -> None:
        self.vector_store = vector_store
        self.embedding_service = embedding_service
        self.settings = settings or get_settings()

    def retrieve_context(
        self,
        document_id: str,
        top_k: Optional[int] = None,
        queries: Optional[list[str]] = None,
    ) -> list[RetrievedChunk]:
        """Retrieve up to top_k diverse chunks for quiz generation."""
        target_k = top_k or self.settings.retrieval_top_k
        search_queries = queries or list(DEFAULT_RETRIEVAL_QUERIES)

        available_count = self.vector_store.get_document_chunk_count(document_id)
        if available_count == 0:
            raise RetrievalError(
                "No indexed content was found for this document. Please re-process the PDF."
            )

        # Gather a candidate pool across multiple thematic queries via ChromaDB
        candidate_map: dict[str, RetrievedChunk] = {}
        fetch_per_query = max(target_k, 8)
        for query_text in search_queries:
            q_emb = self.embedding_service.embed_query(query_text)
            hits = self.vector_store.query_similar(
                document_id=document_id,
                query_embedding=q_emb,
                top_k=fetch_per_query,
            )
            for hit in hits:
                existing = candidate_map.get(hit.chunk_id)
                if existing is None or (hit.score or 0.0) > (existing.score or 0.0):
                    candidate_map[hit.chunk_id] = hit

        # Supplement with evenly spaced document chunks to guarantee multi-page coverage
        all_chunks = self.vector_store.get_all_document_chunks(document_id)
        if len(all_chunks) > 1:
            step = max(1, len(all_chunks) // max(target_k, 1))
            for idx in range(0, len(all_chunks), step):
                chunk = all_chunks[idx]
                if chunk.chunk_id not in candidate_map:
                    candidate_map[chunk.chunk_id] = chunk

        candidates = list(candidate_map.values())
        if not candidates:
            raise RetrievalError("Retrieval returned zero chunks for the selected document.")

        if len(candidates) <= target_k:
            candidates.sort(key=lambda c: (c.page_number, c.chunk_index))
            return candidates

        # Re-rank candidate pool with MMR using an overarching comprehension query
        combined_query = " ".join(search_queries)
        query_emb = self.embedding_service.embed_query(combined_query)
        candidate_embs = self.embedding_service.embed_texts([c.text for c in candidates])

        selected = maximal_marginal_relevance(
            query_embedding=query_emb,
            candidates=candidates,
            candidate_embeddings=candidate_embs,
            top_k=target_k,
            lambda_mult=0.65,
        )
        selected.sort(key=lambda c: (c.page_number, c.chunk_index))
        return selected

    @staticmethod
    def format_context(chunks: list[RetrievedChunk]) -> str:
        """Format retrieved chunks into a clean, page-referenced context block for Gemini."""
        sections: list[str] = []
        for chunk in chunks:
            header = (
                f"[Source: {chunk.source_filename} | Page {chunk.page_number} "
                f"| Chunk {chunk.chunk_index}]"
            )
            sections.append(f"{header}\n{chunk.text}")
        return "\n\n---\n\n".join(sections)
