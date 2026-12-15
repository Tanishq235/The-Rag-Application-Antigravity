"""Local HuggingFace Sentence Transformers embedding service with model caching."""

from __future__ import annotations

import math
from functools import lru_cache
from typing import Optional, Protocol, Sequence

from config.settings import Settings, get_settings


class EmbeddingError(Exception):
    """Raised when local embedding generation fails."""

    def __init__(self, message: str) -> None:
        super().__init__(message)
        self.user_message = message


class EncoderProtocol(Protocol):
    """Minimal interface satisfied by SentenceTransformer or test doubles."""

    def encode(
        self,
        sentences: list[str],
        normalize_embeddings: bool = True,
        show_progress_bar: bool = False,
    ) -> Sequence[Sequence[float]]: ...


@lru_cache(maxsize=2)
def _load_sentence_transformer(model_name: str) -> EncoderProtocol:
    """Load and cache the SentenceTransformer model once per process."""
    from sentence_transformers import SentenceTransformer

    return SentenceTransformer(model_name)


def cosine_similarity(vec_a: Sequence[float], vec_b: Sequence[float]) -> float:
    """Compute cosine similarity between two equal-length vectors."""
    if not vec_a or not vec_b or len(vec_a) != len(vec_b):
        return 0.0
    dot = sum(a * b for a, b in zip(vec_a, vec_b))
    norm_a = math.sqrt(sum(a * a for a in vec_a))
    norm_b = math.sqrt(sum(b * b for b in vec_b))
    if norm_a == 0.0 or norm_b == 0.0:
        return 0.0
    return max(-1.0, min(1.0, dot / (norm_a * norm_b)))


class EmbeddingService:
    """Generates normalized vector embeddings locally using Sentence Transformers."""

    def __init__(
        self,
        settings: Optional[Settings] = None,
        encoder: Optional[EncoderProtocol] = None,
    ) -> None:
        self.settings = settings or get_settings()
        self._custom_encoder = encoder

    def _get_encoder(self) -> EncoderProtocol:
        if self._custom_encoder is not None:
            return self._custom_encoder
        try:
            return _load_sentence_transformer(self.settings.embedding_model)
        except Exception as exc:
            raise EmbeddingError(
                f"Failed to load local embedding model '{self.settings.embedding_model}'."
            ) from exc

    def embed_texts(self, texts: list[str]) -> list[list[float]]:
        """Generate normalized dense vector embeddings for a batch of texts."""
        if not texts:
            return []
        try:
            encoder = self._get_encoder()
            vectors = encoder.encode(
                texts,
                normalize_embeddings=True,
                show_progress_bar=False,
            )
            return [[float(x) for x in vec] for vec in vectors]
        except EmbeddingError:
            raise
        except Exception as exc:
            raise EmbeddingError("Failed to generate local text embeddings.") from exc

    def embed_query(self, query: str) -> list[float]:
        """Generate a normalized embedding vector for a single search query."""
        cleaned = query.strip()
        if not cleaned:
            raise EmbeddingError("Cannot embed an empty query.")
        vectors = self.embed_texts([cleaned])
        if not vectors:
            raise EmbeddingError("Embedding model returned no vector for query.")
        return vectors[0]
