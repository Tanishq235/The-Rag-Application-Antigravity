"""Strict Pydantic validation, source grounding, and semantic duplicate detection."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any, Optional

from pydantic import ValidationError

from config.settings import Settings, get_settings
from models.schemas import QuizPayload, QuizQuestion, RetrievedChunk
from src.embedding_service import EmbeddingService, cosine_similarity

STOPWORDS = frozenset(
    {
        "the", "and", "for", "that", "this", "with", "from", "are", "was", "were",
        "what", "which", "when", "where", "who", "how", "why", "into", "about",
        "does", "not", "can", "will", "have", "has", "had", "been", "being",
        "its", "their", "they", "them", "than", "then", "also", "such", "only",
        "primary", "purpose", "following", "statement", "best", "describes",
    }
)


@dataclass
class QuizValidationResult:
    """Outcome of schema, grounding, and duplicate checks on generated MCQs."""

    is_valid: bool
    payload: Optional[QuizPayload] = None
    errors: list[str] = field(default_factory=list)


def _content_tokens(text: str) -> set[str]:
    tokens = re.findall(r"[a-zA-Z0-9]{3,}", text.lower())
    return {t for t in tokens if t not in STOPWORDS}


class QuizValidator:
    """Validates generated MCQs for schema compliance, grounding, and uniqueness."""

    def __init__(
        self,
        embedding_service: EmbeddingService,
        settings: Optional[Settings] = None,
    ) -> None:
        self.embedding_service = embedding_service
        self.settings = settings or get_settings()

    def validate(
        self,
        raw_payload: dict[str, Any],
        retrieved_chunks: list[RetrievedChunk],
        total_document_pages: int,
    ) -> QuizValidationResult:
        """Run strict Pydantic schema, page, grounding, and semantic duplicate checks."""
        errors: list[str] = []

        try:
            payload = QuizPayload.model_validate(raw_payload)
        except ValidationError as exc:
            for err in exc.errors():
                loc = ".".join(str(part) for part in err.get("loc", []))
                msg = err.get("msg", "Invalid field")
                errors.append(f"Schema error at '{loc}': {msg}")
            return QuizValidationResult(is_valid=False, payload=None, errors=errors)

        retrieved_pages = {chunk.page_number for chunk in retrieved_chunks}

        for q in payload.questions:
            invalid_pages = [
                p for p in q.source_pages if p < 1 or p > total_document_pages
            ]
            if invalid_pages:
                errors.append(
                    f"Question {q.question_id} references out-of-range page(s): {invalid_pages}."
                )
            elif not any(p in retrieved_pages for p in q.source_pages):
                errors.append(
                    f"Question {q.question_id} cites pages {q.source_pages} not present in retrieved context pages {sorted(retrieved_pages)}."
                )

        if errors:
            return QuizValidationResult(is_valid=False, payload=None, errors=errors)

        duplicate_errors = self._check_semantic_duplicates(payload.questions)
        errors.extend(duplicate_errors)

        grounding_errors = self._check_source_grounding(payload.questions, retrieved_chunks)
        errors.extend(grounding_errors)

        if errors:
            return QuizValidationResult(is_valid=False, payload=None, errors=errors)

        return QuizValidationResult(is_valid=True, payload=payload, errors=[])

    def _check_semantic_duplicates(self, questions: list[QuizQuestion]) -> list[str]:
        """Detect questions that test the same concept with slightly altered wording."""
        texts = [
            f"{q.question} {q.options.get_text(q.correct_answer)}" for q in questions
        ]
        embeddings = self.embedding_service.embed_texts(texts)
        threshold = self.settings.duplicate_similarity_threshold
        errors: list[str] = []

        for i in range(len(questions)):
            for j in range(i + 1, len(questions)):
                sim = cosine_similarity(embeddings[i], embeddings[j])
                if sim >= threshold:
                    errors.append(
                        f"Questions {questions[i].question_id} and {questions[j].question_id} "
                        f"are semantically too similar (similarity={sim:.2f} >= {threshold:.2f})."
                    )
        return errors

    def _check_source_grounding(
        self,
        questions: list[QuizQuestion],
        retrieved_chunks: list[RetrievedChunk],
    ) -> list[str]:
        """Verify each question and its correct answer are supported by retrieved chunks."""
        if not retrieved_chunks:
            return ["No retrieved chunks available to verify source grounding."]

        chunk_texts = [c.text for c in retrieved_chunks]
        chunk_embeddings = self.embedding_service.embed_texts(chunk_texts)
        chunk_tokens = [_content_tokens(c.text) for c in retrieved_chunks]

        q_texts = [
            f"{q.question} {q.options.get_text(q.correct_answer)} {q.explanation}"
            for q in questions
        ]
        q_embeddings = self.embedding_service.embed_texts(q_texts)

        errors: list[str] = []
        for idx, q in enumerate(questions):
            # Prefer chunks on the cited source pages when checking support
            cited_indices = [
                c_idx
                for c_idx, chunk in enumerate(retrieved_chunks)
                if chunk.page_number in q.source_pages
            ]
            candidate_indices = cited_indices or list(range(len(retrieved_chunks)))

            max_sem_sim = max(
                cosine_similarity(q_embeddings[idx], chunk_embeddings[c_idx])
                for c_idx in candidate_indices
            )
            q_tokens = _content_tokens(q_texts[idx])
            max_token_overlap = max(
                len(q_tokens & chunk_tokens[c_idx]) for c_idx in candidate_indices
            )

            is_supported = (max_sem_sim >= 0.45) or (
                max_sem_sim >= 0.22 and max_token_overlap >= 2
            )
            if not is_supported:
                errors.append(
                    f"Question {q.question_id} is not sufficiently grounded in the retrieved PDF excerpts."
                )

        return errors
