"""Orchestrates RAG context formatting, Gemini MCQ generation, validation, and answer isolation."""

from __future__ import annotations

import uuid
from typing import Optional

from config.settings import Settings, get_settings
from models.schemas import (
    ActiveQuiz,
    DocumentMetadata,
    QuizAnswerRecord,
    QuizPayload,
    QuizQuestionPublic,
    RetrievedChunk,
)
from src.llm_service import GeminiLLMService, LLMResponseFormatError, LLMServiceError
from src.quiz_validator import QuizValidator
from src.retriever import RAGRetriever


class QuizGenerationError(Exception):
    """Raised when five valid, grounded, non-duplicate MCQs cannot be generated."""

    def __init__(self, message: str) -> None:
        super().__init__(message)
        self.user_message = message


class AnswerKeyStore:
    """Server-side answer key and submission-lock store isolated from UI question payloads."""

    def __init__(self) -> None:
        self._answer_keys: dict[str, dict[int, QuizAnswerRecord]] = {}
        self._quiz_documents: dict[str, str] = {}
        self._submitted_quizzes: set[str] = set()

    def register_quiz(
        self,
        quiz_id: str,
        document_id: str,
        records: list[QuizAnswerRecord],
    ) -> None:
        """Store answer key records for a newly generated quiz."""
        self._answer_keys[quiz_id] = {rec.question_id: rec for rec in records}
        self._quiz_documents[quiz_id] = document_id

    def get_answers(self, quiz_id: str) -> Optional[dict[int, QuizAnswerRecord]]:
        """Retrieve server-side answer key mapping for quiz_id."""
        return self._answer_keys.get(quiz_id)

    def get_document_id(self, quiz_id: str) -> Optional[str]:
        """Return document_id associated with quiz_id."""
        return self._quiz_documents.get(quiz_id)

    def is_submitted(self, quiz_id: str) -> bool:
        """Return True if quiz_id has already been submitted."""
        return quiz_id in self._submitted_quizzes

    def mark_submitted(self, quiz_id: str) -> None:
        """Lock quiz_id against duplicate submissions."""
        self._submitted_quizzes.add(quiz_id)

    def clear_quiz(self, quiz_id: str) -> None:
        """Remove a specific quiz's answer key and submission state."""
        self._answer_keys.pop(quiz_id, None)
        self._quiz_documents.pop(quiz_id, None)
        self._submitted_quizzes.discard(quiz_id)

    def clear_all(self) -> None:
        """Erase all stored answer keys and submission records."""
        self._answer_keys.clear()
        self._quiz_documents.clear()
        self._submitted_quizzes.clear()


class QuestionGenerator:
    """Generates, validates, and secures 5 RAG-grounded MCQs from retrieved chunks."""

    def __init__(
        self,
        llm_service: GeminiLLMService,
        validator: QuizValidator,
        settings: Optional[Settings] = None,
    ) -> None:
        self.llm_service = llm_service
        self.validator = validator
        self.settings = settings or get_settings()

    @staticmethod
    def build_prompt(
        doc_metadata: DocumentMetadata,
        chunks: list[RetrievedChunk],
        corrective_feedback: Optional[list[str]] = None,
    ) -> str:
        """Construct the grounded MCQ generation prompt with optional retry feedback."""
        context_block = RAGRetriever.format_context(chunks)
        available_pages = sorted({c.page_number for c in chunks})

        base_prompt = f"""Generate a 5-question multiple-choice quiz strictly based on the following retrieved excerpts from the PDF document "{doc_metadata.filename}".

Available retrieved page numbers: {available_pages}

REQUIREMENTS:
1. Generate EXACTLY 5 questions with question_id values 1, 2, 3, 4, and 5.
2. Each question must have EXACTLY 4 distinct, plausible options labeled "A", "B", "C", and "D".
3. Exactly ONE option must be unambiguously correct (`correct_answer` must be "A", "B", "C", or "D").
4. Cover diverse concepts across the retrieved excerpts; do NOT write repetitive questions on the same point.
5. Include a balanced mix of factual, conceptual, and application-based questions where supported by the text.
6. Every question, correct answer, and explanation must be strictly grounded in the excerpts below. Do NOT use outside knowledge.
7. Set `source_pages` to a non-empty list of integer page numbers from {available_pages} where the supporting evidence appears.
8. Keep `explanation` concise (1-2 sentences) and grounded in the document.

RETRIEVED DOCUMENT EXCERPTS:
{context_block}
"""
        if corrective_feedback:
            feedback_lines = "\n".join(f"- {issue}" for issue in corrective_feedback)
            base_prompt += (
                "\nPREVIOUS ATTEMPT FAILED VALIDATION. FIX ALL ISSUES BELOW:\n"
                f"{feedback_lines}\n"
            )
        return base_prompt

    def generate_quiz(
        self,
        doc_metadata: DocumentMetadata,
        retrieved_chunks: list[RetrievedChunk],
        answer_store: AnswerKeyStore,
    ) -> ActiveQuiz:
        """Run generation + validation + corrective retry loop and isolate answer keys."""
        if not retrieved_chunks:
            raise QuizGenerationError(
                "No relevant document chunks were retrieved to generate a quiz."
            )

        max_attempts = self.settings.max_generation_attempts
        corrective_feedback: list[str] = []
        validated_payload: Optional[QuizPayload] = None

        for _attempt in range(1, max_attempts + 1):
            prompt = self.build_prompt(
                doc_metadata=doc_metadata,
                chunks=retrieved_chunks,
                corrective_feedback=corrective_feedback or None,
            )
            try:
                raw_data = self.llm_service.generate_quiz_payload(prompt)
            except LLMResponseFormatError as exc:
                corrective_feedback = [exc.user_message]
                continue
            except LLMServiceError as exc:
                raise QuizGenerationError(exc.user_message) from exc

            result = self.validator.validate(
                raw_payload=raw_data,
                retrieved_chunks=retrieved_chunks,
                total_document_pages=doc_metadata.page_count,
            )
            if result.is_valid and result.payload is not None:
                validated_payload = result.payload
                break
            corrective_feedback = result.errors

        if validated_payload is None:
            summary = "; ".join(corrective_feedback[:3]) if corrective_feedback else "Validation failed."
            raise QuizGenerationError(
                f"Could not generate 5 valid, non-repetitive questions after {max_attempts} attempts. "
                f"Details: {summary}"
            )

        quiz_id = uuid.uuid4().hex
        public_questions: list[QuizQuestionPublic] = []
        answer_records: list[QuizAnswerRecord] = []

        ordered_questions = sorted(validated_payload.questions, key=lambda q: q.question_id)
        for q in ordered_questions:
            public_questions.append(
                QuizQuestionPublic(
                    question_id=q.question_id,
                    question=q.question,
                    options=q.options,
                    source_pages=q.source_pages,
                )
            )
            answer_records.append(
                QuizAnswerRecord(
                    question_id=q.question_id,
                    correct_answer=q.correct_answer,
                    explanation=q.explanation,
                    source_pages=q.source_pages,
                )
            )

        answer_store.register_quiz(
            quiz_id=quiz_id,
            document_id=doc_metadata.document_id,
            records=answer_records,
        )

        return ActiveQuiz(
            quiz_id=quiz_id,
            document_id=doc_metadata.document_id,
            questions=public_questions,
            submitted=False,
        )
