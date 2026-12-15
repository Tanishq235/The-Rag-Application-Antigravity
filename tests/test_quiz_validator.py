"""Unit tests for MCQ validation, semantic duplicate checks, grounding, retries, and answer isolation."""

from __future__ import annotations

from typing import Any

import pytest

from config.settings import Settings
from models.schemas import DocumentMetadata, RetrievedChunk
from src.embedding_service import EmbeddingService
from src.llm_service import LLMResponseFormatError
from src.question_generator import AnswerKeyStore, QuestionGenerator, QuizGenerationError
from src.quiz_validator import QuizValidator
from tests.test_retriever import DeterministicHashEncoder


def _sample_chunks() -> list[RetrievedChunk]:
    return [
        RetrievedChunk(
            chunk_id="doc_p1_c0",
            document_id="doc_12345678",
            source_filename="rag_paper.pdf",
            page_number=1,
            chunk_index=0,
            text="Retrieval-Augmented Generation retrieves relevant external passages before LLM generation.",
        ),
        RetrievedChunk(
            chunk_id="doc_p2_c1",
            document_id="doc_12345678",
            source_filename="rag_paper.pdf",
            page_number=2,
            chunk_index=1,
            text="PyMuPDF extracts text per page while preserving page numbers and document metadata.",
        ),
        RetrievedChunk(
            chunk_id="doc_p3_c2",
            document_id="doc_12345678",
            source_filename="rag_paper.pdf",
            page_number=3,
            chunk_index=2,
            text="Sentence Transformers encode text chunks into dense local embedding vectors.",
        ),
        RetrievedChunk(
            chunk_id="doc_p4_c3",
            document_id="doc_12345678",
            source_filename="rag_paper.pdf",
            page_number=4,
            chunk_index=3,
            text="ChromaDB persists embeddings locally and supports metadata filtering by document ID.",
        ),
        RetrievedChunk(
            chunk_id="doc_p5_c4",
            document_id="doc_12345678",
            source_filename="rag_paper.pdf",
            page_number=5,
            chunk_index=4,
            text="Pydantic enforces strict JSON schema validation on generated quiz questions.",
        ),
    ]


def _valid_payload() -> dict[str, Any]:
    return {
        "questions": [
            {
                "question_id": 1,
                "question": "What does Retrieval-Augmented Generation do before LLM generation?",
                "options": {
                    "A": "Deletes old database tables",
                    "B": "Retrieves relevant external passages",
                    "C": "Compresses image pixels",
                    "D": "Replaces Python interpreters",
                },
                "correct_answer": "B",
                "explanation": "RAG retrieves relevant external passages before generating an answer.",
                "source_pages": [1],
            },
            {
                "question_id": 2,
                "question": "Which library extracts text per page while preserving page numbers?",
                "options": {
                    "A": "PyMuPDF",
                    "B": "NumPy",
                    "C": "Matplotlib",
                    "D": "Seaborn",
                },
                "correct_answer": "A",
                "explanation": "PyMuPDF extracts per-page text and preserves metadata.",
                "source_pages": [2],
            },
            {
                "question_id": 3,
                "question": "What do Sentence Transformers produce from text chunks?",
                "options": {
                    "A": "HTML stylesheets",
                    "B": "Binary zip archives",
                    "C": "Dense local embedding vectors",
                    "D": "SQL triggers",
                },
                "correct_answer": "C",
                "explanation": "Sentence Transformers encode chunks into dense local embedding vectors.",
                "source_pages": [3],
            },
            {
                "question_id": 4,
                "question": "How does ChromaDB isolate vectors across different uploaded files?",
                "options": {
                    "A": "By resizing fonts",
                    "B": "By metadata filtering with document ID",
                    "C": "By disabling persistence",
                    "D": "By sorting alphabetically",
                },
                "correct_answer": "B",
                "explanation": "ChromaDB filters queries using the document ID metadata field.",
                "source_pages": [4],
            },
            {
                "question_id": 5,
                "question": "Which tool enforces strict JSON schema validation on generated quizzes?",
                "options": {
                    "A": "Pillow",
                    "B": "Requests",
                    "C": "Tkinter",
                    "D": "Pydantic",
                },
                "correct_answer": "D",
                "explanation": "Pydantic validates the structured quiz schema.",
                "source_pages": [5],
            },
        ]
    }


def _doc_meta() -> DocumentMetadata:
    return DocumentMetadata(
        document_id="doc_12345678",
        filename="rag_paper.pdf",
        file_size_bytes=2048,
        page_count=5,
        extracted_page_count=5,
        total_characters=500,
        chunk_count=5,
    )


def test_valid_quiz_passes_validation() -> None:
    settings = Settings()
    emb_service = EmbeddingService(settings=settings, encoder=DeterministicHashEncoder())
    validator = QuizValidator(embedding_service=emb_service, settings=settings)

    result = validator.validate(_valid_payload(), _sample_chunks(), total_document_pages=5)
    assert result.is_valid
    assert result.payload is not None
    assert len(result.payload.questions) == 5


def test_validator_rejects_wrong_question_count_and_duplicate_options() -> None:
    settings = Settings()
    emb_service = EmbeddingService(settings=settings, encoder=DeterministicHashEncoder())
    validator = QuizValidator(embedding_service=emb_service, settings=settings)

    fewer = _valid_payload()
    fewer["questions"] = fewer["questions"][:4]
    res_fewer = validator.validate(fewer, _sample_chunks(), total_document_pages=5)
    assert not res_fewer.is_valid

    dup_opts = _valid_payload()
    dup_opts["questions"][0]["options"]["C"] = dup_opts["questions"][0]["options"]["B"]
    res_dup = validator.validate(dup_opts, _sample_chunks(), total_document_pages=5)
    assert not res_dup.is_valid


def test_validator_detects_semantic_duplicates_and_ungrounded_questions() -> None:
    settings = Settings(duplicate_similarity_threshold=0.80)
    emb_service = EmbeddingService(settings=settings, encoder=DeterministicHashEncoder())
    validator = QuizValidator(embedding_service=emb_service, settings=settings)

    dup_q = _valid_payload()
    dup_q["questions"][1] = {
        **dup_q["questions"][0],
        "question_id": 2,
        "question": "What does Retrieval-Augmented Generation perform before LLM generation?",
    }
    res_dup = validator.validate(dup_q, _sample_chunks(), total_document_pages=5)
    assert not res_dup.is_valid
    assert any("similar" in err.lower() for err in res_dup.errors)

    ungrounded = _valid_payload()
    ungrounded["questions"][0]["question"] = "Which Italian pasta sauce uses basil and pine nuts?"
    ungrounded["questions"][0]["options"] = {
        "A": "Marinara",
        "B": "Pesto Genovese",
        "C": "Alfredo",
        "D": "Carbonara",
    }
    ungrounded["questions"][0]["explanation"] = "Pesto is made with fresh basil leaves and pine nuts."
    res_ungrounded = validator.validate(ungrounded, _sample_chunks(), total_document_pages=5)
    assert not res_ungrounded.is_valid
    assert any("grounded" in err.lower() for err in res_ungrounded.errors)


class StubLLMService:
    """Mock Gemini service that simulates malformed JSON and validation retries."""

    def __init__(self, responses: list[Any]) -> None:
        self._responses = list(responses)
        self.prompts_received: list[str] = []

    def generate_quiz_payload(self, prompt: str, max_api_retries: int = 3) -> dict[str, Any]:
        self.prompts_received.append(prompt)
        item = self._responses.pop(0)
        if isinstance(item, Exception):
            raise item
        return item


def test_question_generator_retries_and_isolates_answer_key() -> None:
    settings = Settings(max_generation_attempts=3)
    emb_service = EmbeddingService(settings=settings, encoder=DeterministicHashEncoder())
    validator = QuizValidator(embedding_service=emb_service, settings=settings)

    bad_payload = _valid_payload()
    bad_payload["questions"] = bad_payload["questions"][:3]

    stub_llm = StubLLMService(
        [
            LLMResponseFormatError("Malformed JSON from model"),
            bad_payload,
            _valid_payload(),
        ]
    )
    generator = QuestionGenerator(
        llm_service=stub_llm,  # type: ignore[arg-type]
        validator=validator,
        settings=settings,
    )
    answer_store = AnswerKeyStore()
    active_quiz = generator.generate_quiz(_doc_meta(), _sample_chunks(), answer_store)

    assert len(stub_llm.prompts_received) == 3
    assert "PREVIOUS ATTEMPT FAILED" in stub_llm.prompts_received[1]
    assert "PREVIOUS ATTEMPT FAILED" in stub_llm.prompts_received[2]

    # Verify UI-facing quiz exposes no answer keys or explanations
    assert len(active_quiz.questions) == 5
    for q in active_quiz.questions:
        dumped = q.model_dump()
        assert "correct_answer" not in dumped
        assert "explanation" not in dumped

    stored = answer_store.get_answers(active_quiz.quiz_id)
    assert stored is not None
    assert len(stored) == 5
    assert answer_store.get_document_id(active_quiz.quiz_id) == "doc_12345678"


def test_question_generator_raises_when_all_attempts_fail() -> None:
    settings = Settings(max_generation_attempts=2)
    emb_service = EmbeddingService(settings=settings, encoder=DeterministicHashEncoder())
    validator = QuizValidator(embedding_service=emb_service, settings=settings)

    bad_payload = _valid_payload()
    bad_payload["questions"] = bad_payload["questions"][:2]

    stub_llm = StubLLMService([bad_payload, bad_payload])
    generator = QuestionGenerator(
        llm_service=stub_llm,  # type: ignore[arg-type]
        validator=validator,
        settings=settings,
    )
    with pytest.raises(QuizGenerationError):
        generator.generate_quiz(_doc_meta(), _sample_chunks(), AnswerKeyStore())
