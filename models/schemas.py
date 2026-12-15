"""Pydantic data models for document processing, RAG retrieval, quizzes, and evaluation."""

from __future__ import annotations

from enum import Enum
from typing import Literal, Optional

from pydantic import BaseModel, Field, field_validator, model_validator

OptionKey = Literal["A", "B", "C", "D"]
OPTION_KEYS: tuple[OptionKey, ...] = ("A", "B", "C", "D")


class ProcessingStage(str, Enum):
    """Document ingestion and RAG indexing lifecycle stages."""

    IDLE = "Idle"
    UPLOADING = "Uploading"
    PROCESSING_PDF = "Processing PDF"
    EXTRACTING_TEXT = "Extracting Text"
    GENERATING_EMBEDDINGS = "Generating Embeddings"
    INDEXING_DOCUMENTS = "Indexing Documents"
    READY = "Ready"
    ERROR = "Error"


class ProcessingStatus(BaseModel):
    """Tracks current document-processing state for UI reporting."""

    stage: ProcessingStage = ProcessingStage.IDLE
    progress: float = Field(default=0.0, ge=0.0, le=1.0)
    message: str = Field(default="Upload a PDF document to begin.")
    error_detail: Optional[str] = Field(default=None)


class PageContent(BaseModel):
    """Extracted and cleaned text for a single PDF page."""

    page_number: int = Field(..., ge=1)
    text: str = Field(..., min_length=1)
    char_count: int = Field(..., ge=1)


class DocumentMetadata(BaseModel):
    """Metadata describing an uploaded and processed PDF document."""

    document_id: str = Field(..., min_length=8)
    filename: str = Field(..., min_length=1)
    file_size_bytes: int = Field(..., ge=1)
    page_count: int = Field(..., ge=1)
    extracted_page_count: int = Field(..., ge=1)
    total_characters: int = Field(..., ge=1)
    chunk_count: int = Field(default=0, ge=0)
    already_indexed: bool = Field(default=False)
    title: Optional[str] = Field(default=None)


class ProcessedDocument(BaseModel):
    """Full result of PDF extraction prior to chunking."""

    metadata: DocumentMetadata
    pages: list[PageContent] = Field(..., min_length=1)


class TextChunk(BaseModel):
    """A single overlapping chunk of text with source traceability."""

    chunk_id: str = Field(..., min_length=1)
    document_id: str = Field(..., min_length=8)
    source_filename: str = Field(..., min_length=1)
    page_number: int = Field(..., ge=1)
    chunk_index: int = Field(..., ge=0)
    text: str = Field(..., min_length=1)


class RetrievedChunk(BaseModel):
    """A chunk retrieved from the vector database during RAG search."""

    chunk_id: str
    document_id: str
    source_filename: str
    page_number: int = Field(..., ge=1)
    chunk_index: int = Field(default=0, ge=0)
    text: str
    score: Optional[float] = Field(default=None)


class QuizOptions(BaseModel):
    """Four distinct multiple-choice answer options keyed A through D."""

    A: str = Field(..., min_length=1)
    B: str = Field(..., min_length=1)
    C: str = Field(..., min_length=1)
    D: str = Field(..., min_length=1)

    @field_validator("A", "B", "C", "D")
    @classmethod
    def _strip_non_empty(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("Option text must not be empty.")
        return cleaned

    @model_validator(mode="after")
    def _ensure_unique_options(self) -> "QuizOptions":
        normalized = [self.A.lower(), self.B.lower(), self.C.lower(), self.D.lower()]
        if len(set(normalized)) != 4:
            raise ValueError("All four options (A, B, C, D) must be unique.")
        return self

    def as_dict(self) -> dict[OptionKey, str]:
        """Return options as an ordered dictionary keyed A-D."""
        return {"A": self.A, "B": self.B, "C": self.C, "D": self.D}

    def get_text(self, key: OptionKey) -> str:
        """Return option text for key A, B, C, or D."""
        return getattr(self, key)


class QuizQuestion(BaseModel):
    """Complete generated MCQ including answer key and source page references."""

    question_id: int = Field(..., ge=1, le=5)
    question: str = Field(..., min_length=5)
    options: QuizOptions
    correct_answer: OptionKey
    explanation: str = Field(..., min_length=5)
    source_pages: list[int] = Field(default_factory=list)

    @field_validator("question", "explanation")
    @classmethod
    def _strip_text(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("Text field must not be empty.")
        return cleaned

    @field_validator("source_pages")
    @classmethod
    def _validate_pages(cls, pages: list[int]) -> list[int]:
        if not pages:
            raise ValueError("At least one valid source page reference is required.")
        for page in pages:
            if page < 1:
                raise ValueError(f"Source page numbers must be >= 1, got {page}.")
        return sorted(set(pages))


class QuizPayload(BaseModel):
    """Structured LLM output containing exactly five validated MCQs."""

    questions: list[QuizQuestion] = Field(..., min_length=5, max_length=5)

    @model_validator(mode="after")
    def _validate_quiz_integrity(self) -> "QuizPayload":
        if len(self.questions) != 5:
            raise ValueError(f"Expected exactly 5 questions, got {len(self.questions)}.")
        ids = [q.question_id for q in self.questions]
        if len(set(ids)) != 5:
            raise ValueError("Question IDs must be unique across all 5 questions.")
        prompts = [q.question.strip().lower() for q in self.questions]
        if len(set(prompts)) != 5:
            raise ValueError("Duplicate question prompts detected.")
        return self


class QuizQuestionPublic(BaseModel):
    """Frontend-safe MCQ representation without answer key or explanation."""

    question_id: int = Field(..., ge=1, le=5)
    question: str
    options: QuizOptions
    source_pages: list[int] = Field(default_factory=list)


class QuizAnswerRecord(BaseModel):
    """Server-side answer key entry kept separate from frontend question data."""

    question_id: int = Field(..., ge=1, le=5)
    correct_answer: OptionKey
    explanation: str
    source_pages: list[int] = Field(default_factory=list)


class ActiveQuiz(BaseModel):
    """Active frontend quiz payload linked to quiz_id and document_id."""

    quiz_id: str
    document_id: str
    questions: list[QuizQuestionPublic] = Field(..., min_length=5, max_length=5)
    submitted: bool = Field(default=False)


class QuestionEvaluation(BaseModel):
    """Evaluation breakdown for a single question after quiz submission."""

    question_id: int
    question: str
    options: QuizOptions
    selected_answer: Optional[OptionKey]
    correct_answer: OptionKey
    is_correct: bool
    explanation: str
    source_pages: list[int]


class QuizResult(BaseModel):
    """Deterministic Python evaluation results for a submitted quiz."""

    quiz_id: str
    document_id: str
    total_questions: int = Field(default=5)
    correct_count: int = Field(..., ge=0, le=5)
    incorrect_count: int = Field(..., ge=0, le=5)
    unanswered_count: int = Field(..., ge=0, le=5)
    percentage: float = Field(..., ge=0.0, le=100.0)
    evaluations: list[QuestionEvaluation] = Field(..., min_length=5, max_length=5)
