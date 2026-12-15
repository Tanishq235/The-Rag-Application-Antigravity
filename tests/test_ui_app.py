"""Headless Streamlit AppTest verification for IntelliQuiz AI UI flows."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import patch

import streamlit as st
from streamlit.testing.v1 import AppTest

from config.settings import Settings
from models.schemas import (
    ActiveQuiz,
    DocumentMetadata,
    ProcessingStage,
    ProcessingStatus,
    QuizAnswerRecord,
    QuizOptions,
    QuizQuestionPublic,
)
from src.embedding_service import EmbeddingService
from src.question_generator import AnswerKeyStore
from src.vector_store import VectorStore
from tests.test_retriever import DeterministicHashEncoder


def _seed_quiz_state() -> tuple[ActiveQuiz, AnswerKeyStore, DocumentMetadata]:
    opts = QuizOptions(A="Alpha", B="Beta", C="Gamma", D="Delta")
    public_qs = [
        QuizQuestionPublic(
            question_id=i,
            question=f"Sample RAG question {i}?",
            options=opts,
            source_pages=[i],
        )
        for i in range(1, 6)
    ]
    records = [
        QuizAnswerRecord(
            question_id=i,
            correct_answer="B",
            explanation=f"Beta is directly stated on page {i}.",
            source_pages=[i],
        )
        for i in range(1, 6)
    ]
    store = AnswerKeyStore()
    store.register_quiz("quiz_ui_01", "doc_ui_01", records)
    quiz = ActiveQuiz(quiz_id="quiz_ui_01", document_id="doc_ui_01", questions=public_qs)
    meta = DocumentMetadata(
        document_id="doc_ui_01",
        filename="sample_notes.pdf",
        file_size_bytes=4096,
        page_count=5,
        extracted_page_count=5,
        total_characters=1200,
        chunk_count=6,
    )
    return quiz, store, meta


def test_app_initial_render_and_quiz_submission_flow(tmp_path: Path) -> None:
    st.cache_resource.clear()
    app_path = Path(__file__).resolve().parent.parent / "app.py"
    settings = Settings(chroma_persist_dir=str(tmp_path / "chroma"))
    emb_service = EmbeddingService(settings=settings, encoder=DeterministicHashEncoder())
    store = VectorStore(settings=settings, persist_directory=tmp_path / "chroma")

    with (
        patch("src.embedding_service.EmbeddingService", return_value=emb_service),
        patch("src.vector_store.VectorStore", return_value=store),
    ):
        at = AppTest.from_file(app_path, default_timeout=15).run()
        assert not at.exception
        assert at.button(key="generate_quiz_disabled_btn").disabled

        # Seed a ready quiz state and switch to the quiz view
        quiz, answer_store, meta = _seed_quiz_state()
        at.session_state["answer_store"] = answer_store
        at.session_state["doc_metadata"] = meta
        at.session_state["processing_status"] = ProcessingStatus(
            stage=ProcessingStage.READY,
            progress=1.0,
            message="Ready!",
        )
        at.session_state["active_quiz"] = quiz
        at.session_state["current_view"] = "quiz"
        at.run()
        assert not at.exception
        assert len(at.radio) == 5

        # Select 4 correct answers ('B') and 1 incorrect ('A')
        for idx in range(4):
            at.radio[idx].set_value("B")
        at.radio[4].set_value("A")
        at.button(key="submit_quiz_btn").click().run()

        assert not at.exception
        assert at.session_state["current_view"] == "results"
        result = at.session_state["quiz_result"]
        assert result is not None
        assert result.correct_count == 4
        assert result.percentage == 80.0

        # Retake quiz resets answers and returns to quiz view
        at.button(key="retake_quiz_btn").click().run()
        assert not at.exception
        assert at.session_state["current_view"] == "quiz"
        assert at.session_state["quiz_result"] is None
        assert at.session_state["active_quiz"].quiz_id != "quiz_ui_01"
