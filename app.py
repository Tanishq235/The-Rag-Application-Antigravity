"""IntelliQuiz AI — Streamlit application entry point."""

from __future__ import annotations

import uuid

import streamlit as st

from config.settings import Settings, get_settings
from models.schemas import (
    ActiveQuiz,
    ProcessingStage,
    ProcessingStatus,
    QuizAnswerRecord,
)
from src.embedding_service import EmbeddingService
from src.question_generator import AnswerKeyStore
from src.vector_store import VectorStore
from ui.components import inject_saas_styles, render_sidebar
from ui.quiz_page import render_quiz_page
from ui.results_page import render_results_page
from ui.upload_page import generate_quiz_for_document, render_upload_page


st.set_page_config(
    page_title="IntelliQuiz AI — RAG PDF Quiz Platform",
    page_icon=":material/psychology:",
    layout="wide",
)


@st.cache_resource(max_entries=1, show_spinner=False)
def get_embedding_service() -> EmbeddingService:
    """Cache the local SentenceTransformer embedding service across reruns."""
    return EmbeddingService(settings=get_settings())


@st.cache_resource(max_entries=1, show_spinner=False)
def get_vector_store() -> VectorStore:
    """Cache the persistent ChromaDB vector store client across reruns."""
    return VectorStore(settings=get_settings())


def init_session_state() -> None:
    """Initialize all per-user Streamlit session state entries once."""
    if "answer_store" not in st.session_state:
        st.session_state.answer_store = AnswerKeyStore()
    if "processing_status" not in st.session_state:
        st.session_state.processing_status = ProcessingStatus(
            stage=ProcessingStage.IDLE,
            progress=0.0,
            message="Upload a PDF document to begin.",
        )
    st.session_state.setdefault("doc_metadata", None)
    st.session_state.setdefault("last_processed_signature", None)
    st.session_state.setdefault("attempted_signature", None)
    st.session_state.setdefault("uploader_version", 0)
    st.session_state.setdefault("active_quiz", None)
    st.session_state.setdefault("quiz_result", None)
    st.session_state.setdefault("current_view", "upload")
    st.session_state.setdefault("generation_error", None)
    st.session_state.setdefault("quiz_submit_warning", None)
    st.session_state.setdefault("quiz_submit_error", None)


def _navigate(target_view: str) -> None:
    st.session_state.current_view = target_view
    st.rerun()


def _reset_session() -> None:
    answer_store: AnswerKeyStore = st.session_state.answer_store
    answer_store.clear_all()
    st.session_state.processing_status = ProcessingStatus(
        stage=ProcessingStage.IDLE,
        progress=0.0,
        message="Session reset. Upload a PDF document to begin.",
    )
    st.session_state.doc_metadata = None
    st.session_state.last_processed_signature = None
    st.session_state.attempted_signature = None
    st.session_state.uploader_version = st.session_state.get("uploader_version", 0) + 1
    st.session_state.active_quiz = None
    st.session_state.quiz_result = None
    st.session_state.generation_error = None
    st.session_state.quiz_submit_warning = None
    st.session_state.quiz_submit_error = None
    st.session_state.current_view = "upload"
    st.rerun()


def _upload_another_pdf() -> None:
    answer_store: AnswerKeyStore = st.session_state.answer_store
    answer_store.clear_all()
    st.session_state.processing_status = ProcessingStatus(
        stage=ProcessingStage.IDLE,
        progress=0.0,
        message="Upload a new PDF document to begin.",
    )
    st.session_state.doc_metadata = None
    st.session_state.last_processed_signature = None
    st.session_state.attempted_signature = None
    st.session_state.uploader_version = st.session_state.get("uploader_version", 0) + 1
    st.session_state.active_quiz = None
    st.session_state.quiz_result = None
    st.session_state.generation_error = None
    st.session_state.quiz_submit_warning = None
    st.session_state.quiz_submit_error = None
    st.session_state.current_view = "upload"
    st.rerun()


def _clear_local_vector_store(vector_store: VectorStore) -> None:
    vector_store.clear_all()
    _reset_session()


def _retake_current_quiz() -> None:
    """Create a fresh quiz session ID for the same 5 questions while clearing old selections."""
    old_quiz: ActiveQuiz | None = st.session_state.get("active_quiz")
    answer_store: AnswerKeyStore = st.session_state.answer_store
    if old_quiz is None:
        _navigate("upload")
        return

    old_records = answer_store.get_answers(old_quiz.quiz_id)
    if not old_records:
        _navigate("upload")
        return

    new_quiz_id = uuid.uuid4().hex
    copied_records: list[QuizAnswerRecord] = [
        rec.model_copy() for rec in old_records.values()
    ]
    answer_store.clear_quiz(old_quiz.quiz_id)
    answer_store.register_quiz(
        quiz_id=new_quiz_id,
        document_id=old_quiz.document_id,
        records=copied_records,
    )

    st.session_state.active_quiz = ActiveQuiz(
        quiz_id=new_quiz_id,
        document_id=old_quiz.document_id,
        questions=[q.model_copy() for q in old_quiz.questions],
        submitted=False,
    )
    st.session_state.quiz_result = None
    st.session_state.quiz_submit_warning = None
    st.session_state.quiz_submit_error = None
    st.session_state.current_view = "quiz"
    st.rerun()


def _generate_new_questions(
    settings: Settings,
    embedding_service: EmbeddingService,
    vector_store: VectorStore,
) -> None:
    doc_meta = st.session_state.get("doc_metadata")
    if doc_meta is None:
        _navigate("upload")
        return
    answer_store: AnswerKeyStore = st.session_state.answer_store
    ok = generate_quiz_for_document(
        doc_metadata=doc_meta,
        settings=settings,
        embedding_service=embedding_service,
        vector_store=vector_store,
        answer_store=answer_store,
    )
    if ok:
        st.session_state.current_view = "quiz"
    st.rerun()


def main() -> None:
    settings = get_settings()
    init_session_state()
    inject_saas_styles()

    embedding_service = get_embedding_service()
    vector_store = get_vector_store()
    answer_store: AnswerKeyStore = st.session_state.answer_store

    current_view: str = st.session_state.current_view
    doc_metadata = st.session_state.get("doc_metadata")

    render_sidebar(
        settings=settings,
        current_view=current_view,
        doc_metadata=doc_metadata,
        on_navigate=_navigate,
        on_reset_session=_reset_session,
        on_clear_vectors=lambda: _clear_local_vector_store(vector_store),
    )

    if current_view == "quiz" and st.session_state.get("active_quiz") is not None:
        render_quiz_page(
            active_quiz=st.session_state.active_quiz,
            doc_metadata=doc_metadata,
            answer_store=answer_store,
            on_submitted=lambda: _navigate("results"),
            on_back_to_upload=lambda: _navigate("upload"),
        )
    elif current_view == "results" and st.session_state.get("quiz_result") is not None:
        render_results_page(
            result=st.session_state.quiz_result,
            doc_metadata=doc_metadata,
            on_retake_quiz=_retake_current_quiz,
            on_generate_new_quiz=lambda: _generate_new_questions(
                settings=settings,
                embedding_service=embedding_service,
                vector_store=vector_store,
            ),
            on_upload_another=_upload_another_pdf,
            on_reset_session=_reset_session,
        )
    else:
        render_upload_page(
            settings=settings,
            embedding_service=embedding_service,
            vector_store=vector_store,
            answer_store=answer_store,
            on_start_quiz=lambda: _navigate("quiz"),
        )


if __name__ == "__main__":
    main()
