"""Reusable Streamlit UI components, styling helpers, and status indicators."""

from __future__ import annotations

import html
from typing import Callable, Optional

import streamlit as st

from config.settings import Settings
from models.schemas import (
    DocumentMetadata,
    ProcessingStage,
    ProcessingStatus,
)

PIPELINE_STAGES: list[ProcessingStage] = [
    ProcessingStage.UPLOADING,
    ProcessingStage.PROCESSING_PDF,
    ProcessingStage.EXTRACTING_TEXT,
    ProcessingStage.GENERATING_EMBEDDINGS,
    ProcessingStage.INDEXING_DOCUMENTS,
    ProcessingStage.READY,
]


def inject_saas_styles() -> None:
    """Inject lightweight scoped CSS for SaaS hero banner and result option cards."""
    st.html(
        """
        <style>
        .iq-hero {
            background: linear-gradient(135deg, #4F46E5 0%, #3730A3 55%, #1E1B4B 100%);
            color: #FFFFFF;
            padding: 1.5rem 1.75rem;
            border-radius: 14px;
            margin-bottom: 1rem;
            box-shadow: 0 8px 24px rgba(79, 70, 229, 0.16);
        }
        .iq-hero-title {
            font-size: 1.75rem;
            font-weight: 700;
            margin: 0 0 0.35rem 0;
            letter-spacing: -0.02em;
            color: #FFFFFF;
        }
        .iq-hero-sub {
            font-size: 0.96rem;
            margin: 0;
            color: #E0E7FF;
            line-height: 1.5;
        }
        .iq-option-card {
            padding: 0.65rem 0.9rem;
            border-radius: 8px;
            border: 1px solid #CBD5E1;
            margin-bottom: 0.45rem;
            font-size: 0.94rem;
            line-height: 1.4;
        }
        .iq-option-correct {
            background-color: #ECFDF5;
            border-color: #16A34A;
            color: #14532D;
            font-weight: 600;
        }
        .iq-option-wrong {
            background-color: #FEF2F2;
            border-color: #DC2626;
            color: #7F1D1D;
            font-weight: 600;
        }
        .iq-option-neutral {
            background-color: rgba(148, 163, 184, 0.08);
            border-color: rgba(148, 163, 184, 0.35);
        }
        .iq-step-row {
            display: flex;
            flex-wrap: wrap;
            gap: 0.5rem;
            margin: 0.5rem 0 0.75rem 0;
        }
        .iq-step-pill {
            padding: 0.3rem 0.7rem;
            border-radius: 999px;
            font-size: 0.8rem;
            font-weight: 600;
            border: 1px solid rgba(148, 163, 184, 0.35);
        }
        .iq-step-done {
            background-color: #ECFDF5;
            border-color: #16A34A;
            color: #14532D;
        }
        .iq-step-active {
            background-color: #EEF2FF;
            border-color: #4F46E5;
            color: #3730A3;
        }
        .iq-step-error {
            background-color: #FEF2F2;
            border-color: #DC2626;
            color: #7F1D1D;
        }
        .iq-step-pending {
            background-color: rgba(148, 163, 184, 0.1);
            color: #64748B;
        }
        </style>
        """
    )


def render_brand_header() -> None:
    """Render the IntelliQuiz AI branded hero banner."""
    st.html(
        """
        <div class="iq-hero">
            <div class="iq-hero-title">IntelliQuiz AI</div>
            <p class="iq-hero-sub">
                Upload any text-based PDF to index it in a local ChromaDB vector store,
                retrieve diverse context via semantic search &amp; MMR, and test your mastery
                with five strictly grounded multiple-choice questions.
            </p>
        </div>
        """
    )


def render_processing_status(status: ProcessingStatus) -> None:
    """Display the 7-stage document processing status pipeline and progress bar."""
    with st.container(border=True):
        st.subheader("Document processing status", icon=":material/sync:")

        stage = status.stage
        active_idx = (
            PIPELINE_STAGES.index(stage) if stage in PIPELINE_STAGES else -1
        )

        pills_html: list[str] = ['<div class="iq-step-row">']
        for idx, s in enumerate(PIPELINE_STAGES):
            if stage == ProcessingStage.READY:
                css_cls = "iq-step-done"
                prefix = "✓ "
            elif stage == ProcessingStage.ERROR:
                if status.progress > 0 and idx == min(
                    int(status.progress * len(PIPELINE_STAGES)),
                    len(PIPELINE_STAGES) - 1,
                ):
                    css_cls = "iq-step-error"
                    prefix = "✕ "
                elif idx < int(status.progress * len(PIPELINE_STAGES)):
                    css_cls = "iq-step-done"
                    prefix = "✓ "
                else:
                    css_cls = "iq-step-pending"
                    prefix = ""
            elif idx < active_idx:
                css_cls = "iq-step-done"
                prefix = "✓ "
            elif idx == active_idx:
                css_cls = "iq-step-active"
                prefix = "● "
            else:
                css_cls = "iq-step-pending"
                prefix = ""

            pills_html.append(
                f'<span class="iq-step-pill {css_cls}">{prefix}{html.escape(s.value)}</span>'
            )

        if stage == ProcessingStage.ERROR:
            pills_html.append('<span class="iq-step-pill iq-step-error">✕ Error</span>')

        pills_html.append("</div>")
        st.html("".join(pills_html))

        st.progress(status.progress, text=f"Stage: {stage.value}")

        if stage == ProcessingStage.ERROR:
            st.error(
                status.error_detail or status.message,
                icon=":material/error:",
            )
        elif stage == ProcessingStage.READY:
            st.success(status.message, icon=":material/check_circle:")
        elif stage == ProcessingStage.IDLE:
            st.caption(status.message)
        else:
            st.info(status.message, icon=":material/hourglass_top:")


def render_document_summary(meta: DocumentMetadata) -> None:
    """Display extracted metadata metrics for the currently ready PDF."""
    with st.container(border=True):
        header_cols = st.columns([3, 1], vertical_alignment="center")
        with header_cols[0]:
            st.subheader(meta.filename, icon=":material/description:")
            if meta.title:
                st.caption(f"Document title: {meta.title}")
            st.caption(f"Document ID: `{meta.document_id[:16]}...`")
        with header_cols[1]:
            if meta.already_indexed:
                st.badge("Cached in ChromaDB", icon=":material/bolt:", color="blue")
            else:
                st.badge("Newly indexed", icon=":material/check:", color="green")

        size_kb = max(1, meta.file_size_bytes // 1024)
        size_label = f"{size_kb / 1024:.2f} MB" if size_kb >= 1024 else f"{size_kb} KB"

        grid = st.grid(4)
        grid.metric("Pages", str(meta.page_count), border=True, height="stretch")
        grid.metric(
            "Text pages",
            str(meta.extracted_page_count),
            border=True,
            height="stretch",
        )
        grid.metric("Indexed chunks", str(meta.chunk_count), border=True, height="stretch")
        grid.metric("File size", size_label, border=True, height="stretch")


def render_sidebar(
    settings: Settings,
    current_view: str,
    doc_metadata: Optional[DocumentMetadata],
    on_navigate: Callable[[str], None],
    on_reset_session: Callable[[], None],
    on_clear_vectors: Callable[[], None],
) -> None:
    """Render sidebar navigation, RAG configuration summary, and reset controls."""
    with st.sidebar:
        st.title("IntelliQuiz AI", icon=":material/psychology:")
        st.caption("RAG-powered PDF assessment platform")

        st.subheader("Workspace", icon=":material/explore:")
        if st.button(
            "Upload & generate",
            key="nav_upload",
            icon=":material/upload_file:",
            type="primary" if current_view == "upload" else "secondary",
            width="stretch",
        ):
            on_navigate("upload")

        has_quiz = st.session_state.get("active_quiz") is not None
        if st.button(
            "Active quiz",
            key="nav_quiz",
            icon=":material/quiz:",
            type="primary" if current_view == "quiz" else "secondary",
            disabled=not has_quiz,
            width="stretch",
        ):
            on_navigate("quiz")

        has_result = st.session_state.get("quiz_result") is not None
        if st.button(
            "Quiz results",
            key="nav_results",
            icon=":material/analytics:",
            type="primary" if current_view == "results" else "secondary",
            disabled=not has_result,
            width="stretch",
        ):
            on_navigate("results")

        st.space("small")
        st.subheader("RAG pipeline config", icon=":material/tune:")
        st.caption(f"LLM: `{settings.gemini_model}`")
        st.caption(f"Embeddings: `{settings.embedding_model}`")
        st.caption(f"Chunking: `{settings.chunk_size}` chars / `{settings.chunk_overlap}` overlap")
        st.caption(f"Top-K retrieval: `{settings.retrieval_top_k}` chunks (MMR)")

        if doc_metadata is not None:
            st.caption(f"Active PDF: `{doc_metadata.filename}`")

        st.space("small")
        st.subheader("Session & data", icon=":material/security:")
        if st.button(
            "Reset current session",
            key="sidebar_reset_session",
            icon=":material/restart_alt:",
            width="stretch",
        ):
            on_reset_session()

        if st.button(
            "Clear local vector store",
            key="sidebar_clear_vectors",
            icon=":material/delete_sweep:",
            width="stretch",
        ):
            on_clear_vectors()
