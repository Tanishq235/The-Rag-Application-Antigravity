"""Upload dashboard and RAG indexing + quiz generation page."""

from __future__ import annotations

from typing import Callable

import streamlit as st

from config.settings import Settings
from models.schemas import (
    DocumentMetadata,
    ProcessingStage,
    ProcessingStatus,
)
from src.document_processor import (
    DocumentProcessingError,
    DocumentProcessor,
    compute_document_fingerprint,
)
from src.embedding_service import EmbeddingError, EmbeddingService
from src.question_generator import (
    AnswerKeyStore,
    QuestionGenerator,
    QuizGenerationError,
)
from src.quiz_validator import QuizValidator
from src.llm_service import GeminiLLMService
from src.retriever import RAGRetriever, RetrievalError
from src.text_chunker import TextChunker
from src.vector_store import VectorStore, VectorStoreError
from ui.components import (
    render_brand_header,
    render_document_summary,
    render_processing_status,
)


def _run_document_pipeline(
    filename: str,
    file_bytes: bytes,
    mime_type: str | None,
    settings: Settings,
    embedding_service: EmbeddingService,
    vector_store: VectorStore,
    status_slot: st.delta_generator.DeltaGenerator,
) -> None:
    """Execute the 6-stage PDF ingestion & ChromaDB indexing pipeline with live status updates."""

    def update_status(
        stage: ProcessingStage,
        progress: float,
        message: str,
        error_detail: str | None = None,
    ) -> None:
        status = ProcessingStatus(
            stage=stage,
            progress=progress,
            message=message,
            error_detail=error_detail,
        )
        st.session_state.processing_status = status
        with status_slot.container():
            render_processing_status(status)

    current_stage = ProcessingStage.UPLOADING
    current_progress = 0.15
    try:
        update_status(
            ProcessingStage.UPLOADING,
            0.15,
            f"Validating upload '{filename}'...",
        )
        processor = DocumentProcessor(settings=settings)
        processor.validate_upload(
            filename=filename,
            file_bytes=file_bytes,
            mime_type=mime_type,
        )

        current_stage = ProcessingStage.PROCESSING_PDF
        current_progress = 0.30
        update_status(
            ProcessingStage.PROCESSING_PDF,
            0.30,
            "Opening PDF and checking document structure...",
        )

        current_stage = ProcessingStage.EXTRACTING_TEXT
        current_progress = 0.48
        update_status(
            ProcessingStage.EXTRACTING_TEXT,
            0.48,
            "Extracting and cleaning page-level text with PyMuPDF...",
        )
        processed = processor.process_pdf(
            filename=filename,
            file_bytes=file_bytes,
            mime_type=mime_type,
        )
        doc_id = processed.metadata.document_id

        if vector_store.has_document(doc_id):
            existing_chunks = vector_store.get_document_chunk_count(doc_id)
            meta = processed.metadata.model_copy(
                update={
                    "chunk_count": existing_chunks,
                    "already_indexed": True,
                }
            )
            st.session_state.doc_metadata = meta
            st.session_state.last_processed_signature = (
                f"{filename}:{len(file_bytes)}:{doc_id}"
            )
            update_status(
                ProcessingStage.READY,
                1.0,
                f"Document '{meta.filename}' matched existing ChromaDB index ({existing_chunks} chunks reused).",
            )
            return

        chunker = TextChunker(settings=settings)
        chunks = chunker.chunk_document(processed)
        if not chunks:
            raise DocumentProcessingError(
                "No valid text chunks could be created from this PDF.",
                stage=ProcessingStage.EXTRACTING_TEXT,
            )

        current_stage = ProcessingStage.GENERATING_EMBEDDINGS
        current_progress = 0.72
        update_status(
            ProcessingStage.GENERATING_EMBEDDINGS,
            0.72,
            f"Generating local embeddings for {len(chunks)} chunks ({settings.embedding_model})...",
        )
        embeddings = embedding_service.embed_texts([c.text for c in chunks])

        current_stage = ProcessingStage.INDEXING_DOCUMENTS
        current_progress = 0.90
        update_status(
            ProcessingStage.INDEXING_DOCUMENTS,
            0.90,
            "Indexing chunks and metadata into persistent ChromaDB...",
        )
        indexed_count = vector_store.add_chunks(chunks=chunks, embeddings=embeddings)

        meta = processed.metadata.model_copy(
            update={
                "chunk_count": indexed_count,
                "already_indexed": False,
            }
        )
        st.session_state.doc_metadata = meta
        st.session_state.last_processed_signature = (
            f"{filename}:{len(file_bytes)}:{doc_id}"
        )
        update_status(
            ProcessingStage.READY,
            1.0,
            f"Ready! Indexed {indexed_count} chunks across {meta.extracted_page_count} pages.",
        )

    except DocumentProcessingError as exc:
        st.session_state.doc_metadata = None
        update_status(
            ProcessingStage.ERROR,
            current_progress,
            f"Failed during {exc.stage.value}.",
            error_detail=exc.user_message,
        )
    except (EmbeddingError, VectorStoreError) as exc:
        st.session_state.doc_metadata = None
        update_status(
            ProcessingStage.ERROR,
            current_progress,
            f"Failed during {current_stage.value}.",
            error_detail=exc.user_message,
        )
    except Exception:
        st.session_state.doc_metadata = None
        update_status(
            ProcessingStage.ERROR,
            current_progress,
            f"Unexpected failure during {current_stage.value}.",
            error_detail="An unexpected error occurred while processing this PDF. Please retry.",
        )


def generate_quiz_for_document(
    doc_metadata: DocumentMetadata,
    settings: Settings,
    embedding_service: EmbeddingService,
    vector_store: VectorStore,
    answer_store: AnswerKeyStore,
) -> bool:
    """Retrieve diverse chunks via RAG and generate 5 validated MCQs with Gemini."""
    retriever = RAGRetriever(
        vector_store=vector_store,
        embedding_service=embedding_service,
        settings=settings,
    )
    llm_service = GeminiLLMService(settings=settings)
    validator = QuizValidator(embedding_service=embedding_service, settings=settings)
    generator = QuestionGenerator(
        llm_service=llm_service,
        validator=validator,
        settings=settings,
    )

    with st.status("Generating 5 grounded MCQs via RAG...", expanded=True) as status_box:
        try:
            st.write("Retrieving diverse document chunks via ChromaDB similarity & MMR...")
            chunks = retriever.retrieve_context(document_id=doc_metadata.document_id)
            covered_pages = sorted({c.page_number for c in chunks})
            st.write(
                f"Selected {len(chunks)} chunks spanning pages {covered_pages}."
            )

            st.write("Generating, validating, and grounding 5 MCQs with Gemini...")
            answer_store.clear_all()
            active_quiz = generator.generate_quiz(
                doc_metadata=doc_metadata,
                retrieved_chunks=chunks,
                answer_store=answer_store,
            )

            st.session_state.active_quiz = active_quiz
            st.session_state.quiz_result = None
            st.session_state.generation_error = None
            status_box.update(
                label="Quiz ready! Redirecting to interactive quiz...",
                state="complete",
                expanded=False,
            )
            return True
        except (RetrievalError, QuizGenerationError) as exc:
            st.session_state.generation_error = exc.user_message
            status_box.update(label="Quiz generation failed", state="error", expanded=True)
            return False
        except Exception:
            st.session_state.generation_error = (
                "An unexpected error occurred while generating questions. Please try again."
            )
            status_box.update(label="Quiz generation failed", state="error", expanded=True)
            return False


def render_upload_page(
    settings: Settings,
    embedding_service: EmbeddingService,
    vector_store: VectorStore,
    answer_store: AnswerKeyStore,
    on_start_quiz: Callable[[], None],
) -> None:
    """Render the PDF upload, processing status, document summary, and quiz trigger UI."""
    render_brand_header()

    with st.container(border=True):
        st.subheader("1. Upload PDF document", icon=":material/upload_file:")
        st.caption(
            f"Accepted format: PDF only • Maximum size: {settings.max_file_size_mb} MB • "
            "Text-based PDFs recommended."
        )
        uploader_key = f"pdf_uploader_{st.session_state.get('uploader_version', 0)}"
        uploaded = st.file_uploader(
            "Choose a PDF file",
            type=["pdf"],
            accept_multiple_files=False,
            key=uploader_key,
            help="Drag and drop a PDF document or browse your files.",
        )

    status_slot = st.empty()

    if uploaded is not None:
        file_bytes = uploaded.getvalue()
        fingerprint = compute_document_fingerprint(file_bytes) if file_bytes else "empty"
        signature = f"{uploaded.name}:{len(file_bytes)}:{fingerprint}"

        if st.session_state.get("last_processed_signature") != signature and (
            st.session_state.get("attempted_signature") != signature
        ):
            st.session_state.attempted_signature = signature
            st.session_state.active_quiz = None
            st.session_state.quiz_result = None
            st.session_state.generation_error = None
            answer_store.clear_all()
            _run_document_pipeline(
                filename=uploaded.name,
                file_bytes=file_bytes,
                mime_type=getattr(uploaded, "type", None),
                settings=settings,
                embedding_service=embedding_service,
                vector_store=vector_store,
                status_slot=status_slot,
            )
        else:
            with status_slot.container():
                render_processing_status(st.session_state.processing_status)

        if st.session_state.processing_status.stage == ProcessingStage.ERROR:
            if st.button(
                "Retry PDF processing",
                key="retry_processing_btn",
                icon=":material/refresh:",
                type="primary",
            ):
                st.session_state.attempted_signature = None
                st.rerun()
    else:
        with status_slot.container():
            render_processing_status(st.session_state.processing_status)

    doc_metadata: DocumentMetadata | None = st.session_state.get("doc_metadata")
    is_ready = (
        doc_metadata is not None
        and st.session_state.processing_status.stage == ProcessingStage.READY
    )

    if is_ready and doc_metadata is not None:
        render_document_summary(doc_metadata)

        with st.container(border=True):
            st.subheader("2. Generate 5-question quiz", icon=":material/auto_awesome:")
            st.markdown(
                "Questions are generated strictly from **retrieved ChromaDB chunks** using "
                "**Maximal Marginal Relevance (MMR)** for broad topic coverage."
            )
            with st.container(horizontal=True):
                st.badge("Questions: 5 (Fixed)", icon=":material/looks_5:", color="violet")
                st.badge("Options: 4 (A-D)", icon=":material/list:", color="blue")
                st.badge(
                    f"Top-K: {settings.retrieval_top_k}",
                    icon=":material/search:",
                    color="green",
                )

            if st.session_state.get("generation_error"):
                st.error(
                    st.session_state.generation_error,
                    icon=":material/error:",
                )

            if st.button(
                "Generate 5-question quiz",
                key="generate_quiz_btn",
                type="primary",
                icon=":material/play_arrow:",
                width="stretch",
            ):
                success = generate_quiz_for_document(
                    doc_metadata=doc_metadata,
                    settings=settings,
                    embedding_service=embedding_service,
                    vector_store=vector_store,
                    answer_store=answer_store,
                )
                if success:
                    on_start_quiz()
                else:
                    st.rerun()
    else:
        with st.container(border=True):
            st.subheader("2. Generate 5-question quiz", icon=":material/auto_awesome:")
            st.caption("Complete PDF upload and indexing above before generating a quiz.")
            st.button(
                "Generate 5-question quiz",
                key="generate_quiz_disabled_btn",
                disabled=True,
                icon=":material/lock:",
                width="stretch",
            )
