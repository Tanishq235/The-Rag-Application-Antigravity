"""Interactive 5-question MCQ quiz interface without answer leakage."""

from __future__ import annotations

from typing import Callable, Optional

import streamlit as st

from models.schemas import ActiveQuiz, DocumentMetadata, OPTION_KEYS, OptionKey
from src.evaluator import QuizEvaluationError, QuizEvaluator
from src.question_generator import AnswerKeyStore


def render_quiz_page(
    active_quiz: ActiveQuiz,
    doc_metadata: Optional[DocumentMetadata],
    answer_store: AnswerKeyStore,
    on_submitted: Callable[[], None],
    on_back_to_upload: Callable[[], None],
) -> None:
    """Render the interactive 5-question quiz with progress tracking and answer isolation."""
    doc_name = doc_metadata.filename if doc_metadata else "Uploaded PDF"

    with st.container(border=True):
        top_cols = st.columns([3, 1], vertical_alignment="center")
        with top_cols[0]:
            st.title("Assessment quiz", icon=":material/quiz:")
            st.caption(f"Source document: **{doc_name}** • Quiz ID: `{active_quiz.quiz_id[:10]}`")
        with top_cols[1]:
            if st.button(
                "Back to upload",
                key="quiz_back_btn",
                icon=":material/arrow_back:",
                width="stretch",
            ):
                on_back_to_upload()

    # Collect current selections safely from session_state keys scoped to quiz_id
    selected_answers: dict[int, Optional[OptionKey]] = {}
    for q in active_quiz.questions:
        widget_key = f"quiz_{active_quiz.quiz_id}_q_{q.question_id}"
        val = st.session_state.get(widget_key)
        selected_answers[q.question_id] = val if val in OPTION_KEYS else None

    answered_count = sum(1 for v in selected_answers.values() if v is not None)
    unanswered_ids = [qid for qid, val in selected_answers.items() if val is None]

    with st.container(border=True):
        st.progress(
            answered_count / len(active_quiz.questions),
            text=f"Quiz progress: {answered_count} of {len(active_quiz.questions)} answered",
        )
        if unanswered_ids:
            missing_str = ", ".join(f"Q{qid}" for qid in unanswered_ids)
            st.caption(f"Unanswered questions: {missing_str}")
        else:
            st.caption("All 5 questions answered. Review your choices or submit when ready.")

    if st.session_state.get("quiz_submit_warning"):
        st.warning(st.session_state.quiz_submit_warning, icon=":material/warning:")

    if st.session_state.get("quiz_submit_error"):
        st.error(st.session_state.quiz_submit_error, icon=":material/error:")

    for q in active_quiz.questions:
        widget_key = f"quiz_{active_quiz.quiz_id}_q_{q.question_id}"
        current_choice = st.session_state.get(widget_key)

        with st.container(border=True):
            q_header = st.columns([3, 1], vertical_alignment="center")
            with q_header[0]:
                st.subheader(f"Question {q.question_id} of {len(active_quiz.questions)}")
            with q_header[1]:
                if current_choice in OPTION_KEYS:
                    st.badge(
                        f"Selected: {current_choice}",
                        icon=":material/check_circle:",
                        color="green",
                    )
                else:
                    st.badge(
                        "Unanswered",
                        icon=":material/radio_button_unchecked:",
                        color="orange",
                    )

            st.markdown(f"**{q.question}**")

            st.radio(
                f"Options for question {q.question_id}",
                options=list(OPTION_KEYS),
                index=None,
                format_func=lambda opt, opts=q.options: f"{opt}. {opts.get_text(opt)}",
                key=widget_key,
                label_visibility="collapsed",
                persist_state="session",
                disabled=active_quiz.submitted,
            )

    # Recompute right before submit button render so state is completely fresh
    final_answers: dict[int, Optional[OptionKey]] = {}
    for q in active_quiz.questions:
        widget_key = f"quiz_{active_quiz.quiz_id}_q_{q.question_id}"
        val = st.session_state.get(widget_key)
        final_answers[q.question_id] = val if val in OPTION_KEYS else None

    if active_quiz.submitted:
        st.info(
            "This quiz has already been submitted. View your results or start a retake.",
            icon=":material/info:",
        )
    else:
        if st.button(
            "Submit quiz",
            key="submit_quiz_btn",
            type="primary",
            icon=":material/task_alt:",
            width="stretch",
        ):
            if all(v is None for v in final_answers.values()):
                st.session_state.quiz_submit_warning = (
                    "No answers selected yet. Please select at least one option before submitting."
                )
                st.rerun()

            st.session_state.quiz_submit_warning = None
            try:
                result = QuizEvaluator.evaluate_quiz(
                    active_quiz=active_quiz,
                    user_answers=final_answers,
                    answer_store=answer_store,
                )
                st.session_state.quiz_result = result
                st.session_state.quiz_submit_error = None
                on_submitted()
            except QuizEvaluationError as exc:
                st.session_state.quiz_submit_error = exc.user_message
                st.rerun()
