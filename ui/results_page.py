"""Post-submission quiz results dashboard with option highlighting and explanations."""

from __future__ import annotations

import html
from typing import Callable, Optional

import streamlit as st

from models.schemas import DocumentMetadata, OPTION_KEYS, QuizResult


def _performance_label(percentage: float) -> tuple[str, str]:
    if percentage >= 80.0:
        return "Strong mastery", "green"
    if percentage >= 60.0:
        return "Solid understanding", "blue"
    if percentage >= 40.0:
        return "Partial mastery", "orange"
    return "Needs review", "red"


def render_results_page(
    result: QuizResult,
    doc_metadata: Optional[DocumentMetadata],
    on_retake_quiz: Callable[[], None],
    on_generate_new_quiz: Callable[[], None],
    on_upload_another: Callable[[], None],
    on_reset_session: Callable[[], None],
) -> None:
    """Display evaluated percentage score, option highlighting, explanations, and actions."""
    doc_name = doc_metadata.filename if doc_metadata else "Uploaded PDF"
    perf_text, perf_color = _performance_label(result.percentage)

    with st.container(border=True):
        header_cols = st.columns([3, 1], vertical_alignment="center")
        with header_cols[0]:
            st.title("Quiz results", icon=":material/analytics:")
            st.caption(f"Document: **{doc_name}** • Quiz ID: `{result.quiz_id[:10]}`")
        with header_cols[1]:
            st.badge(perf_text, icon=":material/verified:", color=perf_color)

        grid = st.grid(4)
        grid.metric(
            "Final score",
            f"{result.percentage:.0f}%",
            border=True,
            height="stretch",
        )
        grid.metric(
            "Correct answers",
            f"{result.correct_count} / {result.total_questions}",
            border=True,
            height="stretch",
        )
        grid.metric(
            "Incorrect answers",
            str(result.incorrect_count),
            border=True,
            height="stretch",
        )
        grid.metric(
            "Total questions",
            str(result.total_questions),
            border=True,
            height="stretch",
        )

        st.space("small")
        st.progress(
            result.percentage / 100.0,
            text=f"Overall performance: {result.percentage:.0f}% ({perf_text})",
        )

    st.subheader("Detailed question review", icon=":material/fact_check:")

    for ev in result.evaluations:
        with st.container(border=True):
            row_cols = st.columns([3, 1], vertical_alignment="center")
            with row_cols[0]:
                st.markdown(f"**Question {ev.question_id}:** {ev.question}")
            with row_cols[1]:
                if ev.is_correct:
                    st.badge("Correct", icon=":material/check_circle:", color="green")
                elif ev.selected_answer is None:
                    st.badge("Unanswered", icon=":material/help:", color="orange")
                else:
                    st.badge("Incorrect", icon=":material/cancel:", color="red")

            options_html: list[str] = []
            for key in OPTION_KEYS:
                opt_text = html.escape(ev.options.get_text(key))
                is_correct_opt = key == ev.correct_answer
                is_selected_wrong = (key == ev.selected_answer) and (not ev.is_correct)

                if is_correct_opt:
                    cls = "iq-option-card iq-option-correct"
                    suffix = " — ✓ Correct answer"
                    if key == ev.selected_answer:
                        suffix = " — ✓ Your answer (Correct)"
                elif is_selected_wrong:
                    cls = "iq-option-card iq-option-wrong"
                    suffix = " — ✕ Your answer (Incorrect)"
                else:
                    cls = "iq-option-card iq-option-neutral"
                    suffix = ""

                options_html.append(
                    f'<div class="{cls}"><strong>{key}.</strong> {opt_text}{suffix}</div>'
                )

            st.html("".join(options_html))

            your_ans_str = ev.selected_answer if ev.selected_answer else "Unanswered"
            status_str = "Correct" if ev.is_correct else "Incorrect"
            st.markdown(
                f"**Your answer:** `{your_ans_str}` &nbsp;|&nbsp; "
                f"**Correct answer:** `{ev.correct_answer}` &nbsp;|&nbsp; "
                f"**Result:** {status_str}"
            )
            st.info(ev.explanation, icon=":material/lightbulb:")

            if ev.source_pages:
                pages_str = ", ".join(f"Page {p}" for p in ev.source_pages)
                st.caption(f"Source reference: {pages_str}")

    with st.container(border=True):
        st.subheader("Next actions", icon=":material/next_plan:")
        if st.session_state.get("generation_error"):
            st.error(st.session_state.generation_error, icon=":material/error:")

        with st.container(horizontal=True):
            if st.button(
                "Retake quiz",
                key="retake_quiz_btn",
                icon=":material/replay:",
            ):
                on_retake_quiz()
            if st.button(
                "Generate new questions",
                key="generate_new_quiz_btn",
                type="primary",
                icon=":material/auto_awesome:",
            ):
                on_generate_new_quiz()
            if st.button(
                "Upload another PDF",
                key="upload_another_btn",
                icon=":material/upload_file:",
            ):
                on_upload_another()
            if st.button(
                "Reset current session",
                key="reset_session_btn",
                icon=":material/restart_alt:",
            ):
                on_reset_session()
