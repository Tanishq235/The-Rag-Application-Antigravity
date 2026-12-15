"""Deterministic Python quiz evaluation service."""

from __future__ import annotations

from typing import Optional

from models.schemas import ActiveQuiz, OptionKey, QuestionEvaluation, QuizResult
from src.question_generator import AnswerKeyStore


class QuizEvaluationError(Exception):
    """Raised when quiz submission or evaluation violates state rules."""

    def __init__(self, message: str) -> None:
        super().__init__(message)
        self.user_message = message


class QuizEvaluator:
    """Calculates objective quiz scores using deterministic Python logic."""

    @staticmethod
    def evaluate_quiz(
        active_quiz: ActiveQuiz,
        user_answers: dict[int, Optional[OptionKey]],
        answer_store: AnswerKeyStore,
    ) -> QuizResult:
        """Evaluate user answers against server-side answer keys and lock submission."""
        if active_quiz.submitted or answer_store.is_submitted(active_quiz.quiz_id):
            raise QuizEvaluationError(
                "This quiz has already been submitted. Start a retake or generate a new quiz."
            )

        stored_answers = answer_store.get_answers(active_quiz.quiz_id)
        stored_doc_id = answer_store.get_document_id(active_quiz.quiz_id)
        if not stored_answers or stored_doc_id != active_quiz.document_id:
            raise QuizEvaluationError(
                "Active quiz answer key was not found or does not match this document."
            )

        evaluations: list[QuestionEvaluation] = []
        correct_count = 0
        unanswered_count = 0

        for question in active_quiz.questions:
            record = stored_answers.get(question.question_id)
            if record is None:
                raise QuizEvaluationError(
                    f"Missing stored answer key for question {question.question_id}."
                )

            selected = user_answers.get(question.question_id)
            if selected is None:
                unanswered_count += 1
                is_correct = False
            else:
                is_correct = selected == record.correct_answer

            if is_correct:
                correct_count += 1

            evaluations.append(
                QuestionEvaluation(
                    question_id=question.question_id,
                    question=question.question,
                    options=question.options,
                    selected_answer=selected,
                    correct_answer=record.correct_answer,
                    is_correct=is_correct,
                    explanation=record.explanation,
                    source_pages=record.source_pages,
                )
            )

        total_questions = len(active_quiz.questions)
        incorrect_count = total_questions - correct_count
        percentage = round((correct_count / total_questions) * 100.0, 2)

        answer_store.mark_submitted(active_quiz.quiz_id)
        active_quiz.submitted = True

        return QuizResult(
            quiz_id=active_quiz.quiz_id,
            document_id=active_quiz.document_id,
            total_questions=total_questions,
            correct_count=correct_count,
            incorrect_count=incorrect_count,
            unanswered_count=unanswered_count,
            percentage=percentage,
            evaluations=evaluations,
        )
