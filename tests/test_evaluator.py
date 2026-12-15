"""Unit tests for deterministic Python quiz evaluation and answer key isolation."""

from __future__ import annotations

import pytest

from models.schemas import (
    ActiveQuiz,
    QuizAnswerRecord,
    QuizOptions,
    QuizQuestionPublic,
)
from src.evaluator import QuizEvaluationError, QuizEvaluator
from src.question_generator import AnswerKeyStore


def _build_quiz_and_store() -> tuple[ActiveQuiz, AnswerKeyStore]:
    opts = QuizOptions(A="Alpha", B="Beta", C="Gamma", D="Delta")
    public_questions = [
        QuizQuestionPublic(
            question_id=i,
            question=f"Sample question {i}?",
            options=opts,
            source_pages=[i],
        )
        for i in range(1, 6)
    ]
    records = [
        QuizAnswerRecord(
            question_id=i,
            correct_answer="B",
            explanation=f"Beta is supported on page {i}.",
            source_pages=[i],
        )
        for i in range(1, 6)
    ]
    store = AnswerKeyStore()
    store.register_quiz(quiz_id="quiz_001", document_id="doc_001", records=records)
    quiz = ActiveQuiz(quiz_id="quiz_001", document_id="doc_001", questions=public_questions)
    return quiz, store


@pytest.mark.parametrize(
    ("user_answers", "expected_correct", "expected_pct"),
    [
        ({1: "B", 2: "B", 3: "B", 4: "B", 5: "B"}, 5, 100.0),
        ({1: "B", 2: "B", 3: "B", 4: "B", 5: "A"}, 4, 80.0),
        ({1: "B", 2: "B", 3: "B", 4: "A", 5: "C"}, 3, 60.0),
        ({1: "B", 2: "B", 3: "A", 4: "A", 5: "A"}, 2, 40.0),
        ({1: "B", 2: "A", 3: "A", 4: "A", 5: "A"}, 1, 20.0),
        ({1: "A", 2: "A", 3: "C", 4: "D", 5: "A"}, 0, 0.0),
    ],
)
def test_deterministic_score_and_percentage_calculation(
    user_answers: dict[int, str],
    expected_correct: int,
    expected_pct: float,
) -> None:
    quiz, store = _build_quiz_and_store()
    result = QuizEvaluator.evaluate_quiz(quiz, user_answers, store)  # type: ignore[arg-type]

    assert result.total_questions == 5
    assert result.correct_count == expected_correct
    assert result.incorrect_count == 5 - expected_correct
    assert result.unanswered_count == 0
    assert result.percentage == expected_pct


def test_unanswered_questions_counted_as_incorrect() -> None:
    quiz, store = _build_quiz_and_store()
    result = QuizEvaluator.evaluate_quiz(quiz, {1: "B", 2: "B", 3: "A"}, store)

    assert result.correct_count == 2
    assert result.incorrect_count == 3
    assert result.unanswered_count == 2
    assert result.percentage == 40.0


def test_duplicate_submission_is_blocked() -> None:
    quiz, store = _build_quiz_and_store()
    QuizEvaluator.evaluate_quiz(quiz, {1: "B"}, store)

    with pytest.raises(QuizEvaluationError):
        QuizEvaluator.evaluate_quiz(quiz, {1: "B", 2: "B"}, store)


def test_reset_clears_previous_answer_keys() -> None:
    quiz, store = _build_quiz_and_store()
    store.clear_all()
    assert store.get_answers(quiz.quiz_id) is None

    with pytest.raises(QuizEvaluationError):
        QuizEvaluator.evaluate_quiz(quiz, {1: "B"}, store)
