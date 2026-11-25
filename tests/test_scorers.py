from __future__ import annotations

from types import SimpleNamespace

import pytest

from app.evals.scorers import (
    answer_scorer,
    normalize_answer,
    score_run,
    step_scorer,
    tool_scorer,
)


@pytest.mark.parametrize(
    ("expected", "actual"),
    [
        ("84", "84.0"),
        ("Tokyo", "  tokyo  "),
        ("Jane Austen", "jane austen."),
        ("100 degrees Celsius", "100 °C"),
        ("299,792,458 meters per second", "299792458 m/s"),
        ("60", "60 square centimeters"),
        ("25.136", "25.1360"),
        ("yes", "Yes."),
    ],
)
def test_answer_scorer_accepts_normalized_matches(expected: str, actual: str) -> None:
    result = answer_scorer(expected, actual)
    assert result.passed is True
    assert result.score == 1.0


@pytest.mark.parametrize(
    ("expected", "actual"),
    [
        ("yes", "no"),
        ("Tokyo", "Tokyo, Japan"),
        ("84", "84 and 85"),
        ("84", ""),
    ],
)
def test_answer_scorer_rejects_wrong_answers(expected: str, actual: str) -> None:
    result = answer_scorer(expected, actual)
    assert result.passed is False
    assert result.score == 0.0


def test_normalize_answer_handles_case_units_and_separators() -> None:
    assert normalize_answer("  Jane   Austen. ") == "jane austen"
    assert normalize_answer("299,792,458 m/s") == "299792458 m/s"
    assert normalize_answer("100 degrees Celsius") == "100 c"
    assert normalize_answer("$3.60") == "3.60"


def test_tool_scorer_exact_set_passes() -> None:
    result = tool_scorer(["lookup", "calculator"], ["calculator", "lookup"])
    assert result.passed is True
    assert result.score == 1.0


def test_tool_scorer_penalizes_missing_and_extra_tools() -> None:
    missing = tool_scorer(["calculator", "lookup"], ["calculator"])
    extra = tool_scorer(["calculator"], ["calculator", "lookup"])
    wrong = tool_scorer(["lookup"], ["calculator"])

    assert missing.passed is False
    assert missing.score < 1.0
    assert "missing" in missing.reason

    assert extra.passed is False
    assert extra.score < 1.0
    assert "unnecessary" in extra.reason

    assert wrong.passed is False
    assert wrong.score == 0.0


def test_tool_scorer_handles_no_expected_tools() -> None:
    assert tool_scorer([], []).passed is True
    assert tool_scorer([], ["calculator"]).passed is False


def test_step_scorer_checks_limit_loop_and_completion() -> None:
    assert step_scorer(
        3,
        4,
        repeated_call=False,
        finished=True,
        hit_step_limit=False,
    ).passed
    assert not step_scorer(
        5,
        4,
        repeated_call=False,
        finished=True,
        hit_step_limit=False,
    ).passed
    assert not step_scorer(
        3,
        4,
        repeated_call=True,
        finished=True,
        hit_step_limit=False,
    ).passed
    assert not step_scorer(
        3,
        4,
        repeated_call=False,
        finished=False,
        hit_step_limit=False,
    ).passed
    assert not step_scorer(
        4,
        4,
        repeated_call=False,
        finished=True,
        hit_step_limit=True,
    ).passed


def test_score_run_requires_all_three_scorers() -> None:
    task = SimpleNamespace(
        id="t1",
        difficulty="easy",
        question="What is 12 * 7?",
        expected_answer="84",
        expected_tools=["calculator"],
        max_steps=3,
    )
    run = SimpleNamespace(
        final_answer="84",
        steps_used=2,
        repeated_call=False,
        finished=True,
        hit_step_limit=False,
        steps=[SimpleNamespace(tool_calls=[SimpleNamespace(name="calculator")])],
        total_cost_usd=0.0001,
        total_latency_ms=100.0,
        models_used=["openai/gpt-oss-20b"],
        error=None,
    )

    result = score_run(task, run)

    assert result["passed"] is True
    assert result["answer"]["passed"] is True
    assert result["tool"]["passed"] is True
    assert result["step"]["passed"] is True
