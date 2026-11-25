from __future__ import annotations

import pytest

from app.agent.tools import TOOL_SCHEMAS
from app.router import RuleBasedRouter


def route(question: str):
    return RuleBasedRouter().route(
        [{"role": "user", "content": question}],
        TOOL_SCHEMAS,
    )


@pytest.mark.parametrize(
    "question",
    [
        "What is 12 * 7?",
        "What is the capital of Japan?",
        "How many words are in the sentence 'the quick brown fox jumps'?",
        "How many days are between 2024-01-01 and 2024-02-01?",
        "What is 15% of 240?",
    ],
)
def test_easy_requests_use_cheap_model(question: str) -> None:
    decision = route(question)
    assert decision.model == "openai/gpt-oss-20b"
    assert decision.reason.startswith("cheap:")


@pytest.mark.parametrize(
    "question",
    [
        "Prove that the sum of the first 10 positive integers is 55.",
        "Debug this Python expression: (8 + 4 * 2",
        "Compare the cost per kilogram: 3 kg for $12 versus 5 kg for $18.",
        "How many letters are in the name of the capital of Canada?",
        "Analyze this pricing: a 3-pack costs $12, a 5-pack costs $18.",
    ],
)
def test_hard_requests_use_strong_model(question: str) -> None:
    decision = route(question)
    assert decision.model == "openai/gpt-oss-120b"
    assert decision.reason.startswith("strong:")


def test_reason_explains_the_signals() -> None:
    decision = route("Debug this code: ```def f(x): return x``` and prove the result.")
    assert "code present" in decision.reason
    assert "reasoning keyword 'prove'" in decision.reason
    assert "score" in decision.reason


def test_no_tools_does_not_invent_tool_signals() -> None:
    decision = RuleBasedRouter().route(
        [{"role": "user", "content": "What is 12 * 7?"}],
        None,
    )
    assert decision.model == "openai/gpt-oss-20b"
