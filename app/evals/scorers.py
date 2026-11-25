from __future__ import annotations

import math
import re
import unicodedata
from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class ScorerResult:
    passed: bool
    score: float
    reason: str

    def to_dict(self) -> dict[str, Any]:
        return {"passed": self.passed, "score": self.score, "reason": self.reason}


_UNIT_PATTERNS = (
    (r"degrees?\s+celsius|degree\s+c\b|celsius", " c "),
    (r"degrees?\s+fahrenheit|degree\s+f\b|fahrenheit", " f "),
    (r"met(?:er|re)s?\s+per\s+second", " m/s "),
    (r"kilomet(?:er|re)s?\s+per\s+hour", " km/h "),
    (r"\bdollars?\b|\busd\b", " usd "),
)
_NUMBER_RE = re.compile(r"[-+]?\d+(?:\.\d+)?")
_UNIT_TOKENS_RE = re.compile(r"\b(cm2|m2|km2|km/h|m/s|c|f|usd|percent)\b")


def normalize_answer(text: str) -> str:
    """Case, spacing, punctuation, thousands separators, and common units."""
    text = unicodedata.normalize("NFKC", str(text)).lower().strip()
    text = text.replace("°c", " c ").replace("°f", " f ")
    text = re.sub(r"(?<=\d),(?=\d)", "", text)
    text = text.replace("$", " ")
    for pattern, replacement in _UNIT_PATTERNS:
        text = re.sub(pattern, replacement, text)
    text = re.sub(r"[^a-z0-9./%+\-]+", " ", text)
    text = re.sub(r"\s*/\s*", "/", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text.strip(".")


def _as_number(text: str) -> float | None:
    try:
        return float(text)
    except ValueError:
        return None


def _numbers_in(text: str) -> list[float]:
    cleaned = _UNIT_TOKENS_RE.sub(" ", text)
    return [float(match) for match in _NUMBER_RE.findall(cleaned)]


def answer_scorer(expected: str, actual: str) -> ScorerResult:
    expected_normalized = normalize_answer(expected)
    actual_normalized = normalize_answer(actual)

    if not actual_normalized:
        return ScorerResult(False, 0.0, "final answer is empty")

    expected_number = _as_number(expected_normalized)
    if expected_number is not None:
        numbers = _numbers_in(actual_normalized)
        if len(numbers) == 1 and math.isclose(
            expected_number,
            numbers[0],
            rel_tol=1e-6,
            abs_tol=1e-6,
        ):
            return ScorerResult(True, 1.0, f"number matches {expected_normalized}")
        return ScorerResult(
            False,
            0.0,
            f"expected number {expected_normalized}, got {actual_normalized!r}",
        )

    if actual_normalized == expected_normalized:
        return ScorerResult(True, 1.0, "normalized text matches")
    return ScorerResult(
        False,
        0.0,
        f"expected {expected_normalized!r}, got {actual_normalized!r}",
    )


def tool_scorer(expected_tools: list[str], used_tools: list[str]) -> ScorerResult:
    expected = set(expected_tools)
    used = set(used_tools)
    missing = sorted(expected - used)
    extra = sorted(used - expected)

    if not expected:
        if not used:
            return ScorerResult(True, 1.0, "no tools expected or used")
        return ScorerResult(False, 0.0, f"unexpected tools: {', '.join(sorted(used))}")

    overlap = len(expected & used)
    precision = overlap / len(used) if used else 0.0
    recall = overlap / len(expected)
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    passed = not missing and not extra

    details = []
    if missing:
        details.append(f"missing: {', '.join(missing)}")
    if extra:
        details.append(f"unnecessary: {', '.join(extra)}")
    reason = "tool set matches" if passed else "; ".join(details)
    return ScorerResult(passed, round(f1, 4), reason)


def step_scorer(
    steps_used: int,
    max_steps: int,
    *,
    repeated_call: bool,
    finished: bool,
    hit_step_limit: bool,
) -> ScorerResult:
    problems = []
    if steps_used > max_steps:
        problems.append(f"used {steps_used} steps > {max_steps}")
    if repeated_call:
        problems.append("repeated a tool call")
    if hit_step_limit:
        problems.append("hit the step limit")
    if not finished:
        problems.append("did not finish with a final answer")

    if problems:
        return ScorerResult(False, 0.0, "; ".join(problems))
    return ScorerResult(True, 1.0, f"finished in {steps_used}/{max_steps} steps")


def score_run(task: Any, run: Any) -> dict[str, Any]:
    used_tools = [
        call.name
        for step in run.steps
        for call in step.tool_calls
    ]
    answer = answer_scorer(task.expected_answer, run.final_answer)
    tools = tool_scorer(task.expected_tools, used_tools)
    steps = step_scorer(
        run.steps_used,
        task.max_steps,
        repeated_call=run.repeated_call,
        finished=run.finished,
        hit_step_limit=run.hit_step_limit,
    )
    return {
        "task_id": task.id,
        "difficulty": task.difficulty,
        "question": task.question,
        "expected_answer": task.expected_answer,
        "expected_tools": task.expected_tools,
        "max_steps": task.max_steps,
        "final_answer": run.final_answer,
        "tools_used": used_tools,
        "steps_used": run.steps_used,
        "finished": run.finished,
        "repeated_call": run.repeated_call,
        "hit_step_limit": run.hit_step_limit,
        "error": run.error,
        "passed": answer.passed and tools.passed and steps.passed,
        "answer": answer.to_dict(),
        "tool": tools.to_dict(),
        "step": steps.to_dict(),
        "total_cost_usd": run.total_cost_usd,
        "total_latency_ms": run.total_latency_ms,
        "models_used": run.models_used,
    }
