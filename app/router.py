from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any, Protocol

from app.config import MODELS


@dataclass(frozen=True)
class RouteDecision:
    model: str
    reason: str


class Router(Protocol):
    """Replace this with a classifier without touching the gateway."""

    def route(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None,
    ) -> RouteDecision: ...


# Reasoning verbs are expensive signals. "calculate" is deliberately not here:
# a single arithmetic step is cheap-model work. It is counted as a tool intent.
HARD_KEYWORDS = (
    "prove",
    "debug",
    "derive",
    "analyze",
    "analyse",
    "optimize",
    "optimise",
    "compare",
    "evaluate",
    "design",
    "trade-off",
    "tradeoff",
    "explain why",
    "step by step",
    "step-by-step",
    "multi-step",
    "reason through",
)

CALC_WORDS = (
    "calculate",
    "compute",
    "sum",
    "average",
    "percent",
    "percentage",
    "power",
    "minus",
    "plus",
    "times",
    "multiplied",
    "divided",
    "modulo",
    "area",
    "total",
    "cost per",
    "price per",
    "distance",
    "speed",
    "prime",
)

LOOKUP_WORDS = (
    "lookup",
    "look up",
    "who is",
    "who wrote",
    "author",
    "capital",
    "chemical symbol",
    "largest planet",
    "speed of light",
    "sides of",
    "population",
    "inventor",
    "president",
    "currency",
    "continent",
    "mountain",
    "ocean",
    "boiling point",
)

TEXT_WORDS = (
    "reverse",
    "uppercase",
    "word count",
    "how many words",
    "how many letters",
    "letters",
    "letter count",
    "character count",
)

DATE_PATTERN = re.compile(
    r"\b\d{4}-\d{2}-\d{2}\b|\b(day of the week|days?\s+(?:are\s+)?between|days? after|date)\b",
    re.IGNORECASE,
)
CODE_PATTERN = re.compile(
    r"```|\b(def|class|import|SELECT|traceback)\b|\b(function|lambda)\s*\(|[{};]",
    re.IGNORECASE,
)
MULTI_STEP_PATTERN = re.compile(
    r"\b(then|after that|finally|first|second|next|both|each)\b",
    re.IGNORECASE,
)
QUANTITY_PATTERN = re.compile(r"\b(how many|how much|how far|what is|what's)\b", re.IGNORECASE)
NUMBER_PATTERN = re.compile(r"\d+(?:\.\d+)?")


def _message_text(message: dict[str, Any]) -> str:
    content = message.get("content", "")
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return " ".join(
            part.get("text", "")
            for part in content
            if isinstance(part, dict) and part.get("type") == "text"
        )
    return ""


def _last_user_text(messages: list[dict[str, Any]]) -> str:
    for message in reversed(messages):
        if message.get("role") == "user":
            return _message_text(message)
    return ""


def _offered_tools(tools: list[dict[str, Any]] | None) -> set[str]:
    names: set[str] = set()
    for tool in tools or []:
        function = tool.get("function", {}) if isinstance(tool, dict) else {}
        name = function.get("name")
        if name:
            names.add(name)
    return names


def _detect_tool_intents(text: str, tools: list[dict[str, Any]] | None) -> set[str]:
    offered = _offered_tools(tools)
    if not offered:
        return set()

    lower = text.lower()
    intents: set[str] = set()
    has_date = bool(DATE_PATTERN.search(lower))

    if has_date or any(word in lower for word in TEXT_WORDS):
        intents.add("text_date")

    arithmetic_text = re.sub(r"\b\d{4}-\d{2}-\d{2}\b", " ", lower)
    has_arithmetic = bool(re.search(r"\d\s*[+\-*/^%]\s*\d", arithmetic_text)) or bool(
        re.search(r"\d\s*%", arithmetic_text)
    )
    quantity_question = bool(QUANTITY_PATTERN.search(lower)) and bool(NUMBER_PATTERN.search(lower))
    if (
        any(word in lower for word in CALC_WORDS)
        or has_arithmetic
        or (quantity_question and not has_date)
    ):
        intents.add("calculator")

    if any(word in lower for word in LOOKUP_WORDS):
        intents.add("lookup")

    return intents & offered


def _looks_like_word_problem(text: str) -> bool:
    numbers = NUMBER_PATTERN.findall(text)
    sentences = [
        s
        for s in re.split(r"[!?]+|(?<!\d)\.(?!\d)", text)
        if s.strip()
    ]
    return len(numbers) >= 2 and len(sentences) >= 2


class RuleBasedRouter:
    """Weighted rules. A score of 2 or more sends the request to the strong model."""

    threshold = 2

    def route(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None,
    ) -> RouteDecision:
        text = _last_user_text(messages)
        lower = text.lower()
        intents = _detect_tool_intents(text, tools)
        signals: list[tuple[str, int]] = []

        if CODE_PATTERN.search(text):
            signals.append(("code present", 2))
        for keyword in HARD_KEYWORDS:
            if keyword in lower:
                signals.append((f"reasoning keyword '{keyword}'", 2))
                break

        if intents:
            signals.append(("tool use required", 1))
        if len(intents) >= 2:
            signals.append(("multiple tool intents", 1))
        if _looks_like_word_problem(text):
            signals.append(("multi-step word problem", 1))
        if MULTI_STEP_PATTERN.search(text):
            signals.append(("multi-step language", 1))
        if len(text) > 1200:
            signals.append(("very long prompt", 2))
        elif len(text) > 500:
            signals.append(("long prompt", 1))
        if text.count("?") >= 2:
            signals.append(("multiple questions", 1))

        score = sum(weight for _, weight in signals)
        if score >= self.threshold:
            reason = "strong: " + ", ".join(name for name, _ in signals)
            reason += f" (score {score} >= {self.threshold})"
            return RouteDecision(model=MODELS["strong"].name, reason=reason)

        if signals:
            reason = "cheap: " + ", ".join(name for name, _ in signals)
            reason += f" (score {score} < {self.threshold})"
        else:
            reason = f"cheap: no strong signals (score {score} < {self.threshold})"
        return RouteDecision(model=MODELS["cheap"].name, reason=reason)
