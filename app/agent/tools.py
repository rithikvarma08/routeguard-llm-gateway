from __future__ import annotations

import ast
import math
import operator
import re
from datetime import date
from typing import Any


TOOL_SCHEMAS: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "calculator",
            "description": (
                "Evaluate a basic arithmetic expression. Supports + - * / // % **, "
                "parentheses, sqrt(), abs(), and round()."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "expression": {
                        "type": "string",
                        "description": "Example: (45 + 15) / 3 or sqrt(169) + 11",
                    }
                },
                "required": ["expression"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "lookup",
            "description": "Look up a fact in the small local knowledge dictionary.",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string",
                        "description": "A short fact query, e.g. 'capital of Canada'.",
                    }
                },
                "required": ["query"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "text_date",
            "description": (
                "String and date operations. Operations: word_count, letter_count, "
                "reverse, day_of_week (value YYYY-MM-DD), days_between "
                "(value 'YYYY-MM-DD,YYYY-MM-DD')."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "operation": {
                        "type": "string",
                        "enum": [
                            "word_count",
                            "letter_count",
                            "reverse",
                            "day_of_week",
                            "days_between",
                        ],
                    },
                    "value": {
                        "type": "string",
                        "description": "The text or date value for the operation.",
                    },
                },
                "required": ["operation", "value"],
            },
        },
    },
]

TOOL_NAMES = {"calculator", "lookup", "text_date"}

_BINOPS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
}
_UNARY = {ast.UAdd: operator.pos, ast.USub: operator.neg}
_FUNCTIONS = {"sqrt": math.sqrt, "abs": abs, "round": round}


LOOKUP_DATA = {
    "capital of japan": "Tokyo",
    "capital of canada": "Ottawa",
    "capital of australia": "Canberra",
    "chemical symbol for gold": "Au",
    "chemical symbol for sodium": "Na",
    "author of pride and prejudice": "Jane Austen",
    "largest planet in the solar system": "Jupiter",
    "number of sides of a hexagon": "6",
    "speed of light in vacuum": "299,792,458 meters per second",
    "boiling point of water at sea level": "100 degrees Celsius",
    "freezing point of water in fahrenheit": "32 degrees Fahrenheit",
    "first president of the united states": "George Washington",
    "inventor of the telephone": "Alexander Graham Bell",
    "currency of japan": "yen",
    "continent of egypt": "Africa",
    "number of continents": "7",
    "tallest mountain": "Mount Everest",
    "largest ocean": "Pacific Ocean",
    "red planet": "Mars",
}

LOOKUP_ALIASES = {
    "who wrote pride and prejudice": "author of pride and prejudice",
    "pride and prejudice author": "author of pride and prejudice",
    "capital city of japan": "capital of japan",
    "capital city of canada": "capital of canada",
    "gold symbol": "chemical symbol for gold",
    "sodium symbol": "chemical symbol for sodium",
    "speed of light": "speed of light in vacuum",
    "largest planet": "largest planet in the solar system",
    "sides of a hexagon": "number of sides of a hexagon",
    "hexagon sides": "number of sides of a hexagon",
}

_STOPWORDS = {
    "a",
    "an",
    "are",
    "at",
    "be",
    "did",
    "do",
    "does",
    "for",
    "how",
    "in",
    "is",
    "many",
    "me",
    "much",
    "name",
    "number",
    "of",
    "please",
    "tell",
    "the",
    "what",
    "who",
    "wrote",
}


def _normalize(text: str) -> str:
    text = text.lower().strip()
    text = re.sub(r"[^a-z0-9\s]", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def _format_number(value: int | float) -> str:
    if isinstance(value, int):
        return str(value)
    if float(value).is_integer():
        return str(int(value))
    return f"{value:.10f}".rstrip("0").rstrip(".")


def _eval_node(node: ast.AST) -> int | float:
    if isinstance(node, ast.Expression):
        return _eval_node(node.body)
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
        return node.value
    if isinstance(node, ast.BinOp) and type(node.op) in _BINOPS:
        left = _eval_node(node.left)
        right = _eval_node(node.right)
        if isinstance(node.op, ast.Pow) and abs(right) > 1000:
            raise ValueError("exponent is too large")
        return _BINOPS[type(node.op)](left, right)
    if isinstance(node, ast.UnaryOp) and type(node.op) in _UNARY:
        return _UNARY[type(node.op)](_eval_node(node.operand))
    if (
        isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id in _FUNCTIONS
        and not node.keywords
    ):
        args = [_eval_node(arg) for arg in node.args]
        return _FUNCTIONS[node.func.id](*args)
    raise ValueError("unsupported expression")


def calculator(expression: str) -> str:
    expression = expression.strip()
    if not expression:
        return "ERROR: expression is empty"
    if len(expression) > 200:
        return "ERROR: expression is too long"
    # Lookup results contain thousands separators; accept them without
    # eating the separator in function arguments such as round(1, 2).
    expression = re.sub(r"(?<=\d),(?=\d)", "", expression)
    try:
        tree = ast.parse(expression, mode="eval")
        return _format_number(_eval_node(tree))
    except Exception as exc:
        return f"ERROR: {exc}"


def _clean_text(value: str) -> str:
    return value.strip().strip("'\"")


def _tokens(text: str) -> set[str]:
    return {token for token in text.split() if token not in _STOPWORDS}


def lookup(query: str) -> str:
    normalized = _normalize(query)
    if not normalized:
        return "ERROR: query is empty"

    canonical = LOOKUP_ALIASES.get(normalized, normalized)
    if canonical in LOOKUP_DATA:
        return LOOKUP_DATA[canonical]

    query_tokens = _tokens(normalized)
    best_key: str | None = None
    best_score: tuple[float, float, int] | None = None
    for key in LOOKUP_DATA:
        key_tokens = _tokens(key)
        overlap = len(query_tokens & key_tokens)
        if overlap == 0:
            continue
        query_coverage = overlap / len(query_tokens)
        key_coverage = overlap / len(key_tokens)
        if query_coverage < 0.6 and key_coverage < 0.6:
            continue
        score = (query_coverage, key_coverage, -len(key))
        if best_score is None or score > best_score:
            best_score = score
            best_key = key

    if best_key is not None:
        return LOOKUP_DATA[best_key]
    return f"No entry found for '{query}'. Try a shorter query."


def text_date(operation: str, value: str) -> str:
    operation = operation.strip().lower()
    value = value.strip()

    if operation == "word_count":
        return str(len(_clean_text(value).split()))
    if operation == "letter_count":
        return str(sum(ch.isalpha() for ch in _clean_text(value)))
    if operation == "reverse":
        return _clean_text(value)[::-1]
    if operation == "day_of_week":
        parsed = date.fromisoformat(value.strip())
        return parsed.strftime("%A")
    if operation == "days_between":
        parts = [part.strip() for part in value.split(",")]
        if len(parts) != 2:
            return "ERROR: days_between needs 'YYYY-MM-DD,YYYY-MM-DD'"
        start = date.fromisoformat(parts[0])
        end = date.fromisoformat(parts[1])
        return str(abs((end - start).days))
    return f"ERROR: unknown operation '{operation}'"


def execute_tool(name: str, arguments: dict[str, Any]) -> str:
    if not isinstance(arguments, dict):
        return "ERROR: tool arguments must be an object"
    try:
        if name == "calculator":
            return calculator(str(arguments.get("expression", "")))
        if name == "lookup":
            return lookup(str(arguments.get("query", "")))
        if name == "text_date":
            return text_date(
                str(arguments.get("operation", "")),
                str(arguments.get("value", "")),
            )
        return f"ERROR: unknown tool '{name}'"
    except Exception as exc:
        return f"ERROR: {exc}"
