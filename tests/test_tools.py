from __future__ import annotations

from app.agent.tools import calculator, execute_tool, lookup, text_date


def test_calculator_handles_arithmetic_and_formatting() -> None:
    assert calculator("12 * 7") == "84"
    assert calculator("(45 + 15) / 3") == "20"
    assert calculator("sqrt(169) + 11") == "24"
    assert calculator("2 ** 10") == "1024"
    assert calculator("100 * 9 / 5 + 32") == "212"
    assert calculator("19.99 * 0.9 + 5.49 + 12.5") == "35.981"
    assert calculator("299,792,458 * 0.5") == "149896229"
    assert calculator("round(1234, -2)") == "1200"
    assert calculator("1 / 3") == "0.3333333333"


def test_calculator_rejects_unsafe_or_invalid_expressions() -> None:
    assert calculator("__import__('os')").startswith("ERROR:")
    assert calculator("(8 + 4 * 2").startswith("ERROR:")
    assert calculator("").startswith("ERROR:")


def test_lookup_handles_aliases_and_substrings() -> None:
    assert lookup("capital of Canada") == "Ottawa"
    assert lookup("Canada capital") == "Ottawa"
    assert lookup("who wrote Pride and Prejudice") == "Jane Austen"
    assert lookup("pride prejudice") == "Jane Austen"
    assert lookup("speed of light") == "299,792,458 meters per second"
    assert lookup("chemical symbol for gold") == "Au"
    assert lookup("unknown fact").startswith("No entry found")


def test_text_date_operations() -> None:
    assert text_date("word_count", "the quick brown fox jumps") == "5"
    assert text_date("letter_count", "Ottawa") == "6"
    assert text_date("letter_count", "triangle") == "8"
    assert text_date("reverse", "'gateway'") == "yawetag"
    assert text_date("day_of_week", "2024-01-01") == "Monday"
    assert text_date("days_between", "2024-01-01,2024-02-01") == "31"
    assert text_date("days_between", "2024-07-04, 2024-07-14") == "10"
    assert text_date("unknown", "x").startswith("ERROR:")


def test_execute_tool_validates_arguments_and_names() -> None:
    assert execute_tool("calculator", {"expression": "2+2"}) == "4"
    assert execute_tool("lookup", {"query": "capital of Japan"}) == "Tokyo"
    assert execute_tool("text_date", {"operation": "reverse", "value": "abc"}) == "cba"
    assert execute_tool("unknown", {}).startswith("ERROR:")
    assert execute_tool("calculator", "not a dict").startswith("ERROR:")
