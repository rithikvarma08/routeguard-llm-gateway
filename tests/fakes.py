from __future__ import annotations

import json
from typing import Any

from app.providers.base import ProviderError, ProviderResponse


def provider_response(
    content: str = "ok",
    *,
    tool_calls: list[dict[str, Any]] | None = None,
    input_tokens: int = 10,
    output_tokens: int = 5,
    finish_reason: str = "stop",
) -> ProviderResponse:
    return ProviderResponse(
        content=content,
        tool_calls=tool_calls or [],
        input_tokens=input_tokens,
        output_tokens=output_tokens,
        finish_reason=finish_reason,
    )


def tool_call(
    name: str,
    arguments: dict[str, Any],
    call_id: str = "call_1",
) -> dict[str, Any]:
    return {
        "id": call_id,
        "type": "function",
        "function": {"name": name, "arguments": json.dumps(arguments)},
    }


class ScriptedProvider:
    """Returns scripted responses and records every request it receives."""

    def __init__(self, script: list[Any]):
        self.script = list(script)
        self.calls: list[dict[str, Any]] = []
        self.closed = False

    async def complete(self, **kwargs: Any) -> ProviderResponse:
        self.calls.append(kwargs)
        if not self.script:
            raise AssertionError("No scripted provider response left")
        item = self.script.pop(0)
        if isinstance(item, Exception):
            raise item
        if callable(item):
            return item(**kwargs)
        return item

    async def aclose(self) -> None:
        self.closed = True


class FailingProvider:
    def __init__(self, error: ProviderError):
        self.error = error
        self.calls = 0

    async def complete(self, **kwargs: Any) -> ProviderResponse:
        self.calls += 1
        raise self.error

    async def aclose(self) -> None:
        pass


class EvalMockProvider:
    """Solves three easy tasks with real tool calls. Used by the CI eval subset."""

    TOOL_CALLS = {
        "What is 12 * 7?": (
            "calculator",
            {"expression": "12 * 7"},
        ),
        "What is the capital of Japan?": (
            "lookup",
            {"query": "capital of Japan"},
        ),
        "How many words are in the sentence 'the quick brown fox jumps'?": (
            "text_date",
            {"operation": "word_count", "value": "the quick brown fox jumps"},
        ),
    }

    def __init__(self) -> None:
        self.calls = 0

    async def complete(self, **kwargs: Any) -> ProviderResponse:
        self.calls += 1
        messages = kwargs["messages"]
        user_message = next(
            message["content"] for message in messages if message["role"] == "user"
        )
        last = messages[-1]
        if last["role"] == "tool":
            return provider_response(
                f"FINAL ANSWER: {last['content']}",
                input_tokens=20,
                output_tokens=10,
            )

        name, arguments = self.TOOL_CALLS[user_message]
        return provider_response(
            "",
            tool_calls=[tool_call(name, arguments, f"call_{self.calls}")],
            input_tokens=30,
            output_tokens=15,
        )

    async def aclose(self) -> None:
        pass
