from __future__ import annotations

from typing import Any

import httpx

from app.config import Settings
from app.providers.base import ChatProvider, ProviderError, ProviderResponse


class GroqProvider(ChatProvider):
    """Minimal OpenAI-compatible client. No SDK, so the request is visible."""

    def __init__(self, settings: Settings):
        api_key = settings.require_groq_key()
        self._timeout = settings.request_timeout_seconds
        self._chat_url = f"{settings.groq_base_url.rstrip('/')}/chat/completions"
        self._client = httpx.AsyncClient(
            headers={
                "Authorization": f"Bearer {api_key}",
                "Content-Type": "application/json",
            },
            timeout=httpx.Timeout(self._timeout),
        )

    async def complete(
        self,
        *,
        model: str,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
        tool_choice: str | dict[str, Any] | None = None,
        temperature: float = 0.0,
        max_tokens: int = 512,
    ) -> ProviderResponse:
        payload: dict[str, Any] = {
            "model": model,
            "messages": messages,
            "temperature": temperature,
            "max_completion_tokens": max_tokens,
        }
        if tools:
            payload["tools"] = tools
        if tool_choice is not None:
            payload["tool_choice"] = tool_choice

        try:
            response = await self._client.post(self._chat_url, json=payload)
        except httpx.TimeoutException as exc:
            raise ProviderError(
                f"Groq timed out after {self._timeout:g}s",
                retryable=True,
            ) from exc
        except httpx.TransportError as exc:
            raise ProviderError(f"Groq transport error: {exc}", retryable=True) from exc

        if response.status_code >= 400:
            body = response.text[:500]
            retryable = response.status_code == 429 or response.status_code >= 500
            raise ProviderError(
                f"Groq HTTP {response.status_code}: {body}",
                retryable=retryable,
                status_code=response.status_code,
            )

        try:
            data = response.json()
            choice = data["choices"][0]
            message = choice.get("message") or {}
            usage = data.get("usage") or {}
        except (ValueError, KeyError, IndexError, TypeError) as exc:
            raise ProviderError(
                f"Groq returned an invalid response: {response.text[:300]}",
                retryable=True,
                status_code=response.status_code,
            ) from exc

        return ProviderResponse(
            content=message.get("content") or "",
            tool_calls=message.get("tool_calls") or [],
            input_tokens=int(usage.get("prompt_tokens") or 0),
            output_tokens=int(usage.get("completion_tokens") or 0),
            finish_reason=choice.get("finish_reason") or "stop",
        )

    async def aclose(self) -> None:
        await self._client.aclose()
