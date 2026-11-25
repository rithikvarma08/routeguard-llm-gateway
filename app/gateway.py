from __future__ import annotations

import asyncio
import hashlib
import json
import time
import uuid
from typing import Any, NoReturn

from app.cache import ResponseCache
from app.config import MODELS, Settings, calculate_cost, tier_for_model
from app.db import Database, RequestLog
from app.providers.base import ChatProvider, ProviderError, ProviderResponse
from app.router import RouteDecision, Router, RuleBasedRouter
from app.schemas import ChatRequest, ChatResponse


class GatewayError(Exception):
    def __init__(self, message: str, request_id: str):
        super().__init__(message)
        self.request_id = request_id


class Gateway:
    """Routing, cache, retries, fallback, cost tracking, and logging in one place."""

    def __init__(
        self,
        *,
        settings: Settings,
        provider: ChatProvider,
        database: Database,
        router: Router | None = None,
        cache: ResponseCache | None = None,
    ):
        self.settings = settings
        self.provider = provider
        self.database = database
        self.router = router or RuleBasedRouter()
        self.cache = cache

    async def chat(self, request: ChatRequest) -> ChatResponse:
        request_id = str(uuid.uuid4())
        started = time.perf_counter()
        decision = self._choose_route(request)
        route = tier_for_model(decision.model)
        messages = [message.model_dump(exclude_none=True) for message in request.messages]
        cache_key = self._cache_key(request, messages, decision.model)

        if request.use_cache and self.cache is not None:
            cached = self.cache.get(cache_key)
            if isinstance(cached, ProviderResponse):
                latency_ms = self._elapsed_ms(started)
                reason = f"{decision.reason} | cache hit"
                self._log(
                    request_id=request_id,
                    model=decision.model,
                    route=route,
                    route_reason=reason,
                    input_tokens=0,
                    output_tokens=0,
                    latency_ms=latency_ms,
                    cost_usd=0.0,
                    cache_hit=True,
                    status="success",
                )
                return ChatResponse(
                    id=request_id,
                    model=decision.model,
                    route=route,
                    route_reason=reason,
                    content=cached.content,
                    tool_calls=cached.tool_calls or None,
                    input_tokens=0,
                    output_tokens=0,
                    latency_ms=latency_ms,
                    cost_usd=0.0,
                    cache_hit=True,
                    status="success",
                    finish_reason=cached.finish_reason,
                )

        attempts: list[str] = []
        models = [decision.model, self._fallback_model(route)]

        for model_index, model in enumerate(models):
            for attempt in range(1, self.settings.max_retries + 2):
                try:
                    provider_response = await self.provider.complete(
                        model=model,
                        messages=messages,
                        tools=request.tools,
                        tool_choice=request.tool_choice,
                        temperature=request.temperature,
                        max_tokens=request.max_tokens,
                    )
                except ProviderError as exc:
                    attempts.append(f"{model} attempt {attempt}: {exc}")
                    if not exc.retryable:
                        self._fail(
                            request_id=request_id,
                            decision=decision,
                            route=route,
                            model=model,
                            attempts=attempts,
                            started=started,
                        )
                    if attempt <= self.settings.max_retries:
                        await asyncio.sleep(self._backoff(attempt))
                        continue
                    break
                except Exception as exc:  # Defensive: never leave a request unlogged.
                    attempts.append(f"{model} attempt {attempt}: unexpected {exc!r}")
                    self._fail(
                        request_id=request_id,
                        decision=decision,
                        route=route,
                        model=model,
                        attempts=attempts,
                        started=started,
                    )

                latency_ms = self._elapsed_ms(started)
                cost_usd = calculate_cost(
                    model,
                    provider_response.input_tokens,
                    provider_response.output_tokens,
                )
                reason = decision.reason
                if attempts:
                    reason += f" | {len(attempts)} failed attempt(s) before success"
                if model_index == 1:
                    reason += f" | fallback from {decision.model}"

                self._log(
                    request_id=request_id,
                    model=model,
                    route=route,
                    route_reason=reason,
                    input_tokens=provider_response.input_tokens,
                    output_tokens=provider_response.output_tokens,
                    latency_ms=latency_ms,
                    cost_usd=cost_usd,
                    cache_hit=False,
                    status="success",
                )
                # Do not cache a fallback answer under the primary model's key:
                # the next cache hit would report the wrong model and cost.
                if request.use_cache and self.cache is not None and model == decision.model:
                    self.cache.set(cache_key, provider_response)

                return ChatResponse(
                    id=request_id,
                    model=model,
                    route=route,
                    route_reason=reason,
                    content=provider_response.content,
                    tool_calls=provider_response.tool_calls or None,
                    input_tokens=provider_response.input_tokens,
                    output_tokens=provider_response.output_tokens,
                    latency_ms=latency_ms,
                    cost_usd=cost_usd,
                    cache_hit=False,
                    status="success",
                    finish_reason=provider_response.finish_reason,
                )

        self._fail(
            request_id=request_id,
            decision=decision,
            route=route,
            model=models[-1],
            attempts=attempts,
            started=started,
        )

    def _choose_route(self, request: ChatRequest) -> RouteDecision:
        if request.policy == "auto":
            messages = [message.model_dump(exclude_none=True) for message in request.messages]
            return self.router.route(messages, request.tools)
        model = MODELS[request.policy].name
        return RouteDecision(model=model, reason=f"policy override: always-{request.policy}")

    def _fallback_model(self, route: str) -> str:
        return MODELS["strong" if route == "cheap" else "cheap"].name

    def _cache_key(
        self,
        request: ChatRequest,
        messages: list[dict[str, Any]],
        model: str,
    ) -> str:
        payload = {
            "model": model,
            "messages": messages,
            "tools": request.tools or [],
            "tool_choice": request.tool_choice,
            "temperature": request.temperature,
            "max_tokens": request.max_tokens,
        }
        raw = json.dumps(payload, sort_keys=True, ensure_ascii=False, default=str)
        return hashlib.sha256(raw.encode("utf-8")).hexdigest()

    def _backoff(self, attempt: int) -> float:
        return min(self.settings.retry_base_delay_seconds * (2 ** (attempt - 1)), 8.0)

    def _elapsed_ms(self, started: float) -> float:
        return round((time.perf_counter() - started) * 1000, 2)

    def _fail(
        self,
        *,
        request_id: str,
        decision: RouteDecision,
        route: str,
        model: str,
        attempts: list[str],
        started: float,
    ) -> NoReturn:
        error = " | ".join(attempts) or "provider failed without details"
        self._log(
            request_id=request_id,
            model=model,
            route=route,
            route_reason=f"{decision.reason} | failed after {len(attempts)} attempt(s)",
            input_tokens=0,
            output_tokens=0,
            latency_ms=self._elapsed_ms(started),
            cost_usd=0.0,
            cache_hit=False,
            status="error",
            error=error,
        )
        raise GatewayError(error, request_id)

    def _log(
        self,
        *,
        request_id: str,
        model: str,
        route: str,
        route_reason: str,
        input_tokens: int,
        output_tokens: int,
        latency_ms: float,
        cost_usd: float,
        cache_hit: bool,
        status: str,
        error: str | None = None,
    ) -> None:
        with self.database.session() as session:
            session.add(
                RequestLog(
                    id=request_id,
                    model=model,
                    route=route,
                    route_reason=route_reason,
                    input_tokens=input_tokens,
                    output_tokens=output_tokens,
                    latency_ms=latency_ms,
                    cost_usd=cost_usd,
                    cache_hit=cache_hit,
                    status=status,
                    error=error,
                )
            )

    async def aclose(self) -> None:
        await self.provider.aclose()
