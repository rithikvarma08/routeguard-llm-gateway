from __future__ import annotations

from dataclasses import replace

import httpx
import pytest

from app.cache import ResponseCache
from app.config import MODELS
from app.db import RequestLog
from app.gateway import Gateway, GatewayError
from app.main import create_app
from app.providers.base import ProviderError
from app.schemas import ChatRequest
from tests.fakes import FailingProvider, ScriptedProvider, provider_response


def retry_settings(settings, max_retries: int = 2):
    return replace(settings, max_retries=max_retries)


async def test_retries_with_backoff_then_succeeds(settings, database) -> None:
    provider = ScriptedProvider(
        [
            ProviderError("rate limited", retryable=True, status_code=429),
            provider_response("recovered", input_tokens=10, output_tokens=5),
        ]
    )
    gateway = Gateway(
        settings=retry_settings(settings),
        provider=provider,
        database=database,
    )

    response = await gateway.chat(
        ChatRequest(messages=[{"role": "user", "content": "What is 12 * 7?"}])
    )

    assert len(provider.calls) == 2
    assert {call["model"] for call in provider.calls} == {MODELS["cheap"].name}
    assert response.status == "success"
    assert "failed attempt" in response.route_reason

    with database.session() as session:
        log = session.query(RequestLog).one()
    assert log.status == "success"
    assert log.model == MODELS["cheap"].name


async def test_falls_back_to_strong_after_primary_exhaustion(settings, database) -> None:
    errors = [
        ProviderError("server error", retryable=True, status_code=500)
        for _ in range(3)
    ]
    provider = ScriptedProvider(errors + [provider_response("strong answer")])
    gateway = Gateway(
        settings=retry_settings(settings),
        provider=provider,
        database=database,
    )

    response = await gateway.chat(
        ChatRequest(messages=[{"role": "user", "content": "What is 12 * 7?"}])
    )

    assert [call["model"] for call in provider.calls] == [
        MODELS["cheap"].name,
        MODELS["cheap"].name,
        MODELS["cheap"].name,
        MODELS["strong"].name,
    ]
    assert response.model == MODELS["strong"].name
    assert response.route == "cheap"
    assert "fallback from" in response.route_reason
    assert response.content == "strong answer"

    with database.session() as session:
        log = session.query(RequestLog).one()
    assert log.model == MODELS["strong"].name
    assert log.route == "cheap"
    assert log.status == "success"


async def test_timeout_falls_back_immediately_when_retries_are_zero(settings, database) -> None:
    provider = ScriptedProvider(
        [
            ProviderError("timed out", retryable=True),
            provider_response("fallback answer"),
        ]
    )
    gateway = Gateway(
        settings=retry_settings(settings, max_retries=0),
        provider=provider,
        database=database,
    )

    response = await gateway.chat(
        ChatRequest(messages=[{"role": "user", "content": "What is 12 * 7?"}])
    )

    assert [call["model"] for call in provider.calls] == [
        MODELS["cheap"].name,
        MODELS["strong"].name,
    ]
    assert response.model == MODELS["strong"].name


async def test_all_models_fail_and_error_is_logged(settings, database) -> None:
    provider = ScriptedProvider(
        [
            ProviderError("server error", retryable=True, status_code=503)
            for _ in range(6)
        ]
    )
    gateway = Gateway(
        settings=retry_settings(settings),
        provider=provider,
        database=database,
    )

    with pytest.raises(GatewayError) as exc_info:
        await gateway.chat(
            ChatRequest(messages=[{"role": "user", "content": "What is 12 * 7?"}])
        )

    assert len(provider.calls) == 6
    assert exc_info.value.request_id

    with database.session() as session:
        log = session.query(RequestLog).one()
    assert log.id == exc_info.value.request_id
    assert log.status == "error"
    assert log.route == "cheap"
    assert log.model == MODELS["strong"].name
    assert log.input_tokens == 0
    assert log.cost_usd == 0
    assert "server error" in log.error


async def test_non_retryable_error_does_not_fallback(settings, database) -> None:
    provider = ScriptedProvider(
        [ProviderError("bad request", retryable=False, status_code=400)]
    )
    gateway = Gateway(
        settings=retry_settings(settings),
        provider=provider,
        database=database,
    )

    with pytest.raises(GatewayError):
        await gateway.chat(
            ChatRequest(messages=[{"role": "user", "content": "What is 12 * 7?"}])
        )

    assert len(provider.calls) == 1
    with database.session() as session:
        log = session.query(RequestLog).one()
    assert log.status == "error"
    assert log.model == MODELS["cheap"].name


async def test_cache_is_not_written_on_failure(settings, database) -> None:
    cache = ResponseCache(ttl_seconds=60, max_entries=10)
    provider = ScriptedProvider(
        [
            ProviderError("bad gateway", retryable=True, status_code=502),
            ProviderError("bad gateway", retryable=True, status_code=502),
        ]
    )
    gateway = Gateway(
        settings=retry_settings(settings, max_retries=0),
        provider=provider,
        database=database,
        cache=cache,
    )

    with pytest.raises(GatewayError):
        await gateway.chat(
            ChatRequest(messages=[{"role": "user", "content": "What is 12 * 7?"}])
        )

    assert len(cache) == 0


async def test_fallback_response_is_not_cached_under_primary_key(settings, database) -> None:
    cache = ResponseCache(ttl_seconds=60, max_entries=10)
    provider = ScriptedProvider(
        [
            ProviderError("server error", retryable=True, status_code=500),
            provider_response("fallback answer"),
        ]
    )
    gateway = Gateway(
        settings=retry_settings(settings, max_retries=0),
        provider=provider,
        database=database,
        cache=cache,
    )

    response = await gateway.chat(
        ChatRequest(messages=[{"role": "user", "content": "What is 12 * 7?"}])
    )

    assert response.model == MODELS["strong"].name
    assert len(cache) == 0


async def test_api_returns_502_after_total_failure(settings, database) -> None:
    provider = FailingProvider(
        ProviderError("upstream down", retryable=True, status_code=500)
    )
    gateway = Gateway(
        settings=retry_settings(settings, max_retries=0),
        provider=provider,
        database=database,
    )
    app = create_app(settings=settings, gateway=gateway)

    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        response = await client.post(
            "/v1/chat",
            json={"messages": [{"role": "user", "content": "What is 12 * 7?"}]},
        )

    assert response.status_code == 502
    payload = response.json()
    assert "upstream down" in payload["error"]
    assert payload["request_id"]

    with database.session() as session:
        log = session.query(RequestLog).one()
    assert log.status == "error"


def test_exponential_backoff_is_capped(settings) -> None:
    gateway = Gateway(
        settings=replace(settings, retry_base_delay_seconds=0.5),
        provider=ScriptedProvider([]),
        database=None,
    )
    assert gateway._backoff(1) == 0.5
    assert gateway._backoff(2) == 1.0
    assert gateway._backoff(3) == 2.0
    assert gateway._backoff(10) == 8.0
