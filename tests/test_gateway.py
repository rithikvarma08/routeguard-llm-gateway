from __future__ import annotations

import httpx
import pytest

from app.cache import ResponseCache
from app.config import MODELS, calculate_cost
from app.db import RequestLog
from app.gateway import Gateway
from app.main import create_app
from app.router import RouteDecision
from app.schemas import ChatRequest
from tests.fakes import ScriptedProvider, provider_response


async def test_success_logs_one_row(settings, database) -> None:
    provider = ScriptedProvider(
        [provider_response("hello", input_tokens=1_000_000, output_tokens=1_000_000)]
    )
    gateway = Gateway(settings=settings, provider=provider, database=database)

    response = await gateway.chat(
        ChatRequest(messages=[{"role": "user", "content": "What is 12 * 7?"}])
    )

    assert response.model == MODELS["cheap"].name
    assert response.route == "cheap"
    assert response.cost_usd == pytest.approx(0.375)
    assert response.cache_hit is False
    assert response.status == "success"

    with database.session() as session:
        logs = session.query(RequestLog).all()
    assert len(logs) == 1
    log = logs[0]
    assert log.id == response.id
    assert log.model == response.model
    assert log.route == "cheap"
    assert log.route_reason == response.route_reason
    assert log.input_tokens == 1_000_000
    assert log.output_tokens == 1_000_000
    assert log.cost_usd == pytest.approx(0.375)
    assert log.cache_hit is False
    assert log.status == "success"
    assert log.error is None
    assert log.timestamp is not None


def test_cost_formula_uses_per_million_prices() -> None:
    assert calculate_cost(MODELS["cheap"].name, 1_000_000, 0) == pytest.approx(0.075)
    assert calculate_cost(MODELS["cheap"].name, 0, 1_000_000) == pytest.approx(0.30)
    assert calculate_cost(MODELS["strong"].name, 1_000_000, 1_000_000) == pytest.approx(
        0.75
    )


async def test_cache_hit_costs_zero_and_logs(settings, database) -> None:
    provider = ScriptedProvider(
        [provider_response("cached answer", input_tokens=100, output_tokens=50)]
    )
    gateway = Gateway(
        settings=settings,
        provider=provider,
        database=database,
        cache=ResponseCache(ttl_seconds=60, max_entries=10),
    )
    request = ChatRequest(messages=[{"role": "user", "content": "What is 2 + 2?"}])

    first = await gateway.chat(request)
    second = await gateway.chat(request)

    assert len(provider.calls) == 1
    assert first.cache_hit is False
    assert second.cache_hit is True
    assert second.input_tokens == 0
    assert second.output_tokens == 0
    assert second.cost_usd == 0
    assert "cache hit" in second.route_reason
    assert second.content == "cached answer"

    with database.session() as session:
        logs = session.query(RequestLog).all()
    assert len(logs) == 2
    assert sum(1 for log in logs if log.cache_hit) == 1


async def test_cache_can_be_bypassed_per_request(settings, database) -> None:
    provider = ScriptedProvider([provider_response("one"), provider_response("two")])
    gateway = Gateway(
        settings=settings,
        provider=provider,
        database=database,
        cache=ResponseCache(ttl_seconds=60, max_entries=10),
    )
    request = ChatRequest(
        messages=[{"role": "user", "content": "What is 2 + 2?"}],
        use_cache=False,
    )

    first = await gateway.chat(request)
    second = await gateway.chat(request)

    assert first.cache_hit is False
    assert second.cache_hit is False
    assert len(provider.calls) == 2


async def test_policy_override_skips_router(settings, database) -> None:
    provider = ScriptedProvider([provider_response("strong answer")])
    gateway = Gateway(settings=settings, provider=provider, database=database)

    response = await gateway.chat(
        ChatRequest(
            messages=[{"role": "user", "content": "What is 12 * 7?"}],
            policy="strong",
        )
    )

    assert response.model == MODELS["strong"].name
    assert response.route == "strong"
    assert "policy override" in response.route_reason


async def test_router_is_replaceable(settings, database) -> None:
    class FixedRouter:
        def route(self, messages, tools):
            return RouteDecision(model=MODELS["strong"].name, reason="classifier says hard")

    provider = ScriptedProvider([provider_response("ok")])
    gateway = Gateway(
        settings=settings,
        provider=provider,
        database=database,
        router=FixedRouter(),
    )

    response = await gateway.chat(
        ChatRequest(messages=[{"role": "user", "content": "anything"}])
    )

    assert response.route == "strong"
    assert response.route_reason == "classifier says hard"


async def test_api_chat(settings, database) -> None:
    provider = ScriptedProvider([provider_response("84", input_tokens=12, output_tokens=3)])
    gateway = Gateway(settings=settings, provider=provider, database=database)
    app = create_app(settings=settings, gateway=gateway)

    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        response = await client.post(
            "/v1/chat",
            json={
                "messages": [{"role": "user", "content": "What is 12 * 7?"}],
                "policy": "cheap",
            },
        )

    assert response.status_code == 200
    payload = response.json()
    assert payload["model"] == MODELS["cheap"].name
    assert payload["route"] == "cheap"
    assert payload["content"] == "84"
    assert payload["status"] == "success"


async def test_health(settings, database) -> None:
    gateway = Gateway(settings=settings, provider=ScriptedProvider([]), database=database)
    app = create_app(settings=settings, gateway=gateway)

    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        response = await client.get("/health")

    assert response.status_code == 200
    assert response.json() == {
        "status": "ok",
        "service": "routeguard",
        "version": "0.1.0",
        "gateway_ready": True,
    }
