from __future__ import annotations

from dataclasses import replace

from app.agent.agent import Agent, MAX_STEPS
from app.config import MODELS
from app.db import RequestLog
from app.gateway import Gateway
from app.providers.base import ProviderError
from tests.fakes import ScriptedProvider, provider_response, tool_call


async def test_agent_uses_tool_and_logs_every_llm_call(settings, database) -> None:
    provider = ScriptedProvider(
        [
            provider_response(
                "",
                tool_calls=[tool_call("calculator", {"expression": "12 * 7"}, "call_1")],
                input_tokens=30,
                output_tokens=10,
            ),
            provider_response("FINAL ANSWER: 84", input_tokens=20, output_tokens=5),
        ]
    )
    gateway = Gateway(settings=settings, provider=provider, database=database)
    agent = Agent(gateway, policy="auto", max_steps=MAX_STEPS)

    run = await agent.run("What is 12 * 7?", max_steps=3)

    assert run.final_answer == "84"
    assert run.finished is True
    assert run.steps_used == 2
    assert run.steps[0].tool_calls[0].name == "calculator"
    assert run.steps[0].tool_calls[0].result == "84"
    assert run.steps[0].model == MODELS["cheap"].name
    assert run.steps[0].input_tokens == 30
    assert run.steps[0].output_tokens == 10
    assert run.steps[0].cost_usd > 0
    assert run.total_cost_usd > 0
    assert provider.calls[0]["tool_choice"] == "required"
    assert provider.calls[1]["tool_choice"] == "auto"

    with database.session() as session:
        logs = session.query(RequestLog).all()
    assert len(logs) == 2
    assert all(log.status == "success" for log in logs)


async def test_agent_stops_at_step_limit(settings, database) -> None:
    provider = ScriptedProvider(
        [
            provider_response(
                "",
                tool_calls=[tool_call("calculator", {"expression": f"{i}+1"}, f"call_{i}")],
            )
            for i in range(1, 4)
        ]
    )
    gateway = Gateway(settings=settings, provider=provider, database=database)
    agent = Agent(gateway, policy="auto", max_steps=MAX_STEPS)

    run = await agent.run("What is 2 + 2?", max_steps=2)

    assert run.hit_step_limit is True
    assert run.finished is False
    assert run.steps_used == 2
    assert run.final_answer == ""


async def test_agent_breaks_on_repeated_tool_call(settings, database) -> None:
    repeated = tool_call("calculator", {"expression": "1+1"}, "call_1")
    provider = ScriptedProvider(
        [
            provider_response("", tool_calls=[repeated]),
            provider_response("", tool_calls=[repeated]),
            provider_response("FINAL ANSWER: 2"),
        ]
    )
    gateway = Gateway(settings=settings, provider=provider, database=database)
    agent = Agent(gateway, policy="auto", max_steps=MAX_STEPS)

    run = await agent.run("What is 1 + 1?", max_steps=4)

    assert run.repeated_call is True
    assert run.finished is False
    assert run.steps_used == 2
    assert run.steps[1].tool_calls[0].repeated is True
    assert run.steps[1].tool_calls[0].result.startswith("SKIPPED")


async def test_agent_records_tool_error_and_recovers(settings, database) -> None:
    provider = ScriptedProvider(
        [
            provider_response(
                "",
                tool_calls=[tool_call("calculator", {"expression": "(8 + 4 * 2"}, "call_1")],
            ),
            provider_response(
                "",
                tool_calls=[tool_call("calculator", {"expression": "(8 + 4 * 2)"}, "call_2")],
            ),
            provider_response("FINAL ANSWER: 16"),
        ]
    )
    gateway = Gateway(settings=settings, provider=provider, database=database)
    agent = Agent(gateway, policy="auto", max_steps=MAX_STEPS)

    run = await agent.run(
        "Debug this Python expression and return the corrected value: (8 + 4 * 2",
        max_steps=4,
    )

    assert run.final_answer == "16"
    assert run.steps_used == 3
    assert run.steps[0].tool_calls[0].result.startswith("ERROR:")
    assert run.steps[1].tool_calls[0].result == "16"


async def test_agent_surfaces_gateway_failure(settings, database) -> None:
    provider = ScriptedProvider(
        [ProviderError("provider down", retryable=False, status_code=500)]
    )
    gateway = Gateway(
        settings=replace(settings, max_retries=0),
        provider=provider,
        database=database,
    )
    agent = Agent(gateway, policy="auto", max_steps=MAX_STEPS)

    run = await agent.run("What is 12 * 7?", max_steps=3)

    assert run.error is not None
    assert "provider down" in run.error
    assert run.finished is False
    assert run.steps_used == 1
    assert run.steps[0].error is not None

    with database.session() as session:
        log = session.query(RequestLog).one()
    assert log.status == "error"


def test_agent_step_cap_is_six(settings, database) -> None:
    agent = Agent(
        Gateway(settings=settings, provider=ScriptedProvider([]), database=database),
        max_steps=99,
    )
    assert agent.max_steps == 6
