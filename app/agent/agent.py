from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from typing import Any

from app.agent.prompts import SYSTEM_PROMPT
from app.agent.tools import TOOL_SCHEMAS, execute_tool
from app.gateway import Gateway, GatewayError
from app.schemas import ChatRequest

MAX_STEPS = 6


@dataclass
class ToolCallTrace:
    id: str
    name: str
    arguments: str
    result: str
    repeated: bool = False
    error: str | None = None


@dataclass
class AgentStep:
    step: int
    request_id: str
    model: str
    route: str
    route_reason: str
    content: str
    tool_calls: list[ToolCallTrace] = field(default_factory=list)
    input_tokens: int = 0
    output_tokens: int = 0
    cost_usd: float = 0.0
    latency_ms: float = 0.0
    cache_hit: bool = False
    finish_reason: str = "stop"
    error: str | None = None


@dataclass
class AgentRun:
    question: str
    final_answer: str
    steps: list[AgentStep] = field(default_factory=list)
    finished: bool = False
    hit_step_limit: bool = False
    repeated_call: bool = False
    error: str | None = None

    @property
    def steps_used(self) -> int:
        return len(self.steps)

    @property
    def total_cost_usd(self) -> float:
        return round(sum(step.cost_usd for step in self.steps), 10)

    @property
    def total_latency_ms(self) -> float:
        return round(sum(step.latency_ms for step in self.steps), 2)

    @property
    def models_used(self) -> list[str]:
        return sorted({step.model for step in self.steps if step.model})

    def to_trace(self) -> dict[str, Any]:
        return {
            "question": self.question,
            "final_answer": self.final_answer,
            "finished": self.finished,
            "hit_step_limit": self.hit_step_limit,
            "repeated_call": self.repeated_call,
            "error": self.error,
            "steps_used": self.steps_used,
            "total_cost_usd": self.total_cost_usd,
            "total_latency_ms": self.total_latency_ms,
            "models_used": self.models_used,
            "steps": [asdict(step) for step in self.steps],
        }


def _extract_final(content: str) -> str:
    marker = "final answer:"
    index = content.lower().rfind(marker)
    if index != -1:
        return content[index + len(marker) :].strip()
    return content.strip()


def _normalize_tool_calls(
    calls: list[dict[str, Any]],
    step_number: int,
) -> list[dict[str, Any]]:
    normalized: list[dict[str, Any]] = []
    for index, raw_call in enumerate(calls):
        if not isinstance(raw_call, dict):
            continue
        call = dict(raw_call)
        function = dict(call.get("function") or {})
        arguments = function.get("arguments", "{}")
        if not isinstance(arguments, str):
            arguments = json.dumps(arguments)
        function["arguments"] = arguments
        call["id"] = call.get("id") or f"call_{step_number}_{index}"
        call["type"] = call.get("type") or "function"
        call["function"] = function
        normalized.append(call)
    return normalized


class Agent:
    """Tool-using loop. Every LLM call goes through the gateway."""

    def __init__(
        self,
        gateway: Gateway,
        *,
        policy: str = "auto",
        max_steps: int = MAX_STEPS,
        temperature: float = 0.0,
        max_tokens: int = 512,
        use_cache: bool = False,
    ):
        self.gateway = gateway
        self.policy = policy
        self.max_steps = min(max_steps, MAX_STEPS)
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.use_cache = use_cache

    async def run(self, question: str, max_steps: int | None = None) -> AgentRun:
        step_limit = min(max_steps or self.max_steps, self.max_steps)
        messages: list[dict[str, Any]] = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": question},
        ]
        steps: list[AgentStep] = []
        seen_calls: set[str] = set()
        repeated_call = False
        finished = False
        hit_step_limit = False
        error: str | None = None
        final_answer = ""

        for step_number in range(1, step_limit + 1):
            request = ChatRequest(
                messages=messages,
                tools=TOOL_SCHEMAS,
                tool_choice="required" if step_number == 1 else "auto",
                temperature=self.temperature,
                max_tokens=self.max_tokens,
                policy=self.policy,
                use_cache=self.use_cache,
            )
            try:
                response = await self.gateway.chat(request)
            except GatewayError as exc:
                steps.append(
                    AgentStep(
                        step=step_number,
                        request_id=exc.request_id,
                        model="",
                        route=self.policy,
                        route_reason="gateway error",
                        content="",
                        finish_reason="error",
                        error=str(exc),
                    )
                )
                error = str(exc)
                break

            tool_calls = _normalize_tool_calls(response.tool_calls or [], step_number)
            tool_traces: list[ToolCallTrace] = []

            if tool_calls:
                assistant_message: dict[str, Any] = {
                    "role": "assistant",
                    "tool_calls": tool_calls,
                }
                if response.content:
                    assistant_message["content"] = response.content
                messages.append(assistant_message)
                for call in tool_calls:
                    function = call.get("function") or {}
                    name = str(function.get("name", ""))
                    raw_arguments = str(function.get("arguments", "{}"))

                    try:
                        arguments = json.loads(raw_arguments)
                        if not isinstance(arguments, dict):
                            raise ValueError("arguments must be a JSON object")
                        parse_error: str | None = None
                    except Exception as exc:
                        arguments = {}
                        parse_error = f"invalid arguments: {exc}"

                    signature = f"{name}:{json.dumps(arguments, sort_keys=True, default=str)}"
                    if parse_error is None and signature in seen_calls:
                        result = "SKIPPED: repeated tool call"
                        tool_traces.append(
                            ToolCallTrace(
                                id=str(call["id"]),
                                name=name,
                                arguments=raw_arguments,
                                result=result,
                                repeated=True,
                                error=result,
                            )
                        )
                        messages.append(
                            {
                                "role": "tool",
                                "tool_call_id": str(call["id"]),
                                "name": name,
                                "content": result,
                            }
                        )
                        repeated_call = True
                        break

                    if parse_error is None:
                        seen_calls.add(signature)
                        result = execute_tool(name, arguments)
                    else:
                        result = f"ERROR: {parse_error}"

                    tool_traces.append(
                        ToolCallTrace(
                            id=str(call["id"]),
                            name=name,
                            arguments=raw_arguments,
                            result=result,
                            error=result if result.startswith("ERROR:") else None,
                        )
                    )
                    messages.append(
                        {
                            "role": "tool",
                            "tool_call_id": str(call["id"]),
                            "name": name,
                            "content": result,
                        }
                    )

            steps.append(
                AgentStep(
                    step=step_number,
                    request_id=response.id,
                    model=response.model,
                    route=response.route,
                    route_reason=response.route_reason,
                    content=response.content,
                    tool_calls=tool_traces,
                    input_tokens=response.input_tokens,
                    output_tokens=response.output_tokens,
                    cost_usd=response.cost_usd,
                    latency_ms=response.latency_ms,
                    cache_hit=response.cache_hit,
                    finish_reason=response.finish_reason,
                )
            )

            if repeated_call:
                break
            if not tool_calls:
                final_answer = _extract_final(response.content)
                finished = bool(final_answer)
                break
        else:
            hit_step_limit = True
            if steps:
                final_answer = _extract_final(steps[-1].content)

        return AgentRun(
            question=question,
            final_answer=final_answer,
            steps=steps,
            finished=finished,
            hit_step_limit=hit_step_limit,
            repeated_call=repeated_call,
            error=error,
        )
