from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from app.agent.agent import Agent, AgentRun
from app.evals.scorers import score_run
from app.evals.tasks import DIFFICULTIES, EvalTask
from app.gateway import Gateway

POLICIES = {
    "router": "auto",
    "always-cheap": "cheap",
    "always-strong": "strong",
}


def _write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, ensure_ascii=False)


def _mean(values: list[float]) -> float:
    return sum(values) / len(values) if values else 0.0


def summarize(policy_name: str, results: list[dict[str, Any]]) -> dict[str, Any]:
    total = len(results)
    passed = sum(1 for result in results if result["passed"])

    def scorer_score(name: str, subset: list[dict[str, Any]]) -> float:
        return round(_mean([item[name]["score"] for item in subset]), 4)

    def scorer_pass_rate(name: str, subset: list[dict[str, Any]]) -> float:
        return round(
            _mean([1.0 if item[name]["passed"] else 0.0 for item in subset]),
            4,
        )

    by_difficulty: dict[str, Any] = {}
    for difficulty in DIFFICULTIES:
        subset = [item for item in results if item["difficulty"] == difficulty]
        subset_passed = sum(1 for item in subset if item["passed"])
        by_difficulty[difficulty] = {
            "tasks": len(subset),
            "passed": subset_passed,
            "pass_rate": round(subset_passed / len(subset), 4) if subset else 0.0,
            "answer_score": scorer_score("answer", subset),
            "tool_score": scorer_score("tool", subset),
            "step_score": scorer_score("step", subset),
            "total_cost_usd": round(sum(item["total_cost_usd"] for item in subset), 10),
            "avg_latency_ms": round(_mean([item["total_latency_ms"] for item in subset]), 2),
        }

    return {
        "policy": policy_name,
        "tasks": total,
        "passed": passed,
        "pass_rate": round(passed / total, 4) if total else 0.0,
        "scorer_scores": {
            "answer": scorer_score("answer", results),
            "tool": scorer_score("tool", results),
            "step": scorer_score("step", results),
        },
        "scorer_pass_rates": {
            "answer": scorer_pass_rate("answer", results),
            "tool": scorer_pass_rate("tool", results),
            "step": scorer_pass_rate("step", results),
        },
        "total_cost_usd": round(sum(item["total_cost_usd"] for item in results), 10),
        "avg_latency_ms": round(_mean([item["total_latency_ms"] for item in results]), 2),
        "avg_steps": round(_mean([float(item["steps_used"]) for item in results]), 2),
        "by_difficulty": by_difficulty,
    }


async def run_policy(
    *,
    policy_name: str,
    tasks: list[EvalTask],
    gateway: Gateway,
    output_dir: Path,
    agent_max_steps: int = 6,
    progress: bool = True,
) -> dict[str, Any]:
    if policy_name not in POLICIES:
        raise ValueError(f"Unknown policy: {policy_name}")
    if gateway.cache is not None:
        gateway.cache.clear()

    policy = POLICIES[policy_name]
    traces_dir = output_dir / "traces" / policy_name
    results: list[dict[str, Any]] = []

    for task in tasks:
        agent = Agent(
            gateway,
            policy=policy,
            max_steps=agent_max_steps,
            use_cache=False,
        )
        try:
            run = await agent.run(task.question, max_steps=task.max_steps)
        except Exception as exc:
            run = AgentRun(
                question=task.question,
                final_answer="",
                error=f"runner error: {exc}",
            )

        result = score_run(task, run)
        result["policy"] = policy_name
        trace = run.to_trace()
        trace_path = traces_dir / f"{task.id}.json"
        _write_json(trace_path, trace)
        result["trace_file"] = trace_path.relative_to(output_dir).as_posix()
        results.append(result)

        if progress:
            status = "PASS" if result["passed"] else "FAIL"
            print(
                f"[{policy_name}] {task.id} ({task.difficulty}): {status} "
                f"steps={result['steps_used']} cost=${result['total_cost_usd']:.6f}"
            )

    summary = summarize(policy_name, results)
    _write_json(output_dir / f"{policy_name}_tasks.json", results)
    _write_json(output_dir / f"{policy_name}_summary.json", summary)
    return summary


def compare(summaries: list[dict[str, Any]]) -> dict[str, Any]:
    by_name = {summary["policy"]: summary for summary in summaries}
    strong = by_name.get("always-strong")
    cheap = by_name.get("always-cheap")
    router = by_name.get("router")
    comparison: dict[str, Any] = {}

    if strong and router and strong["total_cost_usd"] > 0:
        comparison["router_cost_reduction_vs_strong_pct"] = round(
            (strong["total_cost_usd"] - router["total_cost_usd"])
            / strong["total_cost_usd"]
            * 100,
            2,
        )
    if strong and router:
        comparison["router_pass_rate_gap_vs_strong_points"] = round(
            (strong["pass_rate"] - router["pass_rate"]) * 100,
            2,
        )
    if cheap and router and cheap["total_cost_usd"] > 0:
        comparison["router_cost_premium_vs_cheap_pct"] = round(
            (router["total_cost_usd"] - cheap["total_cost_usd"])
            / cheap["total_cost_usd"]
            * 100,
            2,
        )
    return comparison


async def run_experiment(
    *,
    tasks: list[EvalTask],
    gateway: Gateway,
    output_dir: Path,
    policies: tuple[str, ...] = ("always-cheap", "always-strong", "router"),
    agent_max_steps: int = 6,
    progress: bool = True,
) -> dict[str, Any]:
    output_dir.mkdir(parents=True, exist_ok=True)
    summaries = []
    for policy_name in policies:
        summary = await run_policy(
            policy_name=policy_name,
            tasks=tasks,
            gateway=gateway,
            output_dir=output_dir,
            agent_max_steps=agent_max_steps,
            progress=progress,
        )
        summaries.append(summary)

    experiment = {
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "task_count": len(tasks),
        "policies": summaries,
        "comparison": compare(summaries),
    }
    _write_json(output_dir / "experiment.json", experiment)
    return experiment
