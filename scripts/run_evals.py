from __future__ import annotations

import argparse
import asyncio
import sys
from pathlib import Path

# Allow `python scripts/run_evals.py` from the repository root.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.cache import ResponseCache
from app.config import Settings
from app.db import Database
from app.evals.report import render_markdown
from app.evals.runner import POLICIES, run_policy
from app.evals.tasks import filter_tasks, load_tasks
from app.gateway import Gateway
from app.providers.groq import GroqProvider
from app.router import RuleBasedRouter


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run agent evals under one routing policy.")
    parser.add_argument("--policy", choices=sorted(POLICIES), default="router")
    parser.add_argument("--task-ids", help="Comma-separated task IDs, e.g. easy_01,easy_03")
    parser.add_argument("--difficulty", choices=["easy", "medium", "hard"])
    parser.add_argument("--limit", type=int, help="Run only the first N selected tasks")
    parser.add_argument("--output-dir", default="results/evals")
    parser.add_argument("--cache", action="store_true", help="Enable the response cache")
    parser.add_argument("--no-progress", action="store_true")
    return parser.parse_args()


async def main() -> None:
    args = parse_args()
    settings = Settings.from_env()
    try:
        settings.require_groq_key()
    except RuntimeError as exc:
        raise SystemExit(str(exc)) from exc

    task_ids = [item.strip() for item in args.task_ids.split(",")] if args.task_ids else None
    tasks = filter_tasks(
        load_tasks(),
        task_ids=task_ids,
        difficulty=args.difficulty,
        limit=args.limit,
    )
    if not tasks:
        raise SystemExit("No tasks matched the selected filters.")

    database = Database(settings.database_url)
    database.init()
    provider = GroqProvider(settings)
    gateway = Gateway(
        settings=settings,
        provider=provider,
        database=database,
        router=RuleBasedRouter(),
        cache=(
            ResponseCache(settings.cache_ttl_seconds, settings.cache_max_entries)
            if args.cache
            else None
        ),
    )

    output_dir = Path(args.output_dir)
    try:
        summary = await run_policy(
            policy_name=args.policy,
            tasks=tasks,
            gateway=gateway,
            output_dir=output_dir,
            progress=not args.no_progress,
        )
    finally:
        await gateway.aclose()
        database.dispose()

    print()
    print(render_markdown([summary]))
    print()
    print(f"Tasks: {output_dir / (args.policy + '_tasks.json')}")
    print(f"Summary: {output_dir / (args.policy + '_summary.json')}")
    print(f"Traces: {output_dir / 'traces' / args.policy}")


if __name__ == "__main__":
    asyncio.run(main())
