from __future__ import annotations

import argparse
import asyncio
import sys
from pathlib import Path

# Allow `python scripts/run_experiment.py` from the repository root.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.config import Settings
from app.db import Database
from app.evals.report import (
    render_comparison,
    render_markdown,
    write_experiment_report,
)
from app.evals.runner import run_experiment
from app.evals.tasks import filter_tasks, load_tasks
from app.gateway import Gateway
from app.providers.groq import GroqProvider
from app.router import RuleBasedRouter


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run the same eval tasks under always-cheap, always-strong, and router."
    )
    parser.add_argument("--task-ids", help="Comma-separated task IDs for a cheaper subset")
    parser.add_argument("--difficulty", choices=["easy", "medium", "hard"])
    parser.add_argument("--limit", type=int, help="Run only the first N selected tasks")
    parser.add_argument("--output-dir", default="results/experiment")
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
    # Cache is intentionally disabled: this experiment measures routing quality and cost.
    gateway = Gateway(
        settings=settings,
        provider=provider,
        database=database,
        router=RuleBasedRouter(),
        cache=None,
    )

    output_dir = Path(args.output_dir)
    try:
        experiment = await run_experiment(
            tasks=tasks,
            gateway=gateway,
            output_dir=output_dir,
            progress=not args.no_progress,
        )
    finally:
        await gateway.aclose()
        database.dispose()

    report_path, chart_path = write_experiment_report(experiment, output_dir)
    print()
    print(render_markdown(experiment["policies"]))
    print()
    print(render_comparison(experiment["comparison"]))
    print()
    print(f"Experiment JSON: {output_dir / 'experiment.json'}")
    print(f"Report: {report_path}")
    print(f"Chart: {chart_path}")


if __name__ == "__main__":
    asyncio.run(main())
