from __future__ import annotations

import json

from app.db import RequestLog
from app.evals.report import write_experiment_report
from app.evals.runner import run_experiment
from app.evals.tasks import filter_tasks, load_tasks
from app.gateway import Gateway
from tests.fakes import EvalMockProvider


async def test_eval_pipeline_on_three_tasks(settings, database, tmp_path) -> None:
    tasks = filter_tasks(
        load_tasks(),
        task_ids=["easy_01", "easy_03", "easy_05"],
    )
    provider = EvalMockProvider()
    gateway = Gateway(
        settings=settings,
        provider=provider,
        database=database,
        cache=None,
    )
    output_dir = tmp_path / "experiment"

    experiment = await run_experiment(
        tasks=tasks,
        gateway=gateway,
        output_dir=output_dir,
        progress=False,
    )
    report_path, chart_path = write_experiment_report(experiment, output_dir)

    assert experiment["task_count"] == 3
    assert len(experiment["policies"]) == 3
    for summary in experiment["policies"]:
        assert summary["passed"] == 3
        assert summary["pass_rate"] == 1.0
        assert summary["scorer_scores"] == {"answer": 1.0, "tool": 1.0, "step": 1.0}
    assert experiment["comparison"]["router_cost_reduction_vs_strong_pct"] == 50.0
    assert experiment["comparison"]["router_pass_rate_gap_vs_strong_points"] == 0.0

    assert (output_dir / "experiment.json").exists()
    assert (output_dir / "router_tasks.json").exists()
    assert (output_dir / "router_summary.json").exists()
    assert report_path.exists()
    assert chart_path.exists()
    assert chart_path.stat().st_size > 0
    assert "router" in report_path.read_text(encoding="utf-8")

    trace = json.loads(
        (output_dir / "traces" / "router" / "easy_01.json").read_text(encoding="utf-8")
    )
    assert trace["final_answer"] == "84"
    assert trace["steps_used"] == 2
    assert trace["steps"][0]["tool_calls"][0]["name"] == "calculator"
    assert trace["steps"][0]["tool_calls"][0]["result"] == "84"

    with database.session() as session:
        logs = session.query(RequestLog).all()
    assert len(logs) == 18
    assert all(log.status == "success" for log in logs)
