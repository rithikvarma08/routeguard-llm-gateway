from __future__ import annotations

from pathlib import Path
from typing import Any


def _percent(value: float) -> str:
    return f"{value * 100:.1f}%"


def _cost(value: float) -> str:
    return f"${value:.6f}"


def render_markdown(summaries: list[dict[str, Any]]) -> str:
    lines = [
        "| Policy | Pass rate | Answer | Tool | Step | Total cost | Avg latency | Easy | Medium | Hard |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for summary in summaries:
        scores = summary["scorer_scores"]
        by_difficulty = summary["by_difficulty"]
        lines.append(
            "| {policy} | {pass_rate} | {answer} | {tool} | {step} | {cost} | {latency} ms | {easy} | {medium} | {hard} |".format(
                policy=summary["policy"],
                pass_rate=_percent(summary["pass_rate"]),
                answer=_percent(scores["answer"]),
                tool=_percent(scores["tool"]),
                step=_percent(scores["step"]),
                cost=_cost(summary["total_cost_usd"]),
                latency=f"{summary['avg_latency_ms']:.0f}",
                easy=_percent(by_difficulty["easy"]["pass_rate"]),
                medium=_percent(by_difficulty["medium"]["pass_rate"]),
                hard=_percent(by_difficulty["hard"]["pass_rate"]),
            )
        )
    return "\n".join(lines)


def render_comparison(comparison: dict[str, Any]) -> str:
    if not comparison:
        return "No router comparison was produced."
    lines = []
    if "router_cost_reduction_vs_strong_pct" in comparison:
        lines.append(
            f"- Cost reduction vs always-strong: "
            f"**{comparison['router_cost_reduction_vs_strong_pct']:.2f}%**"
        )
    if "router_pass_rate_gap_vs_strong_points" in comparison:
        lines.append(
            f"- Pass-rate gap vs always-strong: "
            f"**{comparison['router_pass_rate_gap_vs_strong_points']:.2f} points**"
        )
    if "router_cost_premium_vs_cheap_pct" in comparison:
        lines.append(
            f"- Cost premium vs always-cheap: "
            f"**{comparison['router_cost_premium_vs_cheap_pct']:.2f}%**"
        )
    return "\n".join(lines)


def plot_cost_vs_pass_rate(
    summaries: list[dict[str, Any]],
    path: Path,
) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    figure, axis = plt.subplots(figsize=(9, 6))
    colors = {
        "always-cheap": "#2a9d8f",
        "always-strong": "#e76f51",
        "router": "#264653",
    }
    for summary in summaries:
        cost = summary["total_cost_usd"]
        pass_rate = summary["pass_rate"] * 100
        axis.scatter(
            cost,
            pass_rate,
            s=140,
            color=colors.get(summary["policy"], "#666666"),
            edgecolor="white",
            linewidth=1.5,
            zorder=3,
        )
        axis.annotate(
            f"{summary['policy']}\n{pass_rate:.1f}% / ${cost:.6f}",
            (cost, pass_rate),
            textcoords="offset points",
            xytext=(10, 10),
            fontsize=9,
        )

    axis.set_xlabel("Total cost (USD)")
    axis.set_ylabel("Pass rate (%)")
    axis.set_title("RouteGuard: cost vs agent-eval pass rate")
    axis.set_ylim(0, 105)
    axis.grid(True, alpha=0.3, linestyle="--")
    axis.spines["top"].set_visible(False)
    axis.spines["right"].set_visible(False)
    figure.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path, dpi=160, bbox_inches="tight")
    plt.close(figure)


def write_experiment_report(experiment: dict[str, Any], output_dir: Path) -> tuple[Path, Path]:
    summaries = experiment["policies"]
    table = render_markdown(summaries)
    comparison = render_comparison(experiment.get("comparison", {}))
    markdown = f"""# RouteGuard experiment

Generated: {experiment.get('generated_at', 'unknown')}

Tasks: {experiment.get('task_count', 'unknown')}

{table}

## Routing result

{comparison}

Scores are averages across tasks. A task passes only when answer, tool, and step scorers all pass.
"""
    report_path = output_dir / "results.md"
    report_path.write_text(markdown, encoding="utf-8")

    chart_path = output_dir / "cost_vs_pass_rate.png"
    plot_cost_vs_pass_rate(summaries, chart_path)
    return report_path, chart_path
