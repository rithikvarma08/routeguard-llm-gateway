from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

TASKS_PATH = Path(__file__).with_name("tasks.json")
DIFFICULTIES = ("easy", "medium", "hard")


@dataclass(frozen=True)
class EvalTask:
    id: str
    question: str
    difficulty: str
    expected_answer: str
    expected_tools: list[str]
    max_steps: int

    @classmethod
    def from_dict(cls, data: dict) -> "EvalTask":
        difficulty = data["difficulty"]
        if difficulty not in DIFFICULTIES:
            raise ValueError(f"Task {data.get('id')} has invalid difficulty: {difficulty}")
        max_steps = int(data["max_steps"])
        if not 1 <= max_steps <= 6:
            raise ValueError(f"Task {data.get('id')} max_steps must be between 1 and 6")
        expected_tools = list(data["expected_tools"])
        if not expected_tools:
            raise ValueError(f"Task {data.get('id')} must list at least one expected tool")
        return cls(
            id=str(data["id"]),
            question=str(data["question"]),
            difficulty=difficulty,
            expected_answer=str(data["expected_answer"]),
            expected_tools=expected_tools,
            max_steps=max_steps,
        )


def load_tasks(path: str | Path | None = None) -> list[EvalTask]:
    task_path = Path(path) if path else TASKS_PATH
    with task_path.open(encoding="utf-8") as handle:
        raw = json.load(handle)
    tasks = [EvalTask.from_dict(item) for item in raw]
    ids = [task.id for task in tasks]
    if len(ids) != len(set(ids)):
        raise ValueError("Task IDs must be unique")
    return tasks


def filter_tasks(
    tasks: list[EvalTask],
    *,
    task_ids: list[str] | None = None,
    difficulty: str | None = None,
    limit: int | None = None,
) -> list[EvalTask]:
    selected = tasks
    if task_ids:
        wanted = set(task_ids)
        selected = [task for task in selected if task.id in wanted]
    if difficulty:
        selected = [task for task in selected if task.difficulty == difficulty]
    if limit is not None:
        selected = selected[:limit]
    return selected
