from __future__ import annotations

from collections import Counter

import pytest

from app.agent.tools import TOOL_NAMES
from app.evals.tasks import EvalTask, filter_tasks, load_tasks


def test_exam_has_thirty_tasks_ten_per_difficulty() -> None:
    tasks = load_tasks()
    counts = Counter(task.difficulty for task in tasks)

    assert len(tasks) == 30
    assert counts == {"easy": 10, "medium": 10, "hard": 10}
    assert len({task.id for task in tasks}) == 30
    assert len({task.question for task in tasks}) == 30


def test_every_task_is_well_formed() -> None:
    for task in load_tasks():
        assert task.expected_answer
        assert 1 <= task.max_steps <= 6
        assert task.expected_tools
        assert set(task.expected_tools) <= TOOL_NAMES


def test_filter_tasks_by_difficulty_ids_and_limit() -> None:
    tasks = load_tasks()

    assert len(filter_tasks(tasks, difficulty="hard")) == 10
    assert [task.id for task in filter_tasks(tasks, task_ids=["easy_02", "easy_01"])] == [
        "easy_01",
        "easy_02",
    ]
    assert len(filter_tasks(tasks, limit=3)) == 3


def test_task_validation_rejects_bad_data() -> None:
    with pytest.raises(ValueError):
        EvalTask.from_dict(
            {
                "id": "bad",
                "question": "q",
                "difficulty": "impossible",
                "expected_answer": "a",
                "expected_tools": ["calculator"],
                "max_steps": 3,
            }
        )
    with pytest.raises(ValueError):
        EvalTask.from_dict(
            {
                "id": "bad",
                "question": "q",
                "difficulty": "easy",
                "expected_answer": "a",
                "expected_tools": ["calculator"],
                "max_steps": 7,
            }
        )
