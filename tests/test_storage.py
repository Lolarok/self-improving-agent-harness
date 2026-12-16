import pytest

from agent_harness.models import Task, TaskResult, utc_now
from agent_harness.storage import SQLiteStore


def test_execution_history_is_persisted(tmp_path):
    store = SQLiteStore(tmp_path / "history.sqlite3")
    task = Task(description="Persist this", workflow="example", input={"value": 7})
    result = TaskResult(
        task_id=task.task_id,
        status="succeeded",
        output={"answer": 42},
    )

    store.save_execution(task, result)
    history = store.list_executions()

    assert len(history) == 1
    assert history[0]["task_id"] == task.task_id
    assert history[0]["status"] == "succeeded"
    assert '"value": 7' in history[0]["input_json"]


def test_execution_with_same_id_is_updated_not_duplicated(tmp_path):
    store = SQLiteStore(tmp_path / "history.sqlite3")
    task = Task(description="Update record")
    first = TaskResult(task_id=task.task_id, status="failed", error="temporary")
    second = TaskResult(task_id=task.task_id, status="succeeded", output="recovered")

    store.save_execution(task, first)
    store.save_execution(task, second)

    history = store.list_executions()
    assert len(history) == 1
    assert history[0]["status"] == "succeeded"


def test_observations_are_stored_as_untrusted_candidates(tmp_path):
    store = SQLiteStore(tmp_path / "history.sqlite3")
    observation_id = store.save_observation(
        category="lesson",
        content="Validate the input before processing.",
        created_at=utc_now(),
        confidence=0.7,
        metadata={"origin": "manual"},
    )

    observations = store.list_observations(category="lesson")

    assert observations[0]["observation_id"] == observation_id
    assert observations[0]["confidence"] == 0.7
    assert observations[0]["content"].startswith("Validate")


def test_observation_rejects_invalid_confidence(tmp_path):
    store = SQLiteStore(tmp_path / "history.sqlite3")
    with pytest.raises(ValueError):
        store.save_observation(
            category="lesson",
            content="Invalid confidence",
            created_at=utc_now(),
            confidence=1.5,
        )


def test_limit_must_be_positive(tmp_path):
    store = SQLiteStore(tmp_path / "history.sqlite3")
    with pytest.raises(ValueError):
        store.list_executions(limit=0)
