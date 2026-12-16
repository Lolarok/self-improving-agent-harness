from agent_harness.harness import AgentHarness
from agent_harness.models import Task
from agent_harness.storage import SQLiteStore
from agent_harness.workflows import WorkflowRegistry


def test_harness_persists_successful_execution(tmp_path):
    registry = WorkflowRegistry()
    registry.register("answer", lambda _: "42")
    store = SQLiteStore(tmp_path / "harness.sqlite3")
    harness = AgentHarness(registry, store)

    task = Task(description="Calculate answer", workflow="answer")
    result = harness.run(task)

    assert result.status == "succeeded"
    history = store.list_executions()
    assert len(history) == 1
    assert history[0]["task_id"] == task.task_id
    assert history[0]["output_json"] == '"42"'


def test_harness_persists_failed_execution(tmp_path):
    store = SQLiteStore(tmp_path / "harness.sqlite3")
    harness = AgentHarness(store=store)

    task = Task(description="Unknown workflow", workflow="missing")
    result = harness.run(task)

    assert result.status == "failed"
    assert len(store.list_executions()) == 1
    assert "Unknown workflow" in store.list_executions()[0]["error"]
