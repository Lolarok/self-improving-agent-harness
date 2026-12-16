from agent_harness.harness import AgentHarness
from agent_harness.models import Task
from agent_harness.workflows import WorkflowRegistry


def test_harness_runs_registered_workflow():
    registry = WorkflowRegistry()
    registry.register("echo", lambda payload: {"received": payload["message"]})
    task = Task(description="Echo a message", workflow="echo", input={"message": "hello"})

    result = AgentHarness(registry).run(task)

    assert result.status == "succeeded"
    assert result.output == {"received": "hello"}
    assert result.task_id == task.task_id
    assert result.error is None


def test_harness_records_unknown_workflow_as_failure():
    task = Task(description="No workflow registered", workflow="missing")

    result = AgentHarness().run(task)

    assert result.status == "failed"
    assert "Unknown workflow" in result.error


def test_registry_prevents_accidental_overwrite():
    registry = WorkflowRegistry()
    registry.register("sample", lambda _: "first")

    try:
        registry.register("sample", lambda _: "second")
    except ValueError:
        pass
    else:
        raise AssertionError("Expected duplicate registration to fail.")

    registry.register("sample", lambda _: "second", replace=True)
    assert registry.get("sample")({}) == "second"
