from agent_harness.failure_analysis import FailureAnalyzer
from agent_harness.models import Task, TaskResult
from agent_harness.storage import SQLiteStore


def test_failure_analyzer_groups_by_workflow_and_exception_type():
    executions = [
        {"status": "failed", "workflow": "research", "error": "TimeoutError: slow", "task_id": "1"},
        {"status": "failed", "workflow": "research", "error": "TimeoutError: slower", "task_id": "2"},
        {"status": "failed", "workflow": "writing", "error": "ValueError: missing", "task_id": "3"},
        {"status": "succeeded", "workflow": "research", "error": None, "task_id": "4"},
    ]

    patterns = FailureAnalyzer.analyze(executions)

    assert patterns[0].workflow == "research"
    assert patterns[0].error_type == "TimeoutError"
    assert patterns[0].occurrence_count == 2
    assert patterns[0].task_ids == ["1", "2"]


def test_failure_analysis_creates_persisted_proposals_for_repeated_patterns(tmp_path):
    store = SQLiteStore(tmp_path / "history.sqlite3")
    for task_id in ("one", "two"):
        task = Task(description="Research", workflow="research", task_id=task_id)
        result = TaskResult(
            task_id=task_id,
            status="failed",
            error="TimeoutError: request timed out",
        )
        store.save_execution(task, result)

    proposals = FailureAnalyzer().propose_from_history(store)

    assert len(proposals) == 1
    assert proposals[0].status == "proposed"
    assert proposals[0].evidence == ["one", "two"]
    assert FailureAnalyzer().propose_from_history(store) == []
    assert len(store.list_improvement_proposals()) == 1
    stored = store.list_improvement_proposals()
    assert len(stored) == 1
    assert stored[0]["status"] == "proposed"


def test_failure_analysis_does_not_propose_for_single_failure(tmp_path):
    store = SQLiteStore(tmp_path / "history.sqlite3")
    task = Task(description="One failure", workflow="research", task_id="one")
    store.save_execution(
        task,
        TaskResult(task_id="one", status="failed", error="ValueError: invalid"),
    )

    assert FailureAnalyzer().propose_from_history(store) == []
