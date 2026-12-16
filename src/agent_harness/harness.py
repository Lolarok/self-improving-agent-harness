"""Minimal execution loop for the agent harness."""

from __future__ import annotations

from datetime import UTC, datetime

from .models import Task, TaskResult
from .storage import SQLiteStore
from .workflows import WorkflowRegistry


def _timestamp() -> str:
    return datetime.now(UTC).isoformat()


class AgentHarness:
    """Runs tasks through registered workflows and records their outcomes."""

    def __init__(
        self,
        workflows: WorkflowRegistry | None = None,
        store: SQLiteStore | None = None,
    ) -> None:
        self.workflows = workflows or WorkflowRegistry()
        self.store = store

    def run(self, task: Task) -> TaskResult:
        started_at = _timestamp()
        try:
            workflow = self.workflows.get(task.workflow)
            output = workflow(task.input)
            result = TaskResult(
                task_id=task.task_id,
                status="succeeded",
                output=output,
                started_at=started_at,
                finished_at=_timestamp(),
            )
        except Exception as exc:  # noqa: BLE001 - task failures must be recorded.
            result = TaskResult(
                task_id=task.task_id,
                status="failed",
                error=f"{type(exc).__name__}: {exc}",
                started_at=started_at,
                finished_at=_timestamp(),
            )

        if self.store is not None:
            self.store.save_execution(task, result)
        return result
