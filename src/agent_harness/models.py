"""Small, provider-independent data contracts for the harness."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from typing import Any
from uuid import uuid4


def utc_now() -> str:
    """Return an ISO-8601 UTC timestamp."""
    return datetime.now(UTC).isoformat()


@dataclass(slots=True)
class Task:
    """A unit of work submitted to the harness."""

    description: str
    workflow: str = "default"
    input: dict[str, Any] = field(default_factory=dict)
    task_id: str = field(default_factory=lambda: str(uuid4()))
    created_at: str = field(default_factory=utc_now)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(slots=True)
class TaskResult:
    """The recorded outcome of one task execution."""

    task_id: str
    status: str
    output: Any = None
    error: str | None = None
    started_at: str = field(default_factory=utc_now)
    finished_at: str = field(default_factory=utc_now)
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(slots=True)
class EvalCase:
    """A repeatable check used to evaluate a workflow."""

    name: str
    input: dict[str, Any]
    expected_contains: str | None = None
    case_id: str = field(default_factory=lambda: str(uuid4()))
    tags: list[str] = field(default_factory=list)


@dataclass(slots=True)
class EvalResult:
    """Outcome of running one evaluation case."""

    case_id: str
    case_name: str
    passed: bool
    reason: str
    actual_output: str = ""
    evaluated_at: str = field(default_factory=utc_now)
    case_fingerprint: str = ""
