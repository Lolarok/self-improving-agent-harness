"""Execution runtime for registered agents."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from typing import Any

from .agents import AgentContext, AgentRegistry
from .llm import ModelGateway, ModelRun
from .models import Task, TaskResult
from .storage import SQLiteStore
from .tools import ToolCallResult, ToolRegistry


def _now() -> str:
    return datetime.now(UTC).isoformat()


@dataclass(slots=True)
class AgentRunResult:
    """Auditable outcome of a specialist agent execution."""

    task_id: str
    agent_name: str
    status: str
    output: Any = None
    error: str | None = None
    tool_calls: list[ToolCallResult] = field(default_factory=list)
    model_calls: list[ModelRun] = field(default_factory=list)
    started_at: str = field(default_factory=_now)
    finished_at: str = field(default_factory=_now)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class AgentRuntime:
    """Runs registered agents with explicit tools and optional SQLite history."""

    def __init__(
        self,
        agents: AgentRegistry,
        tools: ToolRegistry | None = None,
        store: SQLiteStore | None = None,
        model_gateway: ModelGateway | None = None,
    ) -> None:
        self.agents = agents
        self.tools = tools or ToolRegistry()
        self.store = store
        self.model_gateway = model_gateway

    def run(self, agent_name: str, task: Task) -> AgentRunResult:
        started_at = _now()
        context = AgentContext(
            task=task,
            tools=self.tools,
            tool_calls=[],
            model_gateway=self.model_gateway,
            model_calls=[],
        )
        try:
            agent = self.agents.get(agent_name)
            output = agent.run(context)
            status = "succeeded"
            error = None
        except Exception as exc:  # noqa: BLE001 - agent failures are returned as results.
            output = None
            status = "failed"
            error = f"{type(exc).__name__}: {exc}"

        result = AgentRunResult(
            task_id=task.task_id,
            agent_name=agent_name,
            status=status,
            output=output,
            error=error,
            tool_calls=context.tool_calls,
            model_calls=context.model_calls or [],
            started_at=started_at,
            finished_at=_now(),
        )
        if self.store is not None:
            self.store.save_execution(
                task,
                TaskResult(
                    task_id=result.task_id,
                    status=result.status,
                    output=result.output,
                    error=result.error,
                    started_at=result.started_at,
                    finished_at=result.finished_at,
                    metadata={
                        "agent_name": result.agent_name,
                        "tool_calls": [asdict(call) for call in result.tool_calls],
                        "model_calls": [call.to_dict() for call in result.model_calls],
                    },
                ),
            )
        return result
