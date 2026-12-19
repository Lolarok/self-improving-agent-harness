"""Provider-independent agent contracts and registration."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, Protocol

from .llm import ModelGateway, ModelRequest, ModelRun
from .models import Task
from .tools import ToolCallResult, ToolRegistry

AgentHandler = Callable[["AgentContext"], Any]


@dataclass(slots=True)
class AgentContext:
    """Task context and the controlled tool access granted to one agent."""

    task: Task
    tools: ToolRegistry
    tool_calls: list[ToolCallResult]
    model_gateway: ModelGateway | None = None
    model_calls: list[ModelRun] | None = None

    def call_model(
        self,
        request: ModelRequest,
        *,
        required_tier: int = 1,
        model_name: str | None = None,
    ) -> ModelRun:
        """Generate text through the configured model gateway."""
        if self.model_gateway is None:
            raise RuntimeError("No model gateway is configured for this agent.")
        result = self.model_gateway.generate(
            request, required_tier=required_tier, model_name=model_name
        )
        if self.model_calls is not None:
            self.model_calls.append(result)
        return result

    def call_tool(self, name: str, payload: dict[str, Any]) -> ToolCallResult:
        """Call a registered tool and retain its result in this agent run."""
        result = self.tools.execute(name, payload)
        self.tool_calls.append(result)
        return result


class Agent(Protocol):
    """Structural interface implemented by a specialist agent."""

    name: str

    def run(self, context: AgentContext) -> Any:
        """Execute the assigned task and return its output."""


@dataclass(frozen=True, slots=True)
class FunctionalAgent:
    """Small adapter for defining an agent with a plain Python function."""

    name: str
    handler: AgentHandler

    def run(self, context: AgentContext) -> Any:
        return self.handler(context)


class AgentRegistry:
    """Maps stable agent names to specialist implementations."""

    def __init__(self) -> None:
        self._agents: dict[str, Agent] = {}

    def register(self, agent: Agent, *, replace: bool = False) -> None:
        normalized = agent.name.strip()
        if not normalized:
            raise ValueError("Agent name cannot be empty.")
        if normalized in self._agents and not replace:
            raise ValueError(f"Agent {normalized!r} is already registered.")
        self._agents[normalized] = agent

    def get(self, name: str) -> Agent:
        try:
            return self._agents[name]
        except KeyError as exc:
            available = ", ".join(sorted(self._agents)) or "none"
            raise KeyError(
                f"Unknown agent {name!r}. Registered agents: {available}."
            ) from exc

    def names(self) -> list[str]:
        return sorted(self._agents)
