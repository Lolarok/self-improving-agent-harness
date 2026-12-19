"""Explicitly registered tools available to agents."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import Any

ToolHandler = Callable[[dict[str, Any]], Any]


def _now() -> str:
    return datetime.now(UTC).isoformat()


@dataclass(slots=True)
class ToolCallResult:
    """Outcome of one tool invocation."""

    tool_name: str
    status: str
    output: Any = None
    error: str | None = None
    started_at: str = field(default_factory=_now)
    finished_at: str = field(default_factory=_now)


@dataclass(frozen=True, slots=True)
class ToolDefinition:
    """A named tool with a human-readable description and callable handler."""

    name: str
    description: str
    handler: ToolHandler


class ToolRegistry:
    """Allowlist of tools that agents are explicitly permitted to invoke."""

    def __init__(self) -> None:
        self._tools: dict[str, ToolDefinition] = {}

    def register(
        self,
        name: str,
        handler: ToolHandler,
        *,
        description: str = "",
        replace: bool = False,
    ) -> None:
        normalized = name.strip()
        if not normalized:
            raise ValueError("Tool name cannot be empty.")
        if normalized in self._tools and not replace:
            raise ValueError(f"Tool {normalized!r} is already registered.")
        self._tools[normalized] = ToolDefinition(
            name=normalized,
            description=description.strip(),
            handler=handler,
        )

    def get(self, name: str) -> ToolDefinition:
        try:
            return self._tools[name]
        except KeyError as exc:
            available = ", ".join(sorted(self._tools)) or "none"
            raise KeyError(
                f"Unknown tool {name!r}. Registered tools: {available}."
            ) from exc

    def names(self) -> list[str]:
        return sorted(self._tools)

    def describe(self) -> list[dict[str, str]]:
        """Return tool names and descriptions without exposing handler objects."""
        return [
            {"name": tool.name, "description": tool.description}
            for tool in (self._tools[name] for name in self.names())
        ]

    def execute(self, name: str, payload: dict[str, Any]) -> ToolCallResult:
        """Execute one allowlisted tool and capture errors as structured results."""
        tool = self.get(name)
        started_at = _now()
        try:
            output = tool.handler(payload)
            return ToolCallResult(
                tool_name=name,
                status="succeeded",
                output=output,
                started_at=started_at,
                finished_at=_now(),
            )
        except Exception as exc:  # noqa: BLE001 - tool errors are returned to the agent.
            return ToolCallResult(
                tool_name=name,
                status="failed",
                error=f"{type(exc).__name__}: {exc}",
                started_at=started_at,
                finished_at=_now(),
            )
