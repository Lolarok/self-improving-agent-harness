"""Registration and lookup for independent task workflows."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

Workflow = Callable[[dict[str, Any]], Any]


class WorkflowRegistry:
    """Maps stable workflow names to callable implementations."""

    def __init__(self) -> None:
        self._workflows: dict[str, Workflow] = {}

    def register(self, name: str, workflow: Workflow, *, replace: bool = False) -> None:
        normalized = name.strip()
        if not normalized:
            raise ValueError("Workflow name cannot be empty.")
        if normalized in self._workflows and not replace:
            raise ValueError(f"Workflow {normalized!r} is already registered.")
        self._workflows[normalized] = workflow

    def get(self, name: str) -> Workflow:
        try:
            return self._workflows[name]
        except KeyError as exc:
            available = ", ".join(sorted(self._workflows)) or "none"
            raise KeyError(
                f"Unknown workflow {name!r}. Registered workflows: {available}."
            ) from exc

    def names(self) -> list[str]:
        return sorted(self._workflows)
