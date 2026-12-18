"""Deterministic analysis of recurring execution failures."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import asdict, dataclass
from typing import Any

from .improvement import ImprovementEngine, ImprovementProposal
from .storage import SQLiteStore


@dataclass(slots=True)
class FailurePattern:
    """A recurring failure signature grouped by workflow and exception type."""

    workflow: str
    error_type: str
    occurrence_count: int
    task_ids: list[str]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class FailureAnalyzer:
    """Find repeated failure signatures and create reviewable, non-executable proposals."""

    @staticmethod
    def analyze(executions: list[dict[str, Any]]) -> list[FailurePattern]:
        groups: dict[tuple[str, str], list[str]] = defaultdict(list)
        for execution in executions:
            if execution.get("status") != "failed":
                continue
            error = str(execution.get("error") or "UnknownError")
            error_type = error.split(":", maxsplit=1)[0].strip() or "UnknownError"
            workflow = str(execution.get("workflow") or "unknown")
            task_id = str(execution.get("task_id") or "")
            groups[(workflow, error_type)].append(task_id)

        patterns = [
            FailurePattern(
                workflow=workflow,
                error_type=error_type,
                occurrence_count=len(task_ids),
                task_ids=sorted(task_ids),
            )
            for (workflow, error_type), task_ids in groups.items()
        ]
        return sorted(
            patterns,
            key=lambda pattern: (-pattern.occurrence_count, pattern.workflow, pattern.error_type),
        )

    def propose_from_history(
        self,
        store: SQLiteStore,
        *,
        limit: int = 100,
        minimum_occurrences: int = 2,
    ) -> list[ImprovementProposal]:
        """Create and persist proposals for repeated patterns; never promotes them."""
        if minimum_occurrences < 1:
            raise ValueError("minimum_occurrences must be at least 1")
        executions = store.list_executions(limit=limit)
        patterns = self.analyze(executions)
        engine = ImprovementEngine()
        proposals: list[ImprovementProposal] = []
        for pattern in patterns:
            if pattern.occurrence_count < minimum_occurrences:
                continue
            title = f"Investigate recurring {pattern.error_type} in {pattern.workflow}"
            if store.has_improvement_proposal(title):
                continue
            proposal = engine.create_proposal(
                title=title,
                rationale=(
                    f"The workflow '{pattern.workflow}' recorded "
                    f"{pattern.occurrence_count} failures of type {pattern.error_type}."
                ),
                proposed_change=(
                    "Review the workflow's failure path, validate its inputs, and add a "
                    "regression case before changing production behavior."
                ),
                evidence=pattern.task_ids,
                risk="medium",
            )
            store.save_improvement_proposal(proposal)
            proposals.append(proposal)
        return proposals
