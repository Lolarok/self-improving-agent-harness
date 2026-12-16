"""Simple deterministic evaluation primitives; model-based judging comes later."""

from __future__ import annotations

from collections.abc import Callable, Iterable
from typing import Any

from .models import EvalCase, EvalResult


class EvaluationEngine:
    """Runs evaluation cases against a supplied workflow function."""

    def run_case(
        self,
        case: EvalCase,
        workflow: Callable[[dict[str, Any]], Any],
    ) -> EvalResult:
        try:
            output = workflow(case.input)
            rendered = str(output)
        except Exception as exc:  # noqa: BLE001 - record workflow failures as evaluation results.
            return EvalResult(
                case_id=case.case_id,
                case_name=case.name,
                passed=False,
                reason=f"Workflow raised {type(exc).__name__}: {exc}",
            )

        if case.expected_contains is not None and case.expected_contains not in rendered:
            return EvalResult(
                case_id=case.case_id,
                case_name=case.name,
                passed=False,
                reason=f"Expected output to contain: {case.expected_contains!r}",
                actual_output=rendered,
            )

        return EvalResult(
            case_id=case.case_id,
            case_name=case.name,
            passed=True,
            reason="All configured checks passed.",
            actual_output=rendered,
        )

    def run_suite(
        self,
        cases: Iterable[EvalCase],
        workflow: Callable[[dict[str, Any]], Any],
    ) -> list[EvalResult]:
        return [self.run_case(case, workflow) for case in cases]

    @staticmethod
    def pass_rate(results: Iterable[EvalResult]) -> float:
        results = list(results)
        if not results:
            return 0.0
        return sum(result.passed for result in results) / len(results)
