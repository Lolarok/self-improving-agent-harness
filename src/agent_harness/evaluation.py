"""Deterministic evaluation and regression-gate primitives."""

from __future__ import annotations

from collections.abc import Callable, Iterable
import hashlib
import json
from dataclasses import asdict, dataclass
from typing import Any

from .models import EvalCase, EvalResult


@dataclass(slots=True)
class EvaluationReport:
    """Aggregate result for one named, versioned evaluation suite."""

    suite_name: str
    suite_version: str
    results: list[EvalResult]

    @property
    def total(self) -> int:
        return len(self.results)

    @property
    def passed(self) -> int:
        return sum(result.passed for result in self.results)

    @property
    def failed(self) -> int:
        return self.total - self.passed

    @property
    def pass_rate(self) -> float:
        return self.passed / self.total if self.total else 0.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "suite_name": self.suite_name,
            "suite_version": self.suite_version,
            "total": self.total,
            "passed": self.passed,
            "failed": self.failed,
            "pass_rate": self.pass_rate,
            "results": [asdict(result) for result in self.results],
        }


@dataclass(slots=True)
class RegressionReport:
    """Decision from comparing candidate results with a fixed baseline."""

    approved: bool
    baseline_pass_rate: float
    candidate_pass_rate: float
    regressions: list[str]
    minimum_pass_rate: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class EvaluationEngine:
    @staticmethod
    def _case_fingerprint(case: EvalCase) -> str:
        """Hash the immutable evaluation definition, not its execution result."""
        definition = {
            "name": case.name,
            "input": case.input,
            "expected_contains": case.expected_contains,
            "tags": case.tags,
        }
        canonical = json.dumps(
            definition, sort_keys=True, separators=(",", ":"), default=str
        )
        return hashlib.sha256(canonical.encode("utf-8")).hexdigest()

    """Runs evaluation cases and blocks candidates that regress on baseline cases."""

    def run_case(
        self,
        case: EvalCase,
        workflow: Callable[[dict[str, Any]], Any],
    ) -> EvalResult:
        fingerprint = self._case_fingerprint(case)
        try:
            output = workflow(case.input)
            rendered = str(output)
        except Exception as exc:  # noqa: BLE001 - record workflow failures as evaluation results.
            return EvalResult(
                case_id=case.case_id,
                case_name=case.name,
                passed=False,
                reason=f"Workflow raised {type(exc).__name__}: {exc}",
                case_fingerprint=fingerprint,
            )

        if case.expected_contains is not None and case.expected_contains not in rendered:
            return EvalResult(
                case_id=case.case_id,
                case_name=case.name,
                passed=False,
                reason=f"Expected output to contain: {case.expected_contains!r}",
                actual_output=rendered,
            case_fingerprint=fingerprint,
                case_fingerprint=fingerprint,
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
        *,
        suite_name: str = "default",
        suite_version: str = "1",
    ) -> EvaluationReport:
        """Run a suite. Case IDs must be unique within the suite."""
        case_list = list(cases)
        ids = [case.case_id for case in case_list]
        if len(ids) != len(set(ids)):
            raise ValueError("Evaluation case IDs must be unique within a suite.")
        return EvaluationReport(
            suite_name=suite_name,
            suite_version=suite_version,
            results=[self.run_case(case, workflow) for case in case_list],
        )

    def compare_to_baseline(
        self,
        baseline: EvaluationReport,
        candidate: EvaluationReport,
        *,
        minimum_pass_rate: float = 1.0,
    ) -> RegressionReport:
        """Reject regressions on baseline cases, even if aggregate score improves."""
        if not 0.0 <= minimum_pass_rate <= 1.0:
            raise ValueError("minimum_pass_rate must be between 0 and 1.")
        if baseline.suite_name != candidate.suite_name:
            raise ValueError("Baseline and candidate must use the same suite name.")
        baseline_results = {item.case_id: item for item in baseline.results}
        candidate_results = {item.case_id: item for item in candidate.results}
        if baseline_results.keys() != candidate_results.keys():
            raise ValueError("Baseline and candidate must contain exactly the same case IDs.")

        for case_id, baseline_item in baseline_results.items():
            candidate_item = candidate_results[case_id]
            if not baseline_item.case_fingerprint or not candidate_item.case_fingerprint:
                raise ValueError("Baseline and candidate must include case fingerprints.")
            if baseline_item.case_fingerprint != candidate_item.case_fingerprint:
                raise ValueError(
                    f"Evaluation case definition changed for case ID: {case_id}."
                )

        regressions = [
            baseline_results[case_id].case_name
            for case_id in baseline_results
            if baseline_results[case_id].passed and not candidate_results[case_id].passed
        ]
        candidate_rate = candidate.pass_rate
        approved = not regressions and candidate_rate >= minimum_pass_rate
        return RegressionReport(
            approved=approved,
            baseline_pass_rate=baseline.pass_rate,
            candidate_pass_rate=candidate_rate,
            regressions=regressions,
            minimum_pass_rate=minimum_pass_rate,
        )

    @staticmethod
    def pass_rate(results: Iterable[EvalResult] | EvaluationReport) -> float:
        if isinstance(results, EvaluationReport):
            return results.pass_rate
        results = list(results)
        if not results:
            return 0.0
        return sum(result.passed for result in results) / len(results)
