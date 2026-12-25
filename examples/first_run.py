"""Run a cost-free, deterministic end-to-end harness demonstration.

No model provider, API key, network access, or paid service is used.
Pass --approve only after reviewing the printed evaluation and proposal.
"""

from __future__ import annotations

import argparse
import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from agent_harness.evaluation import EvaluationEngine
from agent_harness.failure_analysis import FailureAnalyzer
from agent_harness.harness import AgentHarness
from agent_harness.improvement_cycle import ImprovementCycle
from agent_harness.methods import MethodLibrary
from agent_harness.models import EvalCase, Task
from agent_harness.storage import SQLiteStore
from agent_harness.workflows import WorkflowRegistry


def fragile_record_parser(payload: dict[str, Any]) -> dict[str, str]:
    """The deliberately flawed v1 workflow: malformed records raise ValueError."""
    name, email = payload["record"].split("|")
    if not name.strip() or not email.strip():
        raise ValueError("Contact name and email are required.")
    return {"status": "ok", "name": name.strip(), "email": email.strip()}


def robust_record_parser(payload: dict[str, Any]) -> dict[str, str]:
    """Candidate v2 workflow: validate the separator and required fields."""
    record = str(payload.get("record", ""))
    name, separator, email = record.partition("|")
    if not separator or not name.strip() or not email.strip():
        return {"status": "invalid", "reason": "invalid_record"}
    return {"status": "ok", "name": name.strip(), "email": email.strip()}


def run_demo(data_dir: str | Path, *, approve: bool = False) -> dict[str, Any]:
    """Execute the full deterministic demonstration and persist its evidence."""
    root = Path(data_dir)
    root.mkdir(parents=True, exist_ok=True)
    store = SQLiteStore(root / "harness.sqlite3")
    registry = WorkflowRegistry()
    registry.register("record_parser", fragile_record_parser)
    harness = AgentHarness(registry, store)

    tasks = [
        Task(
            description="Parse a valid contact record",
            workflow="record_parser",
            input={"record": "Ada Lovelace|ada@example.test"},
        ),
        Task(
            description="Handle a record missing its separator",
            workflow="record_parser",
            input={"record": "missing-separator"},
        ),
        Task(
            description="Handle a record with an empty email",
            workflow="record_parser",
            input={"record": "Grace Hopper|"},
        ),
    ]
    executions = [harness.run(task) for task in tasks]
    cycle = ImprovementCycle(store, analyzer=FailureAnalyzer())
    proposals = cycle.scan_failures(minimum_occurrences=2)

    cases = [
        EvalCase(
            case_id="record-valid-001",
            name="valid contact is parsed",
            input={"record": "Ada Lovelace|ada@example.test"},
            expected_contains="Ada Lovelace",
        ),
        EvalCase(
            case_id="record-invalid-001",
            name="malformed contact is handled safely",
            input={"record": "missing-separator"},
            expected_contains="invalid_record",
        ),
        EvalCase(
            case_id="record-empty-field-001",
            name="empty required field is handled safely",
            input={"record": "Grace Hopper|"},
            expected_contains="invalid_record",
        ),
    ]
    evaluator = EvaluationEngine()
    baseline = evaluator.run_suite(
        cases, fragile_record_parser, suite_name="record-parser", suite_version="1"
    )
    candidate = evaluator.run_suite(
        cases, robust_record_parser, suite_name="record-parser", suite_version="2"
    )
    regression = evaluator.compare_to_baseline(
        baseline, candidate, minimum_pass_rate=1.0
    )
    store.save_evaluation_report(baseline, created_at=datetime.now(UTC).isoformat())
    store.save_evaluation_report(candidate, created_at=datetime.now(UTC).isoformat())

    proposal_status = "not_created"
    proposal_id: str | None = None
    method_path: str | None = None
    if proposals:
        proposal = proposals[0]
        proposal_id = proposal.proposal_id
        waiting = cycle.review_proposal(proposal_id, regression)
        proposal_status = waiting.status
        if approve and waiting.status == "awaiting_human_approval":
            decision = cycle.review_proposal(
                proposal_id,
                regression,
                approved_by="demo-operator",
                reason="Explicit approval after reviewing the deterministic regression report.",
            )
            proposal_status = decision.status
            if decision.approved:
                saved = MethodLibrary(root / "methods").save(
                    "Robust contact record parsing",
                    (
                        "Read the record as text. Split once on the first '|'. "
                        "Reject a missing separator or blank name/email. Return a structured "
                        "invalid_record result instead of raising an exception."
                    ),
                    metadata={
                        "source_proposal_id": proposal_id,
                        "evaluation_suite": "record-parser",
                        "evaluation_version": "2",
                        "candidate_pass_rate": regression.candidate_pass_rate,
                        "reviewed_by": "demo-operator",
                    },
                )
                method_path = str(saved)

    summary = {
        "data_directory": str(root),
        "executions": [
            {"description": task.description, "status": result.status, "error": result.error}
            for task, result in zip(tasks, executions, strict=True)
        ],
        "failure_patterns_found": len(proposals),
        "proposal_id": proposal_id,
        "baseline_pass_rate": baseline.pass_rate,
        "candidate_pass_rate": candidate.pass_rate,
        "regression_gate_approved": regression.approved,
        "proposal_status": proposal_status,
        "method_saved": method_path is not None,
        "method_path": method_path,
        "model_calls": 0,
        "estimated_model_cost_usd": 0.0,
    }
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--data-dir",
        type=Path,
        help="Where to persist this run (default: a timestamped directory under data/first-run).",
    )
    parser.add_argument(
        "--approve",
        action="store_true",
        help="Explicitly approve the candidate after its regression gate passes.",
    )
    args = parser.parse_args()
    data_dir = args.data_dir or (
        Path("data/first-run") / datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    )
    print(json.dumps(run_demo(data_dir, approve=args.approve), indent=2))


if __name__ == "__main__":
    main()
