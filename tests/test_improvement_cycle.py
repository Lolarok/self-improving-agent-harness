from agent_harness.evaluation import RegressionReport
from agent_harness.failure_analysis import FailureAnalyzer
from agent_harness.improvement_cycle import ImprovementCycle
from agent_harness.models import Task, TaskResult
from agent_harness.storage import SQLiteStore


def gate(approved=True):
    return RegressionReport(
        approved=approved,
        baseline_pass_rate=1.0,
        candidate_pass_rate=1.0 if approved else 0.5,
        regressions=[] if approved else ["case-1"],
        minimum_pass_rate=1.0,
    )


def test_cycle_scans_failures_then_requires_named_human_approval(tmp_path):
    store = SQLiteStore(tmp_path / "cycle.sqlite3")
    for task_id in ("task-a", "task-b"):
        task = Task(description="Research", workflow="research", task_id=task_id)
        store.save_execution(
            task,
            TaskResult(
                task_id=task_id,
                status="failed",
                error="TimeoutError: upstream timeout",
            ),
        )

    cycle = ImprovementCycle(store, analyzer=FailureAnalyzer())
    proposals = cycle.scan_failures()
    assert len(proposals) == 1
    proposal = proposals[0]

    waiting = cycle.review_proposal(proposal.proposal_id, gate())
    assert waiting.status == "awaiting_human_approval"
    assert waiting.approved is False

    approved = cycle.review_proposal(
        proposal.proposal_id, gate(), approved_by="human-reviewer"
    )
    assert approved.status == "approved"
    assert approved.approved is True

    events = store.list_proposal_events(proposal.proposal_id)
    assert [event["status"] for event in events] == [
        "awaiting_human_approval",
        "approved",
    ]
    assert [event["actor"] for event in events] == [
        "system",
        "human-reviewer",
    ]


def test_cycle_rejects_failed_regression_gate_and_unknown_proposal(tmp_path):
    store = SQLiteStore(tmp_path / "cycle.sqlite3")
    cycle = ImprovementCycle(store)

    try:
        cycle.review_proposal("missing", gate())
    except ValueError as exc:
        assert "Unknown improvement proposal" in str(exc)
    else:
        raise AssertionError("Unknown proposals must not be reviewable")

    from agent_harness.improvement import ImprovementEngine

    proposal = ImprovementEngine().create_proposal(
        title="Fix flaky workflow",
        rationale="Repeated failures.",
        proposed_change="Add a deterministic retry policy.",
    )
    store.save_improvement_proposal(proposal)

    decision = cycle.review_proposal(
        proposal.proposal_id, gate(approved=False), approved_by="reviewer"
    )
    assert decision.status == "rejected"
    assert decision.approved is False
    event = store.list_proposal_events(proposal.proposal_id)[0]
    assert event["actor"] == "reviewer"
