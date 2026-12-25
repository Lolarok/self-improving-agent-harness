import json

from agent_harness.diagnostics import ModelFailureDiagnostician
from agent_harness.evaluation import RegressionReport
from agent_harness.failure_analysis import FailureAnalyzer, FailurePattern
from agent_harness.improvement_cycle import ImprovementCycle
from agent_harness.llm import ModelGateway, ModelProfile, ModelRegistry, ModelResponse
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


class CycleDiagnosticProvider:
    def generate(self, request, *, model_id):
        return ModelResponse(
            content="Hypothesis: intermittent upstream timeout. Add a timeout regression test.",
            input_tokens=100,
            output_tokens=25,
            provider_request_id="cycle-diagnosis-1",
        )


def test_cycle_persists_model_diagnosis_as_unverified_observation(tmp_path):
    store = SQLiteStore(tmp_path / "diagnosis-cycle.sqlite3")
    registry = ModelRegistry()
    registry.register(
        ModelProfile(
            name="diagnostic",
            provider="mock",
            model_id="mock-v1",
            input_cost_per_million=1,
            output_cost_per_million=2,
        ),
        CycleDiagnosticProvider(),
    )
    diagnostician = ModelFailureDiagnostician(
        ModelGateway(registry, usage_store=store)
    )
    cycle = ImprovementCycle(store)
    pattern = FailurePattern(
        workflow="research",
        error_type="TimeoutError",
        occurrence_count=3,
        task_ids=["task-a", "task-b", "task-c"],
    )

    diagnosis = cycle.diagnose_failure_pattern(pattern, diagnostician)

    observations = store.list_observations(category="failure_diagnosis")
    assert len(observations) == 1
    observation = observations[0]
    metadata = json.loads(observation["metadata_json"])
    assert observation["content"] == diagnosis.analysis
    assert observation["confidence"] == 0.25
    assert metadata["verified"] is False
    assert metadata["diagnosis"]["estimated_cost_usd"] == diagnosis.estimated_cost_usd
    assert metadata["task_ids"] == ["task-a", "task-b", "task-c"]
    assert store.get_model_usage_total() == diagnosis.estimated_cost_usd
    assert store.list_improvement_proposals() == []


class MustNotRunProvider:
    def generate(self, request, *, model_id):
        raise AssertionError("A blocked over-budget request must not reach the provider.")


def test_cycle_does_not_persist_diagnosis_when_budget_blocks_model_call(tmp_path):
    store = SQLiteStore(tmp_path / "blocked-diagnosis.sqlite3")
    registry = ModelRegistry()
    registry.register(
        ModelProfile(
            name="paid-model",
            provider="mock",
            model_id="mock-v1",
            input_cost_per_million=1,
            output_cost_per_million=2,
        ),
        MustNotRunProvider(),
    )
    gateway = ModelGateway(
        registry,
        usage_store=store,
        max_cost_per_call_usd=0,
    )
    cycle = ImprovementCycle(store)
    pattern = FailurePattern(
        workflow="research",
        error_type="TimeoutError",
        occurrence_count=2,
        task_ids=["task-a", "task-b"],
    )

    try:
        cycle.diagnose_failure_pattern(
            pattern, ModelFailureDiagnostician(gateway)
        )
    except ValueError as exc:
        assert "max_cost_per_call_usd" in str(exc)
    else:
        raise AssertionError("An over-budget diagnostic request must be blocked.")

    assert store.list_observations(category="failure_diagnosis") == []
    assert store.get_model_usage_total() == 0


def test_cycle_requires_human_review_before_accepting_failure_diagnosis(tmp_path):
    store = SQLiteStore(tmp_path / "review-diagnosis.sqlite3")
    registry = ModelRegistry()
    registry.register(
        ModelProfile(
            name="diagnostic",
            provider="mock",
            model_id="mock-v1",
            input_cost_per_million=1,
            output_cost_per_million=2,
        ),
        CycleDiagnosticProvider(),
    )
    cycle = ImprovementCycle(store)
    diagnosis = cycle.diagnose_failure_pattern(
        FailurePattern(
            workflow="research",
            error_type="TimeoutError",
            occurrence_count=2,
            task_ids=["task-a", "task-b"],
        ),
        ModelFailureDiagnostician(ModelGateway(registry, usage_store=store)),
    )
    observation = store.list_observations(category="failure_diagnosis")[0]
    observation_id = observation["observation_id"]
    assert observation["status"] == "candidate"

    try:
        cycle.review_failure_diagnosis(
            observation_id, reviewed_by=" ", decision="verified", reason="Looks sound"
        )
    except ValueError as exc:
        assert "reviewed_by" in str(exc)
    else:
        raise AssertionError("A named human reviewer must be required.")

    reviewed = cycle.review_failure_diagnosis(
        observation_id,
        reviewed_by="reliability-reviewer",
        decision="verified",
        reason="Confirmed against the workflow's incident history.",
    )
    assert reviewed["status"] == "verified"
    # The original model output remains marked unverified; human review is separate.
    import json
    assert json.loads(reviewed["metadata_json"])["verified"] is False
    events = store.list_observation_events(observation_id)
    assert len(events) == 1
    assert events[0]["status"] == "verified"
    assert events[0]["actor"] == "reliability-reviewer"
    assert events[0]["reason"].startswith("Confirmed")

    try:
        cycle.review_failure_diagnosis(
            observation_id,
            reviewed_by="another-reviewer",
            decision="rejected",
            reason="Changed mind",
        )
    except ValueError as exc:
        assert "not reviewable" in str(exc)
    else:
        raise AssertionError("A reviewed diagnosis must not be reviewed twice.")
    assert diagnosis.verified is False


def test_cycle_can_reject_failure_diagnosis_with_audit_event(tmp_path):
    store = SQLiteStore(tmp_path / "reject-diagnosis.sqlite3")
    observation_id = store.save_observation(
        category="failure_diagnosis",
        content="Unverified model analysis.",
        created_at="2026-12-25T00:00:00+00:00",
        confidence=0.25,
        metadata={"verified": False},
    )
    cycle = ImprovementCycle(store)

    reviewed = cycle.review_failure_diagnosis(
        observation_id,
        reviewed_by="reviewer",
        decision="rejected",
        reason="The suggested cause is unsupported by evidence.",
    )

    assert reviewed["status"] == "rejected"
    event = store.list_observation_events(observation_id)[0]
    assert event["actor"] == "reviewer"
    assert event["status"] == "rejected"
