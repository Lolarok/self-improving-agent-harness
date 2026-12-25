import sqlite3

import pytest

from agent_harness.evaluation import RegressionReport
from agent_harness.improvement import ImprovementEngine
from agent_harness.llm import ModelResponse, ModelRun
from agent_harness.models import Task, TaskResult, utc_now
from agent_harness.storage import SQLiteStore


def test_execution_history_is_persisted(tmp_path):
    store = SQLiteStore(tmp_path / "history.sqlite3")
    task = Task(description="Persist this", workflow="example", input={"value": 7})
    result = TaskResult(
        task_id=task.task_id,
        status="succeeded",
        output={"answer": 42},
    )

    store.save_execution(task, result)
    history = store.list_executions()

    assert len(history) == 1
    assert history[0]["task_id"] == task.task_id
    assert history[0]["status"] == "succeeded"
    assert '"value": 7' in history[0]["input_json"]


def test_execution_with_same_id_is_updated_not_duplicated(tmp_path):
    store = SQLiteStore(tmp_path / "history.sqlite3")
    task = Task(description="Update record")
    first = TaskResult(task_id=task.task_id, status="failed", error="temporary")
    second = TaskResult(task_id=task.task_id, status="succeeded", output="recovered")

    store.save_execution(task, first)
    store.save_execution(task, second)

    history = store.list_executions()
    assert len(history) == 1
    assert history[0]["status"] == "succeeded"


def test_observations_are_stored_as_untrusted_candidates(tmp_path):
    store = SQLiteStore(tmp_path / "history.sqlite3")
    observation_id = store.save_observation(
        category="lesson",
        content="Validate the input before processing.",
        created_at=utc_now(),
        confidence=0.7,
        metadata={"origin": "manual"},
    )

    observations = store.list_observations(category="lesson")

    assert observations[0]["observation_id"] == observation_id
    assert observations[0]["confidence"] == 0.7
    assert observations[0]["content"].startswith("Validate")


def test_observation_rejects_invalid_confidence(tmp_path):
    store = SQLiteStore(tmp_path / "history.sqlite3")
    with pytest.raises(ValueError):
        store.save_observation(
            category="lesson",
            content="Invalid confidence",
            created_at=utc_now(),
            confidence=1.5,
        )


def test_limit_must_be_positive(tmp_path):
    store = SQLiteStore(tmp_path / "history.sqlite3")
    with pytest.raises(ValueError):
        store.list_executions(limit=0)


def test_improvement_proposal_and_decision_history_are_persisted(tmp_path):
    store = SQLiteStore(tmp_path / "history.sqlite3")
    proposal = ImprovementEngine().create_proposal(
        title="Add validation",
        rationale="A task failed on missing input.",
        proposed_change="Validate required fields.",
        evidence=["task-1"],
        risk="low",
    )
    store.save_improvement_proposal(proposal)

    pending = store.list_improvement_proposals(status="proposed")
    assert len(pending) == 1
    assert pending[0]["proposal_id"] == proposal.proposal_id

    gate = RegressionReport(
        approved=True,
        baseline_pass_rate=1.0,
        candidate_pass_rate=1.0,
        regressions=[],
        minimum_pass_rate=1.0,
    )
    decision = ImprovementEngine().decide_promotion(proposal, gate)
    store.record_proposal_decision(
        proposal, reason=decision.reason, created_at=utc_now()
    )

    events = store.list_proposal_events(proposal.proposal_id)
    assert len(events) == 1
    assert events[0]["status"] == "awaiting_human_approval"
    assert store.list_improvement_proposals()[0]["status"] == "awaiting_human_approval"


def test_proposal_store_rejects_invalid_status(tmp_path):
    store = SQLiteStore(tmp_path / "history.sqlite3")
    proposal = ImprovementEngine().create_proposal(
        title="Add validation",
        rationale="Reason",
        proposed_change="Change",
    )
    proposal.status = "deployed"
    with pytest.raises(ValueError, match="status"):
        store.save_improvement_proposal(proposal)



def test_proposal_decisions_enforce_state_transitions_and_are_audited(tmp_path):
    from agent_harness.evaluation import RegressionReport

    store = SQLiteStore(tmp_path / "history.sqlite3")
    engine = ImprovementEngine()
    proposal = engine.create_proposal(
        title="Guard transitions",
        rationale="Keep approval auditable.",
        proposed_change="Enforce legal state changes.",
    )
    store.save_improvement_proposal(proposal)
    gate = RegressionReport(
        approved=True,
        baseline_pass_rate=1.0,
        candidate_pass_rate=1.0,
        regressions=[],
        minimum_pass_rate=1.0,
    )

    pending = engine.decide_promotion(proposal, gate)
    store.record_proposal_decision(proposal, reason=pending.reason, created_at=utc_now())
    approved = engine.decide_promotion(proposal, gate, human_approved=True)
    store.record_proposal_decision(proposal, reason=approved.reason, created_at=utc_now())

    assert [event["status"] for event in store.list_proposal_events(proposal.proposal_id)] == [
        "awaiting_human_approval", "approved"
    ]
    with pytest.raises(ValueError, match="Invalid proposal status transition"):
        store.record_proposal_decision(
            proposal, reason="Attempt to replay approval", created_at=utc_now()
        )


def test_observation_foreign_key_rejects_unknown_source_task(tmp_path):
    store = SQLiteStore(tmp_path / "history.sqlite3")

    with pytest.raises(sqlite3.IntegrityError):
        store.save_observation(
            category="lesson",
            content="This must reference a real execution.",
            created_at=utc_now(),
            source_task_id="missing-task",
        )


def test_model_usage_is_persisted_and_totalled(tmp_path):
    store = SQLiteStore(tmp_path / "usage.sqlite3")
    run = ModelRun(
        model_name="economy",
        provider="mock",
        response=ModelResponse(
            content="ok", input_tokens=120, output_tokens=30,
            provider_request_id="request-1", metadata={"region": "test"},
        ),
        estimated_cost_usd=0.00012,
    )

    usage_id = store.save_model_usage(run, created_at=utc_now())
    rows = store.list_model_usage()

    assert rows[0]["usage_id"] == usage_id
    assert rows[0]["provider"] == "mock"
    assert rows[0]["model_name"] == "economy"
    assert rows[0]["input_tokens"] == 120
    assert rows[0]["output_tokens"] == 30
    assert rows[0]["provider_request_id"] == "request-1"
    assert store.get_model_usage_total() == pytest.approx(0.00012)


def test_model_usage_limit_must_be_positive(tmp_path):
    store = SQLiteStore(tmp_path / "usage.sqlite3")
    with pytest.raises(ValueError, match="at least 1"):
        store.list_model_usage(limit=0)


def test_existing_database_migrates_observation_review_schema(tmp_path):
    database = tmp_path / "legacy.sqlite3"
    with sqlite3.connect(database) as connection:
        connection.executescript(
            """
            CREATE TABLE observations (
                observation_id INTEGER PRIMARY KEY AUTOINCREMENT,
                category TEXT NOT NULL,
                content TEXT NOT NULL,
                source_task_id TEXT,
                confidence REAL NOT NULL DEFAULT 0.5,
                created_at TEXT NOT NULL,
                metadata_json TEXT NOT NULL
            );
            CREATE TABLE proposal_events (
                event_id INTEGER PRIMARY KEY AUTOINCREMENT,
                proposal_id TEXT NOT NULL,
                status TEXT NOT NULL,
                reason TEXT NOT NULL,
                created_at TEXT NOT NULL
            );
            INSERT INTO observations (
                category, content, confidence, created_at, metadata_json
            ) VALUES (
                'failure_diagnosis', 'Legacy candidate', 0.25,
                '2026-12-25T00:00:00+00:00', '{}'
            );
            """
        )

    store = SQLiteStore(database)
    observation = store.get_observation(1)

    assert observation is not None
    assert observation["status"] == "candidate"
    with sqlite3.connect(database) as connection:
        columns = {row[1] for row in connection.execute(
            "PRAGMA table_info(proposal_events)"
        )}
    assert "actor" in columns
    store.review_observation(
        1,
        status="verified",
        actor="migration-reviewer",
        reason="Reviewed after schema migration.",
        created_at=utc_now(),
    )
    assert store.get_observation(1)["status"] == "verified"
