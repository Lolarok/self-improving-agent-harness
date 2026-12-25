"""SQLite persistence for task history, evaluations, and candidate observations."""

from __future__ import annotations

import json
import sqlite3
from contextlib import closing
from pathlib import Path
from typing import Any

from .models import Task, TaskResult


class SQLiteStore:
    """Small local store; creates its schema automatically on first use."""

    def __init__(self, database_path: str | Path = "data/harness.sqlite3") -> None:
        self.database_path = Path(database_path)
        self.database_path.parent.mkdir(parents=True, exist_ok=True)
        self._initialize()

    def _connect(self) -> sqlite3.Connection:
        connection = sqlite3.connect(self.database_path)
        connection.row_factory = sqlite3.Row
        connection.execute("PRAGMA foreign_keys = ON")
        return connection

    def _initialize(self) -> None:
        with closing(self._connect()) as connection, connection:
            connection.executescript(
                """
                CREATE TABLE IF NOT EXISTS executions (
                    task_id TEXT PRIMARY KEY,
                    description TEXT NOT NULL,
                    workflow TEXT NOT NULL,
                    input_json TEXT NOT NULL,
                    status TEXT NOT NULL,
                    output_json TEXT,
                    error TEXT,
                    started_at TEXT NOT NULL,
                    finished_at TEXT NOT NULL,
                    metadata_json TEXT NOT NULL
                );

                CREATE INDEX IF NOT EXISTS idx_executions_finished_at
                ON executions(finished_at);

                CREATE TABLE IF NOT EXISTS observations (
                    observation_id INTEGER PRIMARY KEY AUTOINCREMENT,
                    category TEXT NOT NULL,
                    content TEXT NOT NULL,
                    source_task_id TEXT,
                    confidence REAL NOT NULL DEFAULT 0.5,
                    created_at TEXT NOT NULL,
                    metadata_json TEXT NOT NULL,
                    FOREIGN KEY(source_task_id) REFERENCES executions(task_id)
                );

                CREATE INDEX IF NOT EXISTS idx_observations_category
                ON observations(category);

                CREATE TABLE IF NOT EXISTS observation_events (
                    event_id INTEGER PRIMARY KEY AUTOINCREMENT,
                    observation_id INTEGER NOT NULL,
                    status TEXT NOT NULL,
                    actor TEXT NOT NULL,
                    reason TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    FOREIGN KEY(observation_id) REFERENCES observations(observation_id)
                );

                CREATE INDEX IF NOT EXISTS idx_observation_events_observation
                ON observation_events(observation_id);

                CREATE TABLE IF NOT EXISTS model_usage (
                    usage_id INTEGER PRIMARY KEY AUTOINCREMENT,
                    created_at TEXT NOT NULL,
                    provider TEXT NOT NULL,
                    model_name TEXT NOT NULL,
                    provider_request_id TEXT,
                    input_tokens INTEGER NOT NULL,
                    output_tokens INTEGER NOT NULL,
                    estimated_cost_usd REAL NOT NULL,
                    metadata_json TEXT NOT NULL
                );

                CREATE INDEX IF NOT EXISTS idx_model_usage_created_at
                ON model_usage(created_at);

                CREATE TABLE IF NOT EXISTS evaluation_runs (
                    run_id INTEGER PRIMARY KEY AUTOINCREMENT,
                    suite_name TEXT NOT NULL,
                    suite_version TEXT NOT NULL,
                    total INTEGER NOT NULL,
                    passed INTEGER NOT NULL,
                    failed INTEGER NOT NULL,
                    pass_rate REAL NOT NULL,
                    created_at TEXT NOT NULL,
                    report_json TEXT NOT NULL
                );

                CREATE INDEX IF NOT EXISTS idx_evaluation_runs_created_at
                ON evaluation_runs(created_at);

                CREATE TABLE IF NOT EXISTS improvement_proposals (
                    proposal_id TEXT PRIMARY KEY,
                    title TEXT NOT NULL,
                    status TEXT NOT NULL,
                    risk TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL,
                    proposal_json TEXT NOT NULL
                );

                CREATE INDEX IF NOT EXISTS idx_improvement_proposals_status
                ON improvement_proposals(status);

                CREATE TABLE IF NOT EXISTS proposal_events (
                    event_id INTEGER PRIMARY KEY AUTOINCREMENT,
                    proposal_id TEXT NOT NULL,
                    status TEXT NOT NULL,
                    reason TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    FOREIGN KEY(proposal_id) REFERENCES improvement_proposals(proposal_id)
                );
                """
            )
            columns = {
                row["name"]
                for row in connection.execute("PRAGMA table_info(proposal_events)")
            }
            if "actor" not in columns:
                connection.execute(
                    "ALTER TABLE proposal_events ADD COLUMN actor TEXT NOT NULL DEFAULT 'system'"
                )
            observation_columns = {
                row["name"]
                for row in connection.execute("PRAGMA table_info(observations)")
            }
            if "status" not in observation_columns:
                connection.execute(
                    "ALTER TABLE observations ADD COLUMN status TEXT NOT NULL DEFAULT 'candidate'"
                )

    def save_execution(self, task: Task, result: TaskResult) -> None:
        """Persist a task and its outcome. Re-saving a task updates its record."""
        with self._connect() as connection:
            connection.execute(
                """
                INSERT INTO executions (
                    task_id, description, workflow, input_json, status,
                    output_json, error, started_at, finished_at, metadata_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(task_id) DO UPDATE SET
                    description=excluded.description,
                    workflow=excluded.workflow,
                    input_json=excluded.input_json,
                    status=excluded.status,
                    output_json=excluded.output_json,
                    error=excluded.error,
                    started_at=excluded.started_at,
                    finished_at=excluded.finished_at,
                    metadata_json=excluded.metadata_json
                """,
                (
                    task.task_id,
                    task.description,
                    task.workflow,
                    json.dumps(task.input, ensure_ascii=False, default=str),
                    result.status,
                    json.dumps(result.output, ensure_ascii=False, default=str),
                    result.error,
                    result.started_at,
                    result.finished_at,
                    json.dumps(result.metadata, ensure_ascii=False, default=str),
                ),
            )

    def list_executions(self, *, limit: int = 50) -> list[dict[str, Any]]:
        """Return most recent executions first."""
        if limit < 1:
            raise ValueError("limit must be at least 1")
        with self._connect() as connection:
            rows = connection.execute(
                "SELECT * FROM executions ORDER BY finished_at DESC LIMIT ?",
                (limit,),
            ).fetchall()
        return [dict(row) for row in rows]

    def save_model_usage(self, run: Any, *, created_at: str | None = None) -> int:
        """Persist normalized model usage and its estimated cost."""
        from datetime import UTC, datetime

        timestamp = created_at or datetime.now(UTC).isoformat()
        response = run.response
        metadata = dict(response.metadata)
        with self._connect() as connection:
            cursor = connection.execute(
                """
                INSERT INTO model_usage (
                    created_at, provider, model_name, provider_request_id,
                    input_tokens, output_tokens, estimated_cost_usd, metadata_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    timestamp, run.provider, run.model_name,
                    response.provider_request_id, response.input_tokens,
                    response.output_tokens, run.estimated_cost_usd,
                    json.dumps(metadata, ensure_ascii=False, default=str),
                ),
            )
            return int(cursor.lastrowid)

    def get_model_usage_total(self) -> float:
        """Return the sum of all persisted model-call cost estimates in USD."""
        with self._connect() as connection:
            row = connection.execute(
                "SELECT COALESCE(SUM(estimated_cost_usd), 0) AS total FROM model_usage"
            ).fetchone()
        return float(row["total"])

    def list_model_usage(self, *, limit: int = 100) -> list[dict[str, Any]]:
        """Return recent model calls with token counts and estimated costs."""
        if limit < 1:
            raise ValueError("limit must be at least 1")
        with self._connect() as connection:
            rows = connection.execute(
                "SELECT * FROM model_usage ORDER BY usage_id DESC LIMIT ?", (limit,)
            ).fetchall()
        return [dict(row) for row in rows]

    def save_evaluation_report(self, report: Any, *, created_at: str) -> int:
        """Persist an aggregate evaluation report and its individual case results."""
        payload = report.to_dict()
        with self._connect() as connection:
            cursor = connection.execute(
                """
                INSERT INTO evaluation_runs (
                    suite_name, suite_version, total, passed, failed,
                    pass_rate, created_at, report_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    payload["suite_name"],
                    payload["suite_version"],
                    payload["total"],
                    payload["passed"],
                    payload["failed"],
                    payload["pass_rate"],
                    created_at,
                    json.dumps(payload, ensure_ascii=False, default=str),
                ),
            )
            return int(cursor.lastrowid)

    def list_evaluation_runs(self, *, limit: int = 50) -> list[dict[str, Any]]:
        """Return recent evaluation runs, including their full case-level report."""
        if limit < 1:
            raise ValueError("limit must be at least 1")
        with self._connect() as connection:
            rows = connection.execute(
                "SELECT * FROM evaluation_runs ORDER BY run_id DESC LIMIT ?",
                (limit,),
            ).fetchall()
        return [dict(row) for row in rows]

    def save_improvement_proposal(self, proposal: Any) -> None:
        """Create a proposal once; subsequent changes must go through the decision log."""
        payload = proposal.to_dict()
        if payload["status"] != "proposed":
            raise ValueError("A new proposal must have proposed status.")
        with self._connect() as connection:
            connection.execute(
                """
                INSERT INTO improvement_proposals (
                    proposal_id, title, status, risk, created_at, updated_at, proposal_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    payload["proposal_id"], payload["title"], payload["status"],
                    payload["risk"], payload["created_at"], payload["created_at"],
                    json.dumps(payload, ensure_ascii=False, default=str),
                ),
            )

    def has_improvement_proposal(self, title: str) -> bool:
        """Return whether a proposal with this exact title already exists."""
        with self._connect() as connection:
            row = connection.execute(
                "SELECT 1 FROM improvement_proposals WHERE title = ? LIMIT 1",
                (title,),
            ).fetchone()
        return row is not None

    def record_proposal_decision(
        self, proposal: Any, *, reason: str, created_at: str, actor: str = "system"
    ) -> None:
        """Persist a valid state transition and append an immutable audit event."""
        payload = proposal.to_dict()
        transitions = {
            "proposed": {"awaiting_human_approval", "rejected"},
            "awaiting_human_approval": {"approved", "rejected"},
        }
        with self._connect() as connection:
            row = connection.execute(
                "SELECT status FROM improvement_proposals WHERE proposal_id = ?",
                (payload["proposal_id"],),
            ).fetchone()
            if row is None:
                raise ValueError("Proposal must be saved before recording a decision.")
            current_status = row["status"]
            if payload["status"] not in transitions.get(current_status, set()):
                raise ValueError(
                    f"Invalid proposal status transition: {current_status} -> {payload['status']}."
                )
            connection.execute(
                """
                UPDATE improvement_proposals
                SET status = ?, updated_at = ?, proposal_json = ?
                WHERE proposal_id = ?
                """,
                (
                    payload["status"], created_at,
                    json.dumps(payload, ensure_ascii=False, default=str),
                    payload["proposal_id"],
                ),
            )
            connection.execute(
                """
                INSERT INTO proposal_events (proposal_id, status, reason, created_at, actor)
                VALUES (?, ?, ?, ?, ?)
                """,
                (payload["proposal_id"], payload["status"], reason, created_at, actor),
            )

    def get_improvement_proposal(self, proposal_id: str) -> dict[str, Any] | None:
        """Return one proposal with its structured payload."""
        with self._connect() as connection:
            row = connection.execute(
                "SELECT * FROM improvement_proposals WHERE proposal_id = ?",
                (proposal_id,),
            ).fetchone()
        return dict(row) if row is not None else None

    def list_improvement_proposals(
        self, *, status: str | None = None, limit: int = 50
    ) -> list[dict[str, Any]]:
        """Return persisted proposals, optionally filtered by their current status."""
        if limit < 1:
            raise ValueError("limit must be at least 1")
        query = "SELECT * FROM improvement_proposals"
        parameters: list[Any] = []
        if status is not None:
            query += " WHERE status = ?"
            parameters.append(status)
        query += " ORDER BY updated_at DESC LIMIT ?"
        parameters.append(limit)
        with self._connect() as connection:
            rows = connection.execute(query, parameters).fetchall()
        return [dict(row) for row in rows]

    def list_proposal_events(self, proposal_id: str) -> list[dict[str, Any]]:
        """Return the append-only decision history for one proposal."""
        with self._connect() as connection:
            rows = connection.execute(
                """
                SELECT * FROM proposal_events
                WHERE proposal_id = ? ORDER BY event_id ASC
                """,
                (proposal_id,),
            ).fetchall()
        return [dict(row) for row in rows]

    def save_observation(
        self,
        *,
        category: str,
        content: str,
        created_at: str,
        source_task_id: str | None = None,
        confidence: float = 0.5,
        metadata: dict[str, Any] | None = None,
    ) -> int:
        """Store a candidate lesson. Saving does not imply the lesson is trusted."""
        if not category.strip():
            raise ValueError("Observation category cannot be empty.")
        if not content.strip():
            raise ValueError("Observation content cannot be empty.")
        if not 0.0 <= confidence <= 1.0:
            raise ValueError("confidence must be between 0 and 1")

        with self._connect() as connection:
            cursor = connection.execute(
                """
                INSERT INTO observations (
                    category, content, source_task_id, confidence, created_at, metadata_json
                ) VALUES (?, ?, ?, ?, ?, ?)
                """,
                (
                    category.strip(),
                    content.strip(),
                    source_task_id,
                    confidence,
                    created_at,
                    json.dumps(metadata or {}, ensure_ascii=False, default=str),
                ),
            )
            return int(cursor.lastrowid)

    def get_observation(self, observation_id: int) -> dict[str, Any] | None:
        """Return one observation by its database identifier."""
        with self._connect() as connection:
            row = connection.execute(
                "SELECT * FROM observations WHERE observation_id = ?",
                (observation_id,),
            ).fetchone()
        return dict(row) if row is not None else None

    def review_observation(
        self,
        observation_id: int,
        *,
        status: str,
        actor: str,
        reason: str,
        created_at: str,
    ) -> None:
        """Record a one-way human review decision for a candidate observation."""
        if status not in {"verified", "rejected"}:
            raise ValueError("Observation review status must be verified or rejected.")
        if not actor.strip():
            raise ValueError("Observation reviewer cannot be blank.")
        if not reason.strip():
            raise ValueError("Observation review reason cannot be blank.")

        with self._connect() as connection:
            row = connection.execute(
                "SELECT category, status FROM observations WHERE observation_id = ?",
                (observation_id,),
            ).fetchone()
            if row is None:
                raise ValueError(f"Unknown observation: {observation_id}")
            if row["category"] != "failure_diagnosis":
                raise ValueError("Only failure diagnosis observations can be reviewed here.")
            if row["status"] != "candidate":
                raise ValueError(
                    f"Observation is not reviewable in status: {row['status']}."
                )
            connection.execute(
                "UPDATE observations SET status = ? WHERE observation_id = ?",
                (status, observation_id),
            )
            connection.execute(
                """
                INSERT INTO observation_events (
                    observation_id, status, actor, reason, created_at
                ) VALUES (?, ?, ?, ?, ?)
                """,
                (observation_id, status, actor.strip(), reason.strip(), created_at),
            )

    def list_observation_events(self, observation_id: int) -> list[dict[str, Any]]:
        """Return the append-only review history for an observation."""
        with self._connect() as connection:
            rows = connection.execute(
                """
                SELECT * FROM observation_events
                WHERE observation_id = ? ORDER BY event_id ASC
                """,
                (observation_id,),
            ).fetchall()
        return [dict(row) for row in rows]

    def list_observations(
        self, *, category: str | None = None, limit: int = 100
    ) -> list[dict[str, Any]]:
        """Return stored observations, optionally filtered by category."""
        if limit < 1:
            raise ValueError("limit must be at least 1")
        query = "SELECT * FROM observations"
        parameters: list[Any] = []
        if category is not None:
            query += " WHERE category = ?"
            parameters.append(category)
        query += " ORDER BY observation_id DESC LIMIT ?"
        parameters.append(limit)

        with self._connect() as connection:
            rows = connection.execute(query, parameters).fetchall()
        return [dict(row) for row in rows]
