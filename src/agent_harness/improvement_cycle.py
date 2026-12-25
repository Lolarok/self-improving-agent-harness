"""Orchestrated, auditable lifecycle for controlled improvement proposals."""

from __future__ import annotations

import json
from typing import Any

from .diagnostics import FailureDiagnosis, ModelFailureDiagnostician
from .evaluation import RegressionReport
from .failure_analysis import FailureAnalyzer, FailurePattern
from .improvement import ImprovementEngine, ImprovementProposal, PromotionDecision
from .models import utc_now
from .storage import SQLiteStore


class ImprovementCycle:
    """Connect failure discovery to review while keeping promotion human-controlled."""

    def __init__(
        self,
        store: SQLiteStore,
        *,
        analyzer: FailureAnalyzer | None = None,
        engine: ImprovementEngine | None = None,
    ) -> None:
        self.store = store
        self.analyzer = analyzer or FailureAnalyzer()
        self.engine = engine or ImprovementEngine()

    def scan_failures(
        self, *, limit: int = 100, minimum_occurrences: int = 2
    ) -> list[ImprovementProposal]:
        """Analyze recent execution history and persist deduplicated proposals."""
        return self.analyzer.propose_from_history(
            self.store, limit=limit, minimum_occurrences=minimum_occurrences
        )

    def diagnose_failure_pattern(
        self,
        pattern: FailurePattern,
        diagnostician: ModelFailureDiagnostician,
        *,
        model_name: str | None = None,
        required_tier: int = 1,
    ) -> FailureDiagnosis:
        """Persist an unverified model diagnosis as a candidate observation.

        Only the compact failure signature is sent to the model. The resulting
        analysis is stored as untrusted evidence and never changes a proposal's
        status or bypasses the regression and human-approval gates.
        """
        diagnosis = diagnostician.diagnose(
            pattern, model_name=model_name, required_tier=required_tier
        )
        self.store.save_observation(
            category="failure_diagnosis",
            content=diagnosis.analysis,
            created_at=utc_now(),
            confidence=0.25,
            metadata={
                "verified": False,
                "diagnosis": diagnosis.to_dict(),
                "task_ids": pattern.task_ids[:20],
            },
        )
        return diagnosis

    def review_failure_diagnosis(
        self,
        observation_id: int,
        *,
        reviewed_by: str,
        decision: str,
        reason: str,
    ) -> dict[str, Any]:
        """Accept or reject a candidate diagnosis through an auditable human decision.

        The model-generated diagnosis remains unverified as model output. The
        separate observation status records the human review decision.
        """
        if not reviewed_by.strip():
            raise ValueError("reviewed_by cannot be blank.")
        if decision not in {"verified", "rejected"}:
            raise ValueError("decision must be verified or rejected.")
        if not reason.strip():
            raise ValueError("A review reason is required.")

        self.store.review_observation(
            observation_id,
            status=decision,
            actor=reviewed_by,
            reason=reason,
            created_at=utc_now(),
        )
        observation = self.store.get_observation(observation_id)
        if observation is None:
            raise ValueError(f"Unknown observation: {observation_id}")
        return observation

    def review_proposal(
        self,
        proposal_id: str,
        regression_report: RegressionReport,
        *,
        approved_by: str | None = None,
        reason: str | None = None,
    ) -> PromotionDecision:
        """Record an evaluation decision; a named human is required for approval."""
        record = self.store.get_improvement_proposal(proposal_id)
        if record is None:
            raise ValueError(f"Unknown improvement proposal: {proposal_id}")

        payload: dict[str, Any] = json.loads(record["proposal_json"])
        proposal = ImprovementProposal(**payload)
        if proposal.status not in {"proposed", "awaiting_human_approval"}:
            raise ValueError(f"Proposal is not reviewable in status: {proposal.status}")

        if approved_by is not None and not approved_by.strip():
            raise ValueError("approved_by cannot be blank.")

        decision = self.engine.decide_promotion(
            proposal,
            regression_report,
            human_approved=approved_by is not None,
        )
        decision_reason = reason.strip() if reason and reason.strip() else decision.reason
        actor = approved_by.strip() if approved_by and approved_by.strip() else "system"
        self.store.record_proposal_decision(
            proposal,
            reason=decision_reason,
            created_at=utc_now(),
            actor=actor,
        )
        return decision
