"""Controlled improvement proposals with an explicit human promotion gate."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, ClassVar
from uuid import uuid4

from .evaluation import RegressionReport
from .models import utc_now


@dataclass(slots=True)
class ImprovementProposal:
    """A suggested change; creating it never changes a live workflow."""

    title: str
    rationale: str
    proposed_change: str
    evidence: list[str] = field(default_factory=list)
    risk: str = "medium"
    proposal_id: str = field(default_factory=lambda: str(uuid4()))
    status: str = "proposed"
    created_at: str = field(default_factory=utc_now)
    decision_reason: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(slots=True)
class PromotionDecision:
    """Auditable outcome of the proposal promotion gate."""

    proposal_id: str
    approved: bool
    status: str
    reason: str


class ImprovementEngine:
    """Creates reviewable suggestions and never promotes without human approval."""

    ALLOWED_RISKS: ClassVar[set[str]] = {"low", "medium", "high"}

    def create_proposal(
        self,
        *,
        title: str,
        rationale: str,
        proposed_change: str,
        evidence: list[str] | None = None,
        risk: str = "medium",
    ) -> ImprovementProposal:
        values = (title, rationale, proposed_change)
        if any(not value.strip() for value in values):
            raise ValueError("Title, rationale, and proposed change cannot be empty.")
        if risk not in self.ALLOWED_RISKS:
            raise ValueError("risk must be low, medium, or high")
        return ImprovementProposal(
            title=title.strip(),
            rationale=rationale.strip(),
            proposed_change=proposed_change.strip(),
            evidence=list(evidence or []),
            risk=risk,
        )

    def decide_promotion(
        self,
        proposal: ImprovementProposal,
        regression_report: RegressionReport,
        *,
        human_approved: bool = False,
    ) -> PromotionDecision:
        """Approve only when tests pass and a human explicitly authorizes promotion."""
        if not regression_report.approved:
            reason = "Regression gate failed; proposal cannot be promoted."
            proposal.status = "rejected"
        elif not human_approved:
            reason = "Evaluation passed, but explicit human approval is still required."
            proposal.status = "awaiting_human_approval"
        else:
            reason = "Evaluation passed and explicit human approval was provided."
            proposal.status = "approved"
        proposal.decision_reason = reason
        return PromotionDecision(
            proposal_id=proposal.proposal_id,
            approved=proposal.status == "approved",
            status=proposal.status,
            reason=reason,
        )
