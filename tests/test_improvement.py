import pytest

from agent_harness.evaluation import RegressionReport
from agent_harness.improvement import ImprovementEngine


def passing_gate():
    return RegressionReport(
        approved=True,
        baseline_pass_rate=1.0,
        candidate_pass_rate=1.0,
        regressions=[],
        minimum_pass_rate=1.0,
    )


def test_proposal_is_only_a_suggestion_until_human_approval():
    engine = ImprovementEngine()
    proposal = engine.create_proposal(
        title="Improve input validation",
        rationale="A failed task showed missing validation.",
        proposed_change="Validate required fields before execution.",
        evidence=["task-123"],
    )

    decision = engine.decide_promotion(proposal, passing_gate())

    assert decision.approved is False
    assert decision.status == "awaiting_human_approval"
    assert proposal.status == "awaiting_human_approval"


def test_promotion_requires_both_passing_evaluation_and_human_approval():
    engine = ImprovementEngine()
    proposal = engine.create_proposal(
        title="Safer parsing",
        rationale="A regression was found.",
        proposed_change="Add a parser guard.",
    )
    failed_gate = RegressionReport(
        approved=False,
        baseline_pass_rate=1.0,
        candidate_pass_rate=0.5,
        regressions=["baseline-case"],
        minimum_pass_rate=1.0,
    )

    blocked = engine.decide_promotion(
        proposal, failed_gate, human_approved=True
    )

    assert blocked.approved is False
    assert blocked.status == "rejected"

    another = engine.create_proposal(
        title="Safer parsing",
        rationale="A regression was found.",
        proposed_change="Add a parser guard.",
    )
    allowed = engine.decide_promotion(
        another, passing_gate(), human_approved=True
    )

    assert allowed.approved is True
    assert allowed.status == "approved"


def test_invalid_proposals_are_rejected():
    engine = ImprovementEngine()
    with pytest.raises(ValueError):
        engine.create_proposal(
            title=" ", rationale="Reason", proposed_change="Change"
        )
    with pytest.raises(ValueError, match="risk"):
        engine.create_proposal(
            title="Title",
            rationale="Reason",
            proposed_change="Change",
            risk="unknown",
        )
