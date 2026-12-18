import pytest

from agent_harness.evaluation import EvaluationEngine
from agent_harness.models import EvalCase


def test_suite_reports_case_level_and_aggregate_results():
    engine = EvaluationEngine()
    cases = [
        EvalCase(name="contains expected text", input={"value": "hello"}, expected_contains="hello"),
        EvalCase(name="missing expected text", input={"value": "bye"}, expected_contains="hello"),
    ]

    report = engine.run_suite(
        cases,
        lambda data: data["value"],
        suite_name="core",
        suite_version="1",
    )

    assert report.suite_name == "core"
    assert report.suite_version == "1"
    assert (report.total, report.passed, report.failed) == (2, 1, 1)
    assert report.pass_rate == 0.5
    assert report.results[1].case_name == "missing expected text"


def test_duplicate_case_ids_are_rejected():
    engine = EvaluationEngine()
    case = EvalCase(name="same", input={}, case_id="fixed-id")

    with pytest.raises(ValueError, match="unique"):
        engine.run_suite([case, case], lambda _: "ok")


def test_regression_gate_rejects_a_previously_passing_case():
    engine = EvaluationEngine()
    cases = [
        EvalCase(name="must remain", input={"value": "good"}, expected_contains="good", case_id="1"),
        EvalCase(name="already failing", input={"value": "bad"}, expected_contains="good", case_id="2"),
    ]
    baseline = engine.run_suite(cases, lambda data: data["value"], suite_name="core")
    candidate = engine.run_suite(
        cases,
        lambda data: "broken" if data["value"] == "good" else "still broken",
        suite_name="core",
    )

    decision = engine.compare_to_baseline(baseline, candidate, minimum_pass_rate=0.0)

    assert decision.approved is False
    assert decision.regressions == ["must remain"]
    assert decision.baseline_pass_rate == 0.5
    assert decision.candidate_pass_rate == 0.0


def test_regression_gate_requires_same_case_ids_and_valid_threshold():
    engine = EvaluationEngine()
    baseline = engine.run_suite(
        [EvalCase(name="a", input={}, case_id="a")], lambda _: "ok"
    )
    different = engine.run_suite(
        [EvalCase(name="b", input={}, case_id="b")], lambda _: "ok"
    )

    with pytest.raises(ValueError, match="same case IDs"):
        engine.compare_to_baseline(baseline, different)
    with pytest.raises(ValueError, match="between 0 and 1"):
        engine.compare_to_baseline(baseline, baseline, minimum_pass_rate=1.1)


def test_empty_suite_has_zero_pass_rate_and_cannot_pass_default_gate():
    engine = EvaluationEngine()
    report = engine.run_suite([], lambda _: "ok")

    assert report.pass_rate == 0.0
    assert not engine.compare_to_baseline(report, report).approved


def test_regression_gate_rejects_changed_case_definition_with_same_id():
    engine = EvaluationEngine()
    baseline_case = EvalCase(
        name="must contain greeting",
        input={"value": "hello"},
        expected_contains="hello",
        case_id="stable-case",
    )
    changed_case = EvalCase(
        name="must contain greeting",
        input={"value": "hello"},
        expected_contains="h",
        case_id="stable-case",
    )
    baseline = engine.run_suite([baseline_case], lambda data: data["value"], suite_name="core")
    candidate = engine.run_suite([changed_case], lambda data: data["value"], suite_name="core")

    with pytest.raises(ValueError, match="definition changed"):
        engine.compare_to_baseline(baseline, candidate)
