from agent_harness.evaluation import EvaluationEngine
from agent_harness.models import EvalCase


def test_case_passes_when_expected_text_is_present():
    case = EvalCase(name="greeting", input={"name": "Ada"}, expected_contains="Ada")
    result = EvaluationEngine().run_case(
        case,
        lambda data: f"Hello, {data['name']}!",
    )

    assert result.passed is True
    assert result.reason == "All configured checks passed."


def test_case_fails_when_expected_text_is_missing():
    case = EvalCase(name="missing text", input={}, expected_contains="required")
    result = EvaluationEngine().run_case(case, lambda _: "not present")

    assert result.passed is False
    assert "required" in result.reason


def test_case_records_workflow_exceptions():
    case = EvalCase(name="raises", input={})

    def broken_workflow(_):
        raise RuntimeError("intentional test failure")

    result = EvaluationEngine().run_case(case, broken_workflow)

    assert result.passed is False
    assert "intentional test failure" in result.reason


def test_pass_rate_handles_empty_and_mixed_results():
    engine = EvaluationEngine()
    cases = [
        EvalCase(name="pass", input={}, expected_contains="ok"),
        EvalCase(name="fail", input={}, expected_contains="missing"),
    ]
    results = engine.run_suite(cases, lambda _: "ok")

    assert engine.pass_rate([]) == 0.0
    assert engine.pass_rate(results) == 0.5
