import json

from agent_harness.evaluation import EvaluationEngine
from agent_harness.models import EvalCase
from agent_harness.storage import SQLiteStore


def test_evaluation_report_is_persisted_with_case_details(tmp_path):
    store = SQLiteStore(tmp_path / "harness.sqlite3")
    report = EvaluationEngine().run_suite(
        [EvalCase(name="echo", input={"message": "hello"}, expected_contains="hello")],
        lambda data: data["message"],
        suite_name="core-regression",
        suite_version="1.0",
    )

    run_id = store.save_evaluation_report(report, created_at="2026-12-17T00:00:00+00:00")
    saved = store.list_evaluation_runs()

    assert run_id == saved[0]["run_id"]
    assert saved[0]["suite_name"] == "core-regression"
    assert saved[0]["pass_rate"] == 1.0
    assert json.loads(saved[0]["report_json"])["results"][0]["case_name"] == "echo"
