from examples.first_run import run_demo


def test_first_run_demo_executes_and_stops_at_human_approval(tmp_path):
    result = run_demo(tmp_path / "review-required")

    assert [item["status"] for item in result["executions"]] == [
        "succeeded",
        "failed",
        "failed",
    ]
    assert result["failure_patterns_found"] == 1
    assert result["baseline_pass_rate"] == 1 / 3
    assert result["candidate_pass_rate"] == 1.0
    assert result["regression_gate_approved"] is True
    assert result["proposal_status"] == "awaiting_human_approval"
    assert result["method_saved"] is False
    assert result["model_calls"] == 0
    assert result["estimated_model_cost_usd"] == 0.0


def test_first_run_demo_saves_method_only_after_explicit_approval(tmp_path):
    result = run_demo(tmp_path / "approved", approve=True)

    assert result["proposal_status"] == "approved"
    assert result["method_saved"] is True
    assert result["method_path"].endswith("robust-contact-record-parsing.v1.json")
