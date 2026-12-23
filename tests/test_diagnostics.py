from agent_harness.diagnostics import ModelFailureDiagnostician
from agent_harness.failure_analysis import FailurePattern
from agent_harness.llm import ModelGateway, ModelProfile, ModelRegistry, ModelResponse


class DiagnosticProvider:
    def __init__(self):
        self.request = None

    def generate(self, request, *, model_id):
        self.request = request
        return ModelResponse(
            content="Possible cause: upstream timeout. Verify with a timeout regression test.",
            input_tokens=80,
            output_tokens=20,
            provider_request_id="diagnosis-1",
        )


def test_model_failure_diagnosis_is_advisory_and_uses_minimal_metadata():
    provider = DiagnosticProvider()
    registry = ModelRegistry()
    registry.register(
        ModelProfile(
            name="diagnostic", provider="mock", model_id="mock-v1",
            input_cost_per_million=1, output_cost_per_million=2,
        ),
        provider,
    )
    pattern = FailurePattern(
        workflow="research",
        error_type="TimeoutError",
        occurrence_count=3,
        task_ids=["task-a", "task-b", "task-c"],
    )

    result = ModelFailureDiagnostician(ModelGateway(registry)).diagnose(pattern)

    assert result.verified is False
    assert result.model_name == "diagnostic"
    assert "Possible cause" in result.analysis
    assert "TimeoutError" in provider.request.prompt
    assert "task-a" in provider.request.prompt
    assert "raw user input" not in provider.request.prompt
