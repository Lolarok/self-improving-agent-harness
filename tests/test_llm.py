import pytest

from agent_harness.llm import (
    ModelGateway,
    ModelProfile,
    ModelRegistry,
    ModelRequest,
    ModelResponse,
)


class FakeProvider:
    def __init__(self, content="ok", input_tokens=100, output_tokens=50):
        self.content = content
        self.input_tokens = input_tokens
        self.output_tokens = output_tokens
        self.called_with = None

    def generate(self, request, *, model_id):
        self.called_with = (request, model_id)
        return ModelResponse(
            content=self.content,
            input_tokens=self.input_tokens,
            output_tokens=self.output_tokens,
            provider_request_id="fake-123",
        )


def test_router_selects_cheapest_model_that_meets_required_tier():
    registry = ModelRegistry()
    provider = FakeProvider()
    registry.register(
        ModelProfile("cheap", "mock", "mock-small", tier=1,
                     input_cost_per_million=1, output_cost_per_million=2),
        provider,
    )
    registry.register(
        ModelProfile("reasoner", "mock", "mock-large", tier=3,
                     input_cost_per_million=5, output_cost_per_million=10),
        provider,
    )
    registry.register(
        ModelProfile("mid", "mock", "mock-mid", tier=2,
                     input_cost_per_million=2, output_cost_per_million=3),
        provider,
    )

    assert ModelGateway(registry).router.select(required_tier=2) == "mid"


def test_gateway_calls_provider_and_calculates_cost_from_actual_usage():
    registry = ModelRegistry()
    provider = FakeProvider(input_tokens=1_000_000, output_tokens=500_000)
    registry.register(
        ModelProfile(
            "mock-model", "mock", "mock-v1",
            input_cost_per_million=0.5,
            output_cost_per_million=2.0,
        ),
        provider,
    )
    request = ModelRequest(prompt="Summarize this text.")

    result = ModelGateway(registry).generate(request)

    assert result.response.content == "ok"
    assert result.provider == "mock"
    assert result.estimated_cost_usd == 1.5
    assert provider.called_with == (request, "mock-v1")


def test_router_filters_models_that_do_not_support_tools():
    registry = ModelRegistry()
    provider = FakeProvider()
    registry.register(ModelProfile("text", "mock", "text", tier=3), provider)

    with pytest.raises(LookupError, match="capabilities"):
        ModelGateway(registry).router.select(supports_tools=True)


def test_gateway_rejects_explicit_model_below_required_tier():
    registry = ModelRegistry()
    registry.register(ModelProfile("basic", "mock", "basic", tier=1), FakeProvider())

    with pytest.raises(ValueError, match="required tier"):
        ModelGateway(registry).generate(
            ModelRequest(prompt="Do a difficult task."),
            model_name="basic",
            required_tier=2,
        )


def test_registry_rejects_duplicate_model_names():
    registry = ModelRegistry()
    provider = FakeProvider()
    profile = ModelProfile("basic", "mock", "basic")
    registry.register(profile, provider)

    with pytest.raises(ValueError, match="already registered"):
        registry.register(profile, provider)


@pytest.mark.parametrize("price", [-1, -0.01])
def test_model_profile_rejects_negative_prices(price):
    with pytest.raises(ValueError, match="cannot be negative"):
        ModelProfile("bad", "mock", "bad", input_cost_per_million=price)


def test_model_request_validates_limits():
    with pytest.raises(ValueError, match="cannot be empty"):
        ModelRequest(prompt="  ")
    with pytest.raises(ValueError, match="at least 1"):
        ModelRequest(prompt="hello", max_output_tokens=0)
