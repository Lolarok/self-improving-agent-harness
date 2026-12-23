from types import SimpleNamespace

import pytest

from agent_harness.llm import ModelRequest
from agent_harness.providers import OpenAIResponsesProvider


class FakeResponses:
    def __init__(self, response):
        self.response = response
        self.kwargs = None

    def create(self, **kwargs):
        self.kwargs = kwargs
        return self.response


class FakeClient:
    def __init__(self, response):
        self.responses_api = FakeResponses(response)
        self.responses = self.responses_api


def test_openai_provider_maps_request_and_usage():
    client = FakeClient(
        SimpleNamespace(
            output_text="Hello from OpenAI",
            id="resp_test_123",
            status="completed",
            usage=SimpleNamespace(input_tokens=12, output_tokens=7),
        )
    )
    provider = OpenAIResponsesProvider(client=client)

    result = provider.generate(
        ModelRequest(
            prompt="Say hello",
            system_prompt="Be concise",
            max_output_tokens=80,
            temperature=0.1,
        ),
        model_id="test-model",
    )

    assert result.content == "Hello from OpenAI"
    assert result.input_tokens == 12
    assert result.output_tokens == 7
    assert result.provider_request_id == "resp_test_123"
    assert client.responses.kwargs == {
        "model": "test-model",
        "input": "Say hello",
        "instructions": "Be concise",
        "max_output_tokens": 80,
        "temperature": 0.1,
    }


def test_openai_provider_handles_missing_usage_without_crashing():
    client = FakeClient(SimpleNamespace(output_text="ok", id="resp_1", usage=None))
    result = OpenAIResponsesProvider(client=client).generate(
        ModelRequest(prompt="hello"), model_id="test-model"
    )

    assert result.input_tokens == 0
    assert result.output_tokens == 0


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"timeout_seconds": 0}, "timeout_seconds"),
        ({"max_retries": -1}, "max_retries"),
    ],
)
def test_openai_provider_validates_transport_settings(kwargs, message):
    with pytest.raises(ValueError, match=message):
        OpenAIResponsesProvider(client=FakeClient(None), **kwargs)
