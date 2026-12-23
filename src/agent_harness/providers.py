"""Optional OpenAI Responses API adapter."""

from __future__ import annotations

from typing import Any

from .llm import ModelRequest, ModelResponse


class OpenAIResponsesProvider:
    """Text-generation adapter using the official OpenAI Python SDK.

    The SDK is imported lazily so the core package remains dependency-free.
    Pass a preconfigured client for tests or advanced connection management.
    """

    def __init__(
        self,
        *,
        api_key: str | None = None,
        timeout_seconds: float = 30.0,
        max_retries: int = 0,
        client: Any | None = None,
    ) -> None:
        if timeout_seconds <= 0:
            raise ValueError("timeout_seconds must be greater than zero.")
        if max_retries < 0:
            raise ValueError("max_retries cannot be negative.")
        if client is None:
            try:
                from openai import OpenAI
            except ImportError as exc:
                raise ImportError(
                    "Install the optional provider dependency with "
                    "`pip install -e '.[openai]'`."
                ) from exc
            options: dict[str, Any] = {
                "timeout": timeout_seconds,
                "max_retries": max_retries,
            }
            if api_key is not None:
                options["api_key"] = api_key
            client = OpenAI(**options)
        self.client = client

    def generate(self, request: ModelRequest, *, model_id: str) -> ModelResponse:
        """Generate text through the Responses API and normalize usage data."""
        response = self.client.responses.create(
            model=model_id,
            input=request.prompt,
            instructions=request.system_prompt,
            max_output_tokens=request.max_output_tokens,
            temperature=request.temperature,
        )
        usage = getattr(response, "usage", None)
        return ModelResponse(
            content=getattr(response, "output_text", "") or "",
            input_tokens=getattr(usage, "input_tokens", 0) or 0,
            output_tokens=getattr(usage, "output_tokens", 0) or 0,
            provider_request_id=getattr(response, "id", None),
            metadata={
                "status": getattr(response, "status", None),
                "provider": "openai",
                "api": "responses",
            },
        )
