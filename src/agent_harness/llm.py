"""Provider-neutral model contracts, routing, and usage accounting."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Protocol


@dataclass(frozen=True, slots=True)
class ModelProfile:
    """Public capabilities and pricing metadata for one configured model."""

    name: str
    provider: str
    model_id: str
    tier: int = 1
    input_cost_per_million: float = 0.0
    output_cost_per_million: float = 0.0
    supports_tools: bool = False

    def __post_init__(self) -> None:
        if not self.name.strip() or not self.provider.strip() or not self.model_id.strip():
            raise ValueError("Model name, provider, and model_id cannot be empty.")
        if self.tier < 1:
            raise ValueError("Model tier must be at least 1.")
        if self.input_cost_per_million < 0 or self.output_cost_per_million < 0:
            raise ValueError("Model prices cannot be negative.")


@dataclass(slots=True)
class ModelRequest:
    """A provider-independent text generation request."""

    prompt: str
    system_prompt: str | None = None
    max_output_tokens: int = 1024
    temperature: float = 0.2
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.prompt.strip():
            raise ValueError("Prompt cannot be empty.")
        if self.max_output_tokens < 1:
            raise ValueError("max_output_tokens must be at least 1.")
        if not 0 <= self.temperature <= 2:
            raise ValueError("temperature must be between 0 and 2.")


@dataclass(slots=True)
class ModelResponse:
    """Normalized response returned by any model provider adapter."""

    content: str
    input_tokens: int
    output_tokens: int
    provider_request_id: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.input_tokens < 0 or self.output_tokens < 0:
            raise ValueError("Token counts cannot be negative.")


@dataclass(slots=True)
class ModelRun:
    """Response plus the selected model and transparent cost estimate."""

    model_name: str
    provider: str
    response: ModelResponse
    estimated_cost_usd: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "model_name": self.model_name,
            "provider": self.provider,
            "response": asdict(self.response),
            "estimated_cost_usd": self.estimated_cost_usd,
        }


class ModelProvider(Protocol):
    """Adapter contract implemented by OpenAI, Anthropic, or local providers."""

    def generate(self, request: ModelRequest, *, model_id: str) -> ModelResponse:
        """Generate a response and report actual token usage."""


@dataclass(frozen=True, slots=True)
class _RegisteredModel:
    profile: ModelProfile
    provider: ModelProvider


class ModelRegistry:
    """Allowlist of named model profiles and their provider adapters."""

    def __init__(self) -> None:
        self._models: dict[str, _RegisteredModel] = {}

    def register(
        self, profile: ModelProfile, provider: ModelProvider, *, replace: bool = False
    ) -> None:
        if profile.name in self._models and not replace:
            raise ValueError(f"Model {profile.name!r} is already registered.")
        self._models[profile.name] = _RegisteredModel(profile, provider)

    def get(self, name: str) -> _RegisteredModel:
        try:
            return self._models[name]
        except KeyError as exc:
            available = ", ".join(sorted(self._models)) or "none"
            raise KeyError(
                f"Unknown model {name!r}. Registered models: {available}."
            ) from exc

    def profiles(self) -> list[ModelProfile]:
        return [self._models[name].profile for name in sorted(self._models)]


class ModelRouter:
    """Select the least expensive registered model meeting a required tier."""

    def __init__(self, registry: ModelRegistry) -> None:
        self.registry = registry

    def select(self, *, required_tier: int = 1, supports_tools: bool = False) -> str:
        if required_tier < 1:
            raise ValueError("required_tier must be at least 1.")
        eligible = [
            item.profile
            for item in self.registry._models.values()
            if item.profile.tier >= required_tier
            and (not supports_tools or item.profile.supports_tools)
        ]
        if not eligible:
            raise LookupError("No registered model meets the requested capabilities.")
        selected = min(
            eligible,
            key=lambda profile: (
                profile.input_cost_per_million + profile.output_cost_per_million,
                profile.tier,
                profile.name,
            ),
        )
        return selected.name


class ModelGateway:
    """Route requests, call provider adapters, and calculate usage-based costs."""

    def __init__(
        self,
        registry: ModelRegistry,
        *,
        usage_store: Any | None = None,
        max_cost_per_call_usd: float | None = None,
        max_total_cost_usd: float | None = None,
    ) -> None:
        for name, value in (
            ("max_cost_per_call_usd", max_cost_per_call_usd),
            ("max_total_cost_usd", max_total_cost_usd),
        ):
            if value is not None and value < 0:
                raise ValueError(f"{name} cannot be negative.")
        self.registry = registry
        self.router = ModelRouter(registry)
        self.usage_store = usage_store
        self.max_cost_per_call_usd = max_cost_per_call_usd
        self.max_total_cost_usd = max_total_cost_usd

    def generate(
        self,
        request: ModelRequest,
        *,
        required_tier: int = 1,
        model_name: str | None = None,
        supports_tools: bool = False,
    ) -> ModelRun:
        selected_name = model_name or self.router.select(
            required_tier=required_tier, supports_tools=supports_tools
        )
        registered = self.registry.get(selected_name)
        profile = registered.profile
        if profile.tier < required_tier:
            raise ValueError("Selected model does not meet the required tier.")
        if supports_tools and not profile.supports_tools:
            raise ValueError("Selected model does not support tools.")

        # Conservative preflight estimate: roughly one token per three characters,
        # plus the full output allowance. This is a guardrail, not tokenizer billing.
        estimated_input_tokens = (len(request.prompt + (request.system_prompt or "")) + 2) // 3
        estimated_cost = (
            estimated_input_tokens * profile.input_cost_per_million
            + request.max_output_tokens * profile.output_cost_per_million
        ) / 1_000_000
        if (
            self.max_cost_per_call_usd is not None
            and estimated_cost > self.max_cost_per_call_usd
        ):
            raise ValueError("Estimated model call exceeds max_cost_per_call_usd.")
        if self.usage_store is not None and self.max_total_cost_usd is not None:
            spent = self.usage_store.get_model_usage_total()
            if spent + estimated_cost > self.max_total_cost_usd:
                raise ValueError("Estimated model call would exceed max_total_cost_usd.")

        response = registered.provider.generate(request, model_id=profile.model_id)
        cost = (
            response.input_tokens * profile.input_cost_per_million
            + response.output_tokens * profile.output_cost_per_million
        ) / 1_000_000
        run = ModelRun(
            model_name=profile.name,
            provider=profile.provider,
            response=response,
            estimated_cost_usd=round(cost, 12),
        )
        if self.usage_store is not None:
            self.usage_store.save_model_usage(run)
        return run
