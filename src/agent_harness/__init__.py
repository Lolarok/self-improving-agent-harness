"""General-purpose self-improving agent harness."""

from .agents import AgentContext, AgentRegistry, FunctionalAgent
from .diagnostics import FailureDiagnosis, ModelFailureDiagnostician
from .llm import ModelGateway, ModelProfile, ModelRegistry, ModelRequest, ModelResponse
from .providers import OpenAIResponsesProvider
from .runtime import AgentRunResult, AgentRuntime
from .tools import ToolCallResult, ToolDefinition, ToolRegistry

__version__ = "0.1.0"

__all__ = [
    "AgentContext",
    "AgentRegistry",
    "AgentRunResult",
    "AgentRuntime",
    "FailureDiagnosis",
    "FunctionalAgent",
    "ModelFailureDiagnostician",
    "ModelGateway",
    "ModelProfile",
    "ModelRegistry",
    "ModelRequest",
    "ModelResponse",
    "OpenAIResponsesProvider",
    "ToolCallResult",
    "ToolDefinition",
    "ToolRegistry",
]
