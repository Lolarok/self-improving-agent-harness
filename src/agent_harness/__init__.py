"""General-purpose self-improving agent harness."""

from .agents import AgentContext, AgentRegistry, FunctionalAgent
from .runtime import AgentRunResult, AgentRuntime
from .tools import ToolCallResult, ToolDefinition, ToolRegistry

__version__ = "0.1.0"

__all__ = [
    "AgentContext",
    "AgentRegistry",
    "AgentRunResult",
    "AgentRuntime",
    "FunctionalAgent",
    "ToolCallResult",
    "ToolDefinition",
    "ToolRegistry",
]
