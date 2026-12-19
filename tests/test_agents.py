import pytest

from agent_harness.agents import AgentRegistry, FunctionalAgent
from agent_harness.models import Task
from agent_harness.runtime import AgentRuntime
from agent_harness.tools import ToolRegistry


def test_agent_can_call_only_registered_tools_and_returns_audit_trail():
    tools = ToolRegistry()
    tools.register(
        "lookup",
        lambda payload: {"value": payload["key"]},
        description="Return a value for a key.",
    )
    agents = AgentRegistry()

    def handler(context):
        result = context.call_tool("lookup", {"key": context.task.input["key"]})
        assert result.status == "succeeded"
        return result.output

    agents.register(FunctionalAgent(name="researcher", handler=handler))
    task = Task(description="Look up a value", input={"key": "alpha"})

    result = AgentRuntime(agents, tools).run("researcher", task)

    assert result.status == "succeeded"
    assert result.output == {"value": "alpha"}
    assert len(result.tool_calls) == 1
    assert result.tool_calls[0].tool_name == "lookup"
    assert result.tool_calls[0].status == "succeeded"


def test_tool_failure_is_returned_to_agent_and_recorded():
    tools = ToolRegistry()
    tools.register("unstable", lambda _: 1 / 0)
    agents = AgentRegistry()

    def handler(context):
        result = context.call_tool("unstable", {})
        assert result.status == "failed"
        assert "ZeroDivisionError" in result.error
        return "handled"

    agents.register(FunctionalAgent(name="worker", handler=handler))
    result = AgentRuntime(agents, tools).run("worker", Task(description="Run tool"))

    assert result.status == "succeeded"
    assert result.output == "handled"
    assert result.tool_calls[0].status == "failed"


def test_unknown_agent_fails_without_running_tools():
    result = AgentRuntime(AgentRegistry()).run(
        "missing", Task(description="Unknown agent")
    )

    assert result.status == "failed"
    assert "Unknown agent" in result.error
    assert result.tool_calls == []


def test_agent_registry_rejects_duplicate_names():
    registry = AgentRegistry()
    registry.register(FunctionalAgent(name="worker", handler=lambda _: "one"))

    with pytest.raises(ValueError, match="already registered"):
        registry.register(FunctionalAgent(name="worker", handler=lambda _: "two"))


def test_tool_registry_rejects_unknown_tools_and_duplicate_names():
    tools = ToolRegistry()
    tools.register("lookup", lambda _: "ok")

    with pytest.raises(ValueError, match="already registered"):
        tools.register("lookup", lambda _: "other")
    with pytest.raises(KeyError, match="Unknown tool"):
        tools.execute("not-allowed", {})



def test_agent_runtime_persists_agent_and_tool_execution_history(tmp_path):
    from agent_harness.storage import SQLiteStore

    store = SQLiteStore(tmp_path / "agent-history.sqlite3")
    tools = ToolRegistry()
    tools.register("lookup", lambda payload: payload["value"])
    agents = AgentRegistry()
    agents.register(
        FunctionalAgent(
            name="researcher",
            handler=lambda context: context.call_tool(
                "lookup", {"value": "persisted"}
            ).output,
        )
    )

    result = AgentRuntime(agents, tools, store).run(
        "researcher", Task(description="Persist agent run")
    )

    records = store.list_executions()
    assert result.status == "succeeded"
    assert len(records) == 1
    assert records[0]["metadata_json"]
    assert '"agent_name": "researcher"' in records[0]["metadata_json"]
    assert '"tool_name": "lookup"' in records[0]["metadata_json"]


def test_agent_runtime_can_call_model_gateway_and_persist_usage(tmp_path):
    from agent_harness.llm import ModelGateway, ModelProfile, ModelRegistry, ModelResponse
    from agent_harness.storage import SQLiteStore

    class FakeProvider:
        def generate(self, request, *, model_id):
            return ModelResponse(
                content=f"answer:{request.prompt}",
                input_tokens=80,
                output_tokens=20,
            )

    registry = ModelRegistry()
    registry.register(
        ModelProfile(
            name="small",
            provider="mock",
            model_id="mock-small",
            tier=1,
            input_cost_per_million=1.0,
            output_cost_per_million=2.0,
        ),
        FakeProvider(),
    )
    gateway = ModelGateway(registry)
    agents = AgentRegistry()
    agents.register(
        FunctionalAgent(
            name="writer",
            handler=lambda context: context.call_model(
                __import__("agent_harness.llm", fromlist=["ModelRequest"]).ModelRequest(
                    prompt=context.task.description
                )
            ).response.content,
        )
    )
    store = SQLiteStore(tmp_path / "model-agent-history.sqlite3")

    result = AgentRuntime(
        agents, store=store, model_gateway=gateway
    ).run("writer", Task(description="Write a short answer"))

    assert result.status == "succeeded"
    assert result.output == "answer:Write a short answer"
    assert len(result.model_calls) == 1
    assert result.model_calls[0].estimated_cost_usd == 0.00012
    record = store.list_executions()[0]
    assert '"model_name": "small"' in record["metadata_json"]
    assert '"estimated_cost_usd": 0.00012' in record["metadata_json"]
