# Self-Improving Agent Harness

A modular, general-purpose framework for running AI workflows, evaluating their outcomes, and improving the methods used to complete them.

The project is being built in deliberate stages. The first milestones establish a reliable execution and evaluation foundation before adding model integrations, autonomous agents, or a dashboard.

## Core principles

- **General-purpose:** workflows are independent modules; the core is not tied to one industry or use case.
- **Evaluation before improvement:** changes must be measured against tests before they can be adopted.
- **No blind self-modification:** the system may propose changes, but promotion is controlled by explicit policies.
- **Regression protection:** previously passing cases remain in the evaluation set.
- **Cost awareness:** use the simplest suitable model and tool for each task; track usage as integrations are added.
- **Human-readable assets:** methods, evaluation cases, and configuration should be inspectable and version-controlled.

## Planned architecture

1. **Execution layer** — accepts a task, selects a workflow, coordinates steps, and checks completion.
2. **Method library** — stores reusable, versioned procedures learned from successful work.
3. **Evaluation engine** — runs fixed regression cases, reports case-level outcomes, and compares candidate workflows against a baseline.
4. **Improvement engine** — analyzes outcomes and proposes changes; it cannot silently rewrite evaluation criteria or promote untested changes.
5. **Observability layer** — records task outcomes, evaluation history, method versions, and estimated costs.
6. **Interfaces** — a simple API and, later, an optional dashboard.

## Development roadmap

- [x] Milestone 0: repository foundation and project rules
- [x] Milestone 1: task and workflow execution core
- [x] Milestone 2: reusable method library and persistence
- [x] Milestone 3 foundation: deterministic evaluation, immutable case fingerprints, and regression gate (further hardening ongoing)
- [x] Milestone 4 foundation: failure-pattern analysis, persisted proposals, and human-controlled promotion gate
- [x] Milestone 4 hardening: unified improvement lifecycle and actor-attributed review audit
- [x] Milestone 5 foundation: provider-neutral model contracts, model registry, capability-aware routing, and usage-based cost accounting
- [x] Milestone 5 hardening: optional OpenAI adapter, SQLite model usage ledger, and per-call/cumulative budget preflight
- [x] Milestone 6 foundation: advisory model-assisted failure diagnosis with no automatic production changes
- [x] Milestone 6 integration: persist model diagnoses as explicitly unverified observations inside the improvement lifecycle
- [x] Milestone 6 review gate: human verification/rejection with append-only reviewer audit events and backward-compatible SQLite migration
- [x] First end-to-end demo: execution, recurring-failure detection, fixed-suite evaluation, and explicit human approval (no paid model calls)\n- [ ] Next: connect verified model diagnoses to reusable methods and testable improvement proposals; harden shared budget coordination; dashboard

## Getting started

Requires Python 3.11 or newer.

```bash
python -m venv .venv
# macOS/Linux
source .venv/bin/activate
# Windows PowerShell
# .venv\\Scripts\\Activate.ps1

python -m pip install -e ".[dev]"
pytest
```

Copy `.env.example` to `.env` when local configuration is needed. Never commit API keys, access tokens, or other secrets.

## Minimal execution example

```python
from agent_harness.harness import AgentHarness
from agent_harness.models import Task
from agent_harness.workflows import WorkflowRegistry

workflows = WorkflowRegistry()
workflows.register("echo", lambda payload: {"message": payload["message"]})

harness = AgentHarness(workflows)
result = harness.run(Task(
    description="Return a message",
    workflow="echo",
    input={"message": "Hello"},
))
print(result.status, result.output)
```

## Evaluation example

```python
from agent_harness.evaluation import EvaluationEngine
from agent_harness.models import EvalCase

cases = [
    EvalCase(
        name="response includes requested value",
        input={"value": "hello"},
        expected_contains="hello",
        case_id="core-001",
    ),
]
engine = EvaluationEngine()
baseline = engine.run_suite(cases, lambda data: data["value"], suite_name="core", suite_version="1")
candidate = engine.run_suite(cases, lambda data: data["value"], suite_name="core", suite_version="2")
decision = engine.compare_to_baseline(baseline, candidate, minimum_pass_rate=1.0)
print(decision.approved, decision.candidate_pass_rate)
```

The regression gate requires identical case IDs and unchanged case definitions (verified by SHA-256 fingerprints), rejects any previously passing case that fails, and enforces a configurable minimum candidate pass rate. Evaluation reports can be stored in SQLite with case-level details. Baseline case definitions should be kept under version control; changing or deleting them must be treated as an explicit review, not an automatic learning action.

## First end-to-end test (no API key or cost)

A deterministic end-to-end demonstration is available in `examples/first_run.py`. It runs a deliberately fragile record-parsing workflow, records two failures, detects the recurring pattern, evaluates a safer candidate against the same fixed cases, and creates a reviewable improvement proposal. It uses no model provider, network access, API key, or paid service.

Install the development dependencies, then run:

```bash
python -m pip install -e ".[dev]"
python examples/first_run.py
```

The default run persists its SQLite database and evaluation reports under a timestamped directory in `data/first-run/`. It stops at `awaiting_human_approval`; it does not save a reusable method. Inspect the printed baseline/candidate pass rates and proposal before explicitly approving:

```bash
python examples/first_run.py --approve
```

The approval flag is an explicit demonstration action. Only then does the example save a versioned method file. To keep the default run non-promoting, omitting `--approve` is intentional. The example is a deterministic integration test, not yet a live-model autonomy benchmark.

## Advisory failure diagnosis

`ModelFailureDiagnostician` can analyze a recurring `FailurePattern` through the configured `ModelGateway`. It sends only workflow name, exception type, occurrence count, and a bounded list of task identifiers—not raw task inputs or full execution payloads. The returned diagnosis is explicitly marked unverified and is advisory only: it cannot edit workflows, alter evaluation criteria, or approve proposals. Provider usage and estimated cost flow through the same gateway and optional SQLite usage ledger.

The `ImprovementCycle.diagnose_failure_pattern(...)` method connects this optional diagnosis to the existing lifecycle. It persists the text as a low-confidence `failure_diagnosis` observation, alongside model/cost metadata and bounded task IDs. This is a candidate observation, not a trusted method or an approved change. It does not create or approve a proposal, and the feature remains opt-in.

The `ImprovementCycle.review_failure_diagnosis(...)` method adds a separate human review step. A named reviewer must provide a reason and choose `verified` or `rejected`. The original model output remains marked unverified; the observation's review status is tracked separately. Decisions are append-only audit events, and each candidate can be reviewed only once. Existing SQLite databases are migrated automatically with a default `candidate` status.

```python
from agent_harness.failure_analysis import FailurePattern
from agent_harness.improvement_cycle import ImprovementCycle
from agent_harness.storage import SQLiteStore
from agent_harness.diagnostics import ModelFailureDiagnostician

# Configure ModelGateway and its provider adapter separately.
store = SQLiteStore("data/harness.sqlite3")
cycle = ImprovementCycle(store)
diagnostician = ModelFailureDiagnostician(configured_model_gateway)

diagnosis = cycle.diagnose_failure_pattern(
    FailurePattern(
        workflow="research",
        error_type="TimeoutError",
        occurrence_count=3,
        task_ids=["task-a", "task-b", "task-c"],
    ),
    diagnostician,
)
print(diagnosis.verified)  # False: a human must verify any proposed lesson.
```

## Current status\n
The repository includes a provider-independent task runner, workflow registry, specialist-agent registry, explicit tool allowlist, and agent runtime with per-tool execution records and optional model-gateway access. It also includes SQLite execution history and candidate observations, a versioned method library, deterministic evaluation suites with definition fingerprints, a baseline regression gate, persisted evaluation reports, recurring failure-pattern analysis with duplicate-proposal prevention, SQLite foreign-key enforcement, persisted improvement proposals, and an append-only decision history with enforced state transitions and reviewer attribution. The ImprovementCycle service connects failure scans to regression-gated, auditable human review, and candidate failure diagnoses to a separate human verification/rejection gate with reviewer-attributed audit events. Proposals remain suggestions until regression checks pass and a human explicitly approves them. GitHub Actions runs the test suite and lint checks on pushes and pull requests.

This is an early foundation, not yet a production-ready autonomous agent. Model providers, external tools, persistent task execution, and the dashboard will be introduced in later milestones with tests around each capability.


## Agent and tool runtime

Agents are registered as named specialists and receive a task context. They can invoke only tools explicitly registered in the `ToolRegistry`; tool calls produce structured success/failure records that are retained in the agent run result. The runtime is provider-independent: model-backed agents can be added behind the same contract without coupling the core to a specific API.

```python
from agent_harness import AgentRegistry, AgentRuntime, FunctionalAgent, ToolRegistry
from agent_harness.models import Task

tools = ToolRegistry()
tools.register("lookup", lambda data: {"result": data["query"]})

agents = AgentRegistry()
agents.register(FunctionalAgent(
    name="researcher",
    handler=lambda context: context.call_tool(
        "lookup", {"query": context.task.input["query"]}
    ).output,
))

result = AgentRuntime(agents, tools).run(
    "researcher",
    Task(description="Look up a topic", input={"query": "agent evaluation"}),
)
print(result.status, result.output, len(result.tool_calls))
```

The runtime does not grant implicit network, filesystem, or shell access. Those capabilities must be exposed as separately registered tools with their own permission and validation policies.

## Provider-neutral model gateway

The model layer defines a common request/response contract, a registry for explicitly configured provider adapters, and a router that selects the lowest-cost model meeting a required capability tier. Provider adapters report token usage; the gateway calculates a transparent cost estimate from the configured per-million-token prices. The core has no provider SDK dependency.

```python
from agent_harness import ModelGateway, ModelProfile, ModelRegistry, ModelRequest
from agent_harness.llm import ModelResponse

class ExampleProvider:
    def generate(self, request, *, model_id):
        # Replace this adapter with a real provider integration.
        return ModelResponse(
            content=f"Response from {model_id}",
            input_tokens=120,
            output_tokens=40,
        )

models = ModelRegistry()
models.register(
    ModelProfile(
        name="economy", provider="example", model_id="example-small",
        tier=1, input_cost_per_million=0.15, output_cost_per_million=0.60,
    ),
    ExampleProvider(),
)
result = ModelGateway(models).generate(ModelRequest(prompt="Explain regression tests."))
print(result.response.content, result.estimated_cost_usd)
```

Agents can call the gateway through their task context, and model usage/cost estimates are included in persisted agent execution metadata. The optional OpenAI adapter uses the Responses API and official Python SDK. Install it with `python -m pip install -e ".[openai]"`; set `OPENAI_API_KEY` in the local environment (never in source control), then register `OpenAIResponsesProvider()` against a `ModelProfile` whose `model_id` and pricing match the model enabled on your account. The adapter defaults to a 30-second request timeout and zero automatic retries to avoid hidden repeat requests; both settings can be configured explicitly. It reports response IDs and token usage to the common gateway. The adapter is tested with a fake client, so CI does not need an API key and makes no paid API calls. Usage-based cost is still an estimate based on the pricing configured in `ModelProfile`; a durable SQLite model-call ledger now records provider/model, response ID, token counts, metadata, and estimated USD cost. `ModelGateway` can use that ledger for cumulative budget checks and supports per-call estimated-cost limits. Preflight uses a conservative character-based token approximation plus the requested output allowance; it is a guardrail, not a billing guarantee. Concurrent processes sharing one budget are not yet coordinated, so strict organization-wide spend enforcement remains a later hardening item.
