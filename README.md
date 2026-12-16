# Self-Improving Agent Harness

A modular, general-purpose framework for running AI workflows, evaluating their outcomes, and improving the methods used to complete them.

The project is being built in deliberate stages. The first milestone establishes a reliable foundation before adding model integrations, autonomous agents, or a dashboard.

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
3. **Evaluation engine** — runs fixed regression cases and fresh evaluation cases.
4. **Improvement engine** — analyzes outcomes and proposes changes; it cannot silently rewrite evaluation criteria or promote untested changes.
5. **Observability layer** — records task outcomes, evaluation history, method versions, and estimated costs.
6. **Interfaces** — a simple API and, later, an optional dashboard.

## Development roadmap

- [x] Milestone 0: repository foundation and project rules
- [x] Milestone 1: task and workflow execution core
- [x] Milestone 2: reusable method library and persistence
- [ ] Milestone 3: evaluation and regression testing
- [ ] Milestone 4: controlled improvement proposals and promotion policy
- [ ] Milestone 5: model/tool integrations, observability, and dashboard

## Getting started

Requires Python 3.11 or newer.

```bash
python -m venv .venv
# macOS/Linux
source .venv/bin/activate
# Windows PowerShell
# .venv\Scripts\Activate.ps1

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

## Current status

The repository now includes a provider-independent task runner, workflow registry, SQLite execution history and candidate observations, a versioned method library, and deterministic evaluation primitives. GitHub Actions is configured to run the test suite and lint checks on pushes and pull requests.

This is an early foundation, not yet a production-ready autonomous agent. Model providers, external tools, persistent task execution, and the dashboard will be introduced in later milestones with tests around each capability.
