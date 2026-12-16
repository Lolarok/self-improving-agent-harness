# Architecture

## Two operating loops

### 1. Execution loop

A task enters through an interface, is normalized into a task record, and is routed to a workflow. The workflow can call specialist agents and tools. Its result is recorded and checked against the task's completion criteria.

### 2. Improvement loop

The improvement loop reviews execution traces and evaluation outcomes. It can:
- identify recurring failures and missing capabilities;
- propose a reusable method after a successful workflow;
- propose a prompt, routing, or workflow change;
- add a regression case for a verified failure mode;
- run the candidate against the evaluation suite.

A candidate is not automatically adopted merely because it improves one case.

## Promotion policy

A future promotion gate must compare a candidate with the currently active version using:
- the same fixed regression set;
- a separate set of fresh evaluation cases;
- task-quality thresholds;
- reliability and failure-rate thresholds;
- latency and cost budgets where measurable.

Existing evaluation cases are immutable by default. Changing or retiring a case requires a recorded reason and explicit review. The system must not modify evaluation criteria simply to make a candidate pass.

## Separation of concerns

- `core/`: task contracts and orchestration interfaces.
- `methods/`: reusable workflow knowledge.
- `evaluation/`: test cases, scoring, and regression execution.
- `improvement/`: candidate generation and controlled promotion.
- `integrations/`: model providers and external tools.
- `interfaces/`: API and user-facing surfaces.

Workflow-specific logic belongs in independent modules, not in the general-purpose core.

## Initial implementation constraints

- Python 3.11+.
- Keep the first milestone lightweight and inexpensive.
- No provider credentials are required for the foundation.
- Prefer explicit interfaces and small modules over a large autonomous agent.
- All consequential changes should be traceable and testable.
