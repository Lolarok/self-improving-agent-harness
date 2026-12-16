# Technical decisions

## 001 — Lightweight foundation first

**Decision:** begin with Python standard-library components and a small development toolchain. Add orchestration frameworks, model SDKs, databases, and UI dependencies only when a milestone needs them.

**Reason:** keep setup simple, cost low, and the core independently testable.

## 002 — Evaluation cases are version-controlled assets

**Decision:** evaluation cases will be stored as inspectable project assets and treated as regression protection.

**Reason:** an improvement system must not be able to quietly weaken the tests used to approve its own changes.

## 003 — Reusable methods are versioned

**Decision:** save methods as versioned JSON documents instead of overwriting prior versions.

**Reason:** successful procedures should be reusable, auditable, and reversible.

## 004 — No automatic production promotion in the foundation

**Decision:** the initial system can record outcomes and evaluate candidate behavior, but it will not autonomously rewrite its own production code or promote changes.

**Reason:** controlled improvement is a core safety and reliability requirement.
