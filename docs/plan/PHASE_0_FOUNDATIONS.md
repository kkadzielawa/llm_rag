# Phase 0: Foundations and Baseline

Outcome: the current prototype has a reproducible development environment,
explicit compatibility contracts, and tests that protect existing behavior.

## P0-T1: Create a reproducible Python project

Parallel-safe: yes
Primary files: `api/requirements.txt`, new root packaging/lock files,
`api/Dockerfile`, `README.md`

### Scope

- Replace floating Python dependencies with a reviewed, hash-locked dependency
  workflow supported both locally and in the API image.
- Separate runtime, test, and optional ADK dependencies.
- Record the supported Python version and add one canonical install/test command.
- Do not add ADK yet; reserve an optional dependency group for Phase 3.

### Acceptance criteria

- Two clean installs resolve the same versions and hashes.
- The Docker build and local test install use the same lock source.
- `pytest` is not installed in the production runtime layer unless needed there.
- README commands work from the repository root.

### Required verification

- Build the API image from an empty build cache.
- Run all existing tests inside the documented development environment.

## P0-T2: Capture public API compatibility tests

Parallel-safe: yes
Primary files: `tests/test_app.py`, `api/schemas.py`, new API contract fixtures

### Scope

- Add golden contract tests for `/healthz`, `/readyz`, `/v1/models`,
  `/v1/chat/completions`, streaming SSE, `/v1/ingest`, and `/v1/rag/search`.
- Cover OpenAI-style IDs, object/type fields, finish reasons, `[DONE]`, error
  status codes, and model-not-found behavior.
- Mark currently missing but desired OpenAI fields with explicit expected-fail
  tests only when the gap is documented in the test name.

### Acceptance criteria

- Tests make no network calls and use deterministic fakes.
- Streaming tests verify event order and final termination.
- Existing supported behavior is distinguishable from planned behavior.

### Required verification

- `pytest tests/test_app.py -q`

## P0-T3: Add service-level test doubles and test markers

Parallel-safe: yes
Primary files: `tests/`, `pytest.ini`

### Scope

- Move reusable fake Ollama, Qdrant, ranker, clock, and observability clients into
  `tests/fakes/` without changing production imports.
- Add `unit`, `integration`, `gpu`, `offline`, and `evaluation` markers.
- Add a default test command that skips GPU and live-model tests.

### Acceptance criteria

- Existing tests use shared fakes and remain behaviorally equivalent.
- No test relies on execution order or a developer's local data volumes.
- Unknown markers fail CI rather than warn.

### Required verification

- Run the unit suite twice in different test orders if a random-order plugin is
  selected; otherwise document why order independence is structurally ensured.

## P0-T4: Define typed core contracts

Depends on: P0-T2
Primary files: new `api/domain/` modules, `api/main.py`, `api/agent.py`,
`api/rag.py`, `api/ingestion.py`

### Scope

- Define framework-neutral typed records for chat requests/results/events, model
  descriptors/usage, retrieval results, agent runs/events, ingestion jobs, and
  telemetry attributes.
- Initially adapt current dictionaries at module boundaries; do not rewrite the
  agent loop or providers in this task.
- Document which fields are required, optional, redacted, or safe for metrics.

### Acceptance criteria

- Domain modules import no FastAPI, Ollama, Qdrant, Langfuse, or ADK packages.
- Existing public API output is unchanged.
- Type-focused unit tests cover serialization and invalid states.

### Required verification

- `pytest -m unit -q`

## P0-T5: Establish CI quality gates

Depends on: P0-T1, P0-T3
Primary files: new CI workflow, lint/type configuration, `README.md`

### Scope

- Add formatting, linting, type checking, unit tests, dependency audit, and
  Docker Compose config validation.
- Keep integration/GPU/evaluation jobs opt-in until their later phases land.
- Cache dependencies without caching secrets or mutable application data.

### Acceptance criteria

- A clean checkout runs the same checks locally and in CI.
- CI fails on type errors in new domain/provider modules.
- Dependency audit has an explicit reviewed allowlist with expiry dates, if any.

### Required verification

- Run every local equivalent command named by the workflow.

## Phase exit gate

- All pre-existing behavior is protected by deterministic tests.
- Dependencies and Python are reproducible.
- Typed core records exist without framework coupling.
- CI is green on a clean checkout.
