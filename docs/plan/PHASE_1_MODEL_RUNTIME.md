# Phase 1: Model Runtime and Hot Swapping

Outcome: generation models are provider-neutral, dynamically discoverable, and
atomically switchable without restarting the API. Embedding compatibility is
validated but migration is implemented in Phase 2.

## P1-T1: Define provider interfaces and normalized results

Depends on: P0-T4
Primary files: new `api/providers/base.py`, domain records, provider tests

### Scope

- Add async `ChatProvider` and `EmbeddingProvider` protocols matching
  `TARGET_ARCHITECTURE.md`.
- Normalize model identity, capabilities, context length, usage, timings, finish
  reasons, tool calls, and provider errors.
- Define typed error categories: unavailable, not found, incompatible,
  overloaded, timeout, invalid request, and provider failure.

### Acceptance criteria

- Interfaces contain no Ollama- or ADK-specific types.
- Missing provider metrics are represented as unknown, not fabricated zeroes.
- Contract tests can be reused by every provider implementation.

### Required verification

- Unit tests for valid results, streaming completion, and each error mapping.

## P1-T2: Implement the Ollama provider adapter

Depends on: P1-T1
Primary files: new `api/providers/ollama.py`, `api/clients.py`, provider tests

### Scope

- Move direct Ollama calls behind the provider interfaces.
- Support list, show/capability inspection, chat, streaming chat, embeddings,
  warm/load, running-model inspection, and unload where supported.
- Capture Ollama's token counts and nanosecond timing fields in normalized usage.
- Preserve current retry behavior; do not add silent cross-model fallback.

### Acceptance criteria

- Existing API and core tests pass through the adapter.
- Streaming returns true provider deltas rather than word-splitting a completed
  response.
- Provider tests cover malformed and partial Ollama responses.
- One optional integration test runs against a live Ollama marker.

### Required verification

- Contract test suite against fake Ollama transport.
- `pytest -m 'unit and not gpu' -q`

## P1-T3: Add versioned model-profile configuration

Depends on: P1-T1
Parallel-safe with: P1-T2
Primary files: new `config/models.yaml`, settings/domain models, `.env.example`

### Scope

- Define named profiles for chat, orchestration, verification, embedding, and
  reranking roles, provider IDs, required capabilities, context/token limits,
  generation defaults, and fallback policy.
- Validate configuration at startup with human-readable errors.
- Keep secrets in environment variables; YAML may reference secret variable
  names but never contain secret values.

### Acceptance criteria

- At least `local-balanced` and a test-only fake profile validate.
- Unknown fields and duplicate profile names fail fast.
- Existing environment settings can populate a backward-compatible default
  during one deprecation window.

### Required verification

- Unit tests for valid, missing, incompatible, and secret-bearing profiles.

## P1-T4: Implement the model registry

Depends on: P1-T2, P1-T3
Primary files: new `api/model_registry.py`, application lifespan wiring, tests

### Scope

- Build a concurrency-safe registry that refreshes installed/running models,
  resolves active profile snapshots, and validates role capabilities.
- Store active state locally in a small atomic JSON or SQLite record so restart
  preserves the selected profile. Keep the storage behind an interface.
- Never mutate a profile object already attached to an in-flight request.

### Acceptance criteria

- Concurrent readers see either the old or new complete profile, never mixed
  role values.
- A failed refresh does not discard the last known-good registry snapshot.
- Tests simulate simultaneous activation and request snapshot reads.

### Required verification

- Unit concurrency tests with a deterministic barrier.

## P1-T5: Add authenticated activation and inspection endpoints

Depends on: P1-T4
Primary files: new `/admin/v1/models` router, auth dependency, API tests

### Scope

- Add endpoints to list providers/models/profiles, inspect active/running models,
  validate a candidate, and activate a generation profile.
- Require a constant-time checked admin bearer token and a management-enabled
  setting. Never return configured provider secrets.
- Warm and health-probe the candidate before atomic activation; record a reason
  and audit event on success/failure.
- Explicitly reject embedding-role activation until the Phase 2 migration API is
  available.

### Acceptance criteria

- Missing/wrong credentials return `401` or `403`; disabled management returns
  `404`.
- Failed warmup/probe leaves the old profile active.
- A tool-capability probe is required for orchestrator candidates.
- Activation under concurrent fake traffic causes no failed requests.

### Required verification

- API authorization, rollback, concurrency, and secret-redaction tests.

## P1-T6: Make public model discovery dynamic

Depends on: P1-T4
Parallel-safe with: P1-T5
Primary files: `api/main.py`, schemas, contract tests

### Scope

- Generate `/v1/models` from enabled public profiles and installed model state.
- Route each chat request using one registry snapshot.
- Keep a stable virtual RAG model ID while exposing profile/model metadata only
  through authorized management APIs.

### Acceptance criteria

- Uninstalled/disabled profiles are not advertised.
- A request selecting a model that disappears after snapshot creation finishes
  against its original snapshot or returns a normalized provider error.
- Existing Open WebUI integration remains compatible.

### Required verification

- Public API contract tests plus a model-switch-during-request test.

## P1-T7: Add an optional OpenAI-compatible provider

Depends on: P1-T1, P1-T3
Parallel-safe: yes
Primary files: new provider adapter, profile schema, tests, documentation

### Scope

- Implement a generic OpenAI-compatible chat/embedding adapter for optional
  remote or alternative local servers.
- Disable it by default and completely in `OFFLINE_MODE=true`.
- Map streaming, usage, tool calls, timeouts, and provider errors to core types.

### Acceptance criteria

- Unit tests use an in-process fake HTTP server and require no API key.
- Offline mode rejects the provider before attempting DNS/network access.
- No remote provider becomes an implicit fallback for local failures.

### Required verification

- Provider contract suite and an explicit no-network offline test.

## Phase exit gate

- Generation model/profile switching is atomic and survives restart.
- The API no longer calls the Ollama SDK outside its provider adapter.
- Streaming is genuine provider streaming.
- Model management is authenticated, audited, and disabled by default.
