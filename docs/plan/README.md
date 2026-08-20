# LLM RAG Improvement Plan

Status: proposed
Research checked: 2026-08-19
Target: a standalone, local-first RAG assistant with hot-swappable models,
specialist agents, measurable quality, and self-hosted observability.

## How to use this plan

Each task is intended to be one small pull request that can be assigned to a
smaller implementation model. Assign only one task at a time and include this
file, [TARGET_ARCHITECTURE.md](TARGET_ARCHITECTURE.md), and the relevant phase
file in its context.

The assignee must:

1. Read the named files and current tests before editing.
2. Check `git status --short` and preserve unrelated changes.
3. Implement only the task's in-scope work.
4. Add or update the tests named in the acceptance criteria.
5. Run the narrow test first, then the full test suite if dependencies exist.
6. Report changed files, commands run, results, and any remaining risk.

A task is not complete because code was written. Every acceptance criterion
must be demonstrated by a test, command output, or documented manual check.

## Definition of the ideal state

- The full runtime works without internet access after images and models are
  downloaded. Web search and remote model providers are optional capabilities.
- Chat and tool-capable generation models can be changed at runtime without an
  API restart. In-flight requests retain the model snapshot they started with.
- Embedding changes use a versioned re-index and atomic Qdrant alias switch;
  incompatible vector spaces are never mixed.
- A coordinator delegates narrowly defined work to knowledge, document,
  research, and verification agents. Deterministic code owns fixed workflows,
  budgets, retries, and policy checks.
- The public gateway remains OpenAI-compatible for Open WebUI and other clients.
- Prometheus and Grafana show operational and model performance. Langfuse shows
  traces, tool/retrieval steps, evaluations, and request-level drill-downs.
- Offline evaluations gate model/profile promotion using retrieval, grounding,
  citation, trajectory, latency, and throughput thresholds.
- Runtime images and Python dependencies are pinned, secrets are not shipped as
  defaults, and admin/model-management endpoints require authentication.

## Phase order

| Phase | Outcome | File | Depends on |
| --- | --- | --- | --- |
| 0 | Reproducible baseline and contracts | [PHASE_0_FOUNDATIONS.md](PHASE_0_FOUNDATIONS.md) | None |
| 1 | Provider-neutral model runtime and generation hot swap | [PHASE_1_MODEL_RUNTIME.md](PHASE_1_MODEL_RUNTIME.md) | Phase 0 |
| 2 | Versioned, measurable RAG pipeline | [PHASE_2_RAG.md](PHASE_2_RAG.md) | Phase 1 contracts |
| 3 | Specialist agent workflows through an isolated runtime | [PHASE_3_AGENTS.md](PHASE_3_AGENTS.md) | Phases 1-2 |
| 4 | Traces, metrics, and correlated logs | [PHASE_4_OBSERVABILITY.md](PHASE_4_OBSERVABILITY.md) | Phases 1-3 event contracts |
| 5 | Provisioned visual performance dashboards | [PHASE_5_DASHBOARD.md](PHASE_5_DASHBOARD.md) | Phase 4 |
| 6 | Repeatable quality and performance evaluation | [PHASE_6_EVALUATION.md](PHASE_6_EVALUATION.md) | Phases 1-4 |
| 7 | Standalone release hardening | [PHASE_7_HARDENING.md](PHASE_7_HARDENING.md) | All prior phases |

Phases are ordered by dependency, not by team ownership. Tasks explicitly
marked parallel-safe may be run concurrently after their prerequisites land.

## Milestones

### M1: Stable core

Complete Phases 0-2. The existing API behaves the same, but all model and RAG
operations cross typed interfaces. Generation models can switch safely, and an
embedding migration can be staged without downtime.

### M2: Agentic runtime

Complete Phase 3. The coordinator and specialist agents run locally through a
runtime adapter. The old loop remains available as a temporary fallback until
the ADK acceptance gate passes.

### M3: Measured system

Complete Phases 4-6. Every request can be followed from HTTP entry through
model calls, retrieval, tools, and answer evaluation. Grafana compares active
models and RAG quality; Langfuse provides trace detail.

### M4: Standalone release

Complete Phase 7. A fresh machine with Docker, a supported GPU, downloaded
artifacts, and no network access can install, ingest, chat, switch generation
models, run smoke evaluations, and expose no unauthenticated control endpoint.

## Global constraints

- Keep FastAPI as the public gateway and preserve `/v1/chat/completions`.
- Keep Ollama as the default local model host and Qdrant as the vector store.
- Keep framework-specific types out of public API, RAG, provider, and telemetry
  contracts.
- Prefer typed records and structured parsers over ad hoc dictionaries.
- Do not log prompt, retrieved text, or response content unless an explicit
  content-capture setting is enabled. Redaction still applies when enabled.
- Never use request IDs, document IDs, queries, or user IDs as Prometheus label
  values. Those belong in traces and structured logs.
- Pin every added dependency and container image to a reviewed version before
  Phase 7 is complete.

## Handoff prompt template

```text
Implement task <TASK-ID> from docs/plan/<PHASE-FILE>.md.

Read docs/plan/README.md, docs/plan/TARGET_ARCHITECTURE.md, the complete task,
and every source file named by the task before editing. Preserve unrelated user
changes. Stay within the task's scope, satisfy every acceptance criterion, and
run the required tests. Do not begin dependent follow-up tasks. At handoff,
report changed files, test commands/results, and any unresolved risk.
```

## Research basis

- Google ADK supports specialist agents and deterministic workflow composition:
  [ADK agents](https://github.com/google/adk-docs/blob/main/docs/agents/index.md)
  and [ADK workflows](https://github.com/google/adk-docs/blob/main/docs/workflows/index.md).
- ADK connects to local Ollama models through LiteLLM's `ollama_chat` provider:
  [ADK Ollama integration](https://adk.dev/agents/models/ollama/).
- ADK evaluates tool trajectory, response quality, grounding, and multi-turn
  behavior: [ADK evaluation](https://adk.dev/evaluate/).
- Ollama exposes installed/running model metadata and generation timing/token
  counts: [list models](https://docs.ollama.com/api/tags),
  [running models](https://docs.ollama.com/api/ps), and
  [usage metrics](https://docs.ollama.com/api/usage).
- Qdrant supports named vectors, collection aliases, and atomic collection
  switches for embedding migrations: [Qdrant collections](https://qdrant.tech/documentation/manage-data/collections/).
- Qdrant supports dense+sparse retrieval with rank fusion:
  [hybrid queries](https://qdrant.tech/documentation/search/hybrid-queries/).
- Langfuse supports self-hosting, OpenTelemetry-native traces, evaluations, and
  customizable metrics dashboards: [self-hosting](https://langfuse.com/self-hosting),
  [compatibility](https://langfuse.com/docs/compatibility), and
  [metrics](https://langfuse.com/docs/metrics/overview).
- Prometheus recommends bounded labels and request/error/latency metrics for
  online services: [instrumentation guidance](https://prometheus.io/docs/practices/instrumentation/).
