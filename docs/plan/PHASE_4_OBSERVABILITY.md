# Phase 4: Observability

Outcome: every request has correlated traces, bounded-cardinality metrics, and
structured logs, while sensitive content capture remains off by default.

The current repository has partial Langfuse spans, but it uses a floating Python
SDK (`langfuse>=4.0.0`) with a Langfuse v3 server image. This phase aligns and
pins the SDK/server versions and moves to an OpenTelemetry-native data model.

## Telemetry contract

Use stable names because dashboards and evaluations depend on them:

| Operation | Trace/observation name | Type |
| --- | --- | --- |
| Public chat request | `chat.request` | agent/root |
| Direct model call | `llm.generate` | generation |
| Coordinator run | `agent.coordinator` | agent |
| Specialist run | `agent.<role>` | agent |
| Tool execution | `tool.<name>` | tool |
| Retrieval | `rag.retrieve` | retriever |
| Rerank | `rag.rerank` | span |
| File ingestion | `ingest.document` | span/root |
| Chunk embedding batch | `llm.embed` | embedding |
| Model activation | `model.activate` | span/root |
| Evaluation case | `eval.case` | evaluator/root |

Common metadata: `service_version`, `environment`, `request_id`, `session_id`,
`profile_id`, provider, provider model, workflow, agent role, release, and trace
schema version. IDs are trace/log fields, never Prometheus labels.

## P4-T1: Establish OpenTelemetry and Langfuse v4 tracing

Depends on: P0-T1, P0-T4
Primary files: `api/observability.py`, dependency lock, settings, trace tests

### Scope

- Replace broad exception swallowing with a telemetry facade that records
  disabled/degraded state without breaking user requests.
- Configure the pinned Langfuse Python SDK/OpenTelemetry exporter explicitly,
  including environment and service/release attributes.
- Preserve a no-op backend and add an in-memory test exporter.
- Generate or accept valid trace/span IDs and propagate context across threadpool
  and async boundaries.

### Acceptance criteria

- One request produces one root trace with correctly nested observations.
- Telemetry backend failure does not fail chat and is visible in health details
  and logs.
- Tests assert spans using the in-memory exporter, not a running Langfuse server.
- SDK and server compatibility follows the official matrix.

### Required verification

- Trace tree unit tests and one Langfuse integration smoke test.

References: [Langfuse SDK overview](https://langfuse.com/docs/observability/sdk/overview)
and [compatibility matrix](https://langfuse.com/docs/compatibility).

## P4-T2: Instrument gateway and model providers

Depends on: P1-T2, P4-T1
Primary files: gateway, provider adapters, telemetry mapping, tests

### Scope

- Trace request parsing, queue time, generation, first token, streaming finish,
  provider errors, model/profile, token counts, and Ollama timing fields.
- Record time-to-first-token from real streaming events.
- Add semantic attributes compatible with current OpenTelemetry GenAI guidance
  where stable, while retaining repository names for dashboards.

### Acceptance criteria

- Streaming and non-streaming calls record duration and token usage once.
- Cancellation and client disconnect set correct span status and counters.
- Prompts/responses are absent unless content capture is explicitly enabled.

### Required verification

- In-memory span assertions for success, timeout, cancellation, and provider error.

## P4-T3: Instrument RAG and ingestion

Depends on: P2-T3 through P2-T7, P4-T1
Parallel-safe with: P4-T2, P4-T4
Primary files: retrieval/ingestion services, telemetry mapping, tests

### Scope

- Trace embedding, dense/sparse retrieval legs, fusion, reranking, filtering,
  context assembly, Qdrant operations, ingestion batches, and index migration.
- Record counts, durations, profile/index versions, no-hit reason, and aggregate
  score distributions without raw text by default.

### Acceptance criteria

- A RAG trace explains candidate counts through final context selection.
- Ingestion trace groups one document and child embedding batches correctly.
- Index activation traces include old/new aliases and outcome, not secrets/content.

### Required verification

- Trace-tree tests for hit, no-hit, failed batch/resume, and migration rollback.

## P4-T4: Instrument agent workflows and tools

Depends on: P3-T3, P3-T8, P4-T1
Parallel-safe with: P4-T2, P4-T3
Primary files: agent runtime adapters, tool policy, telemetry mapping, tests

### Scope

- Emit coordinator/specialist/tool observations with stable role, trajectory,
  handoff, retry, timeout, and budget metadata.
- Ensure ADK auto-instrumentation and repository instrumentation do not duplicate
  generation/tool observations.
- Attach evaluation-safe trajectory summaries to the root trace.

### Acceptance criteria

- A multi-agent request is readable as one nested trace.
- Tool errors and budget exhaustion have explicit statuses.
- A test asserts exactly one generation observation per provider call.

### Required verification

- In-memory trace tests for each canonical workflow and duplicate detection.

## P4-T5: Add Prometheus metrics

Depends on: P4-T2 through P4-T4
Primary files: new metrics module, `/metrics` endpoint, tests, Compose config

### Scope

- Add counters/histograms/gauges using a `llm_rag_` prefix and base units.
- Cover HTTP, model, RAG, agent/tool, ingestion, index, and registry operations.
- Add process metrics and optional GPU/Ollama exporter inputs in Phase 5.
- Pre-initialize bounded label combinations where practical.

### Required metrics

```text
llm_rag_http_requests_total{route,method,status_class}
llm_rag_http_request_duration_seconds{route,method}
llm_rag_model_requests_total{provider,model,role,outcome}
llm_rag_model_request_duration_seconds{provider,model,role}
llm_rag_model_time_to_first_token_seconds{provider,model,role}
llm_rag_model_input_tokens_total{provider,model,role}
llm_rag_model_output_tokens_total{provider,model,role}
llm_rag_model_output_tokens_per_second{provider,model,role}
llm_rag_model_load_duration_seconds{provider,model}
llm_rag_rag_requests_total{profile,outcome,no_hit_reason}
llm_rag_rag_stage_duration_seconds{profile,stage}
llm_rag_rag_candidates{profile,stage}
llm_rag_agent_runs_total{workflow,outcome}
llm_rag_agent_handoffs_total{from_role,to_role}
llm_rag_tool_calls_total{tool,outcome}
llm_rag_ingestion_jobs_total{outcome}
llm_rag_ingestion_queue_depth
llm_rag_index_documents{index_version}
llm_rag_active_profile_info{profile}
```

### Acceptance criteria

- No metric label can grow with request, session, user, query, document, trace,
  exception message, or arbitrary model input.
- Histograms have reviewed buckets based on expected local latency ranges.
- `/metrics` can be bound to an internal network or protected separately.
- Unit tests assert metric increments and absence of forbidden labels.

### Required verification

- Prometheus exposition parser test and a cardinality review checklist.

References: [Prometheus instrumentation](https://prometheus.io/docs/practices/instrumentation/)
and [metric naming](https://prometheus.io/docs/practices/naming/).

## P4-T6: Add correlated structured logging and redaction

Depends on: P4-T1
Parallel-safe with: P4-T2 through P4-T5
Primary files: logging configuration/middleware, redaction tests

### Scope

- Emit JSON logs with timestamp, level, service/version, request ID, trace/span
  IDs, operation, outcome, duration, and stable error category.
- Centralize recursive redaction for authorization headers, provider keys,
  Langfuse keys, cookies, prompt/document content, and configured patterns.
- Sanitize exceptions before returning them through APIs.

### Acceptance criteria

- A request's logs link to its trace ID.
- Secret fixtures never appear in logs, traces, metrics, or API errors.
- Redaction handles nested dict/list/model objects and common header casing.

### Required verification

- Captured-log tests with a seeded secret corpus.

## P4-T7: Align and harden self-hosted Langfuse Compose

Depends on: P4-T1
Parallel-safe with: P4-T2 through P4-T6
Primary files: `docker-compose.langfuse.yml`, `.env.example`, runbook

### Scope

- Move the current v3 server overlay to a pinned compatible Langfuse v4 release
  and pin Postgres, ClickHouse, Redis/Valkey, and MinIO images.
- Remove usable default credentials. Add startup validation and documented secret
  generation for local development.
- Add health/readiness checks, UTC validation, persistent volumes, resource
  guidance, and backup/restore notes.

### Acceptance criteria

- Fresh local startup initializes one project and receives a test trace.
- `docker compose config` contains no committed real or usable demo secrets.
- Restart preserves traces; incompatible timezone configuration fails clearly.

### Required verification

- Compose validation, clean-volume smoke test, restart persistence test.

Reference: [Langfuse self-hosting architecture](https://langfuse.com/self-hosting).

## Phase exit gate

- Every canonical request yields a non-duplicated trace tree.
- Prometheus exposes bounded, documented metrics.
- Structured logs correlate with traces and pass secret-leak tests.
- Langfuse versions are compatible, pinned, and locally restartable.
