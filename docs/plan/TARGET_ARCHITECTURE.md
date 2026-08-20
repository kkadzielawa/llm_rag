# Target Architecture

## Design principles

1. Local-first is a runtime property, not a marketing label. `OFFLINE_MODE=true`
   must prevent remote inference, remote telemetry, and web calls.
2. Model choice is configuration. Business logic depends on capabilities and
   typed interfaces, not an Ollama model name.
3. Generation and embedding swaps are different operations. Generation swaps
   can be immediate; embedding swaps require re-indexing and validation.
4. Agents decide uncertain work. Deterministic code owns fixed sequencing,
   authorization, retries, resource limits, and state transitions.
5. Traces explain one request; metrics explain aggregate behavior; evaluations
   explain whether behavior is good.

## Component view

```mermaid
flowchart LR
    UI[Open WebUI or API client] --> API[FastAPI gateway]
    API --> MR[Model registry and request router]
    API --> AR[AgentRuntime port]
    API --> ING[Ingestion job service]

    MR --> OP[Ollama provider]
    MR -. optional .-> RP[Remote OpenAI-compatible provider]

    AR --> CO[Coordinator]
    CO --> KA[Knowledge agent]
    CO --> DA[Document agent]
    CO -. online only .-> WA[Web research agent]
    CO --> VA[Verification agent]

    KA --> RET[Retrieval service]
    DA --> RET
    ING --> EMB[Embedding provider]
    RET --> EMB
    EMB --> OP
    ING --> QD[(Qdrant versioned collections)]
    RET --> QD

    API --> OT[Telemetry facade / OpenTelemetry]
    AR --> OT
    RET --> OT
    ING --> OT
    OT --> LF[Langfuse]
    OT --> PROM[Prometheus]
    API --> LOG[Structured logs]
    PROM --> GF[Grafana dashboards]
    GF -. trace link .-> LF
```

## Runtime boundaries

### Model provider

Application code should depend on these concepts, with exact names finalized in
Phase 1:

```python
class ChatProvider(Protocol):
    async def list_models(self) -> list[ModelDescriptor]: ...
    async def chat(self, request: ChatRequest) -> ChatResult: ...
    async def stream_chat(self, request: ChatRequest) -> AsyncIterator[ChatEvent]: ...
    async def warm(self, model_id: str) -> ModelHealth: ...

class EmbeddingProvider(Protocol):
    async def describe(self, model_id: str) -> EmbeddingDescriptor: ...
    async def embed(self, model_id: str, texts: list[str]) -> EmbeddingBatch: ...
```

`ChatResult` and final `ChatEvent` records carry provider usage fields such as
input tokens, output tokens, load time, prompt-evaluation time, generation time,
finish reason, and provider model ID. Unsupported fields are `None`, not zero.

### Model profiles

A versioned configuration file maps stable roles to provider models:

```yaml
profiles:
  local-balanced:
    provider: ollama
    chat_model: qwen2.5:7b
    orchestrator_model: qwen2.5:7b
    verifier_model: qwen2.5:7b
    embedding_model: nomic-embed-text:latest
    reranker: flashrank/ms-marco-MiniLM-L-12-v2
    required_capabilities: [chat, tools]
```

The active profile is an immutable snapshot for each request. Runtime activation
validates model presence, required capabilities, context length, and embedding
index compatibility before changing the active pointer.

### Agent runtime

The gateway depends on an internal interface rather than directly on Google ADK:

```python
class AgentRuntime(Protocol):
    async def run(self, request: AgentRequest) -> AgentResult: ...
    async def stream(self, request: AgentRequest) -> AsyncIterator[AgentEvent]: ...
```

`AgentEvent` has a stable schema for `run_started`, `agent_started`,
`agent_finished`, `tool_started`, `tool_finished`, `content_delta`, `warning`,
`error`, and `run_finished`. ADK events are translated at the adapter boundary.

### Retrieval service

Retrieval is a deterministic service callable by the API and agents. It owns:

- query embedding and dense/sparse candidate retrieval;
- metadata filters and tenant/collection boundaries;
- fusion, reranking, deduplication, and score thresholds;
- stable source/chunk citations and retrieval diagnostics;
- no-hit behavior and bounded context assembly.

It does not generate answers or choose which agent should run.

### Telemetry facade

Business code emits stable domain events through one facade. The facade maps
them to OpenTelemetry/Langfuse spans, Prometheus metrics, and correlated logs.
Provider or framework SDK objects must not escape this module.

## Agent responsibilities

| Agent | Owns | Allowed tools | Must not own |
| --- | --- | --- | --- |
| Coordinator | classify intent, select workflow, synthesize handoffs | agent transfer/delegation only | raw Qdrant or filesystem access |
| Knowledge | answer factual questions from indexed knowledge | retrieval service | web search or arbitrary file reads |
| Document | summarize/compare explicitly selected local documents | document catalog/read and retrieval | choosing newest file implicitly |
| Web research | gather current external evidence when online and requested | web search/fetch with allowlist and limits | local document access or final policy decisions |
| Verification | check claim support, citation coverage, and answer constraints | retrieved evidence and draft answer | adding unsupported facts or doing open-ended research |

The default path should not invoke every agent. Simple chat uses direct chat;
internal knowledge questions use Knowledge plus conditional Verification; only
current/external questions use Web research, and only when offline mode permits.

## Hot-swap behavior

### Generation models

1. Admin requests activation of a profile or role override.
2. Registry verifies the model is installed and capability-compatible.
3. Runtime warms the candidate and runs a small health/tool-call probe.
4. Registry atomically replaces the active profile pointer.
5. New requests use the candidate; in-flight requests keep the old snapshot.
6. Failure leaves the previous profile active and records an audit event.

### Embedding models

1. Create a versioned target collection such as `knowledge_v003` with the new
   vector schema and metadata describing model, dimensions, chunker, and corpus.
2. Re-index documents in resumable batches while reads continue through the
   stable `knowledge_active` alias.
3. Run retrieval evaluation against the target collection.
4. Atomically move the alias only if integrity and quality thresholds pass.
5. Retain the prior collection for a configurable rollback window.

Never change `RAG_VECTOR_SIZE` against an existing unnamed-vector collection.

## Deployment profiles

- `core`: Ollama, Qdrant, API, Open WebUI. No internet dependency.
- `observability`: core plus Langfuse and its datastores.
- `monitoring`: core plus Prometheus, Grafana, and GPU/system exporters.
- `full`: all local components. Web search remains controlled by configuration.

Compose profiles should allow low-resource development without forcing the full
Langfuse/Postgres/ClickHouse/Redis/MinIO stack to start.

## Data and API contracts

- Public chat remains OpenAI-compatible, including correct streaming finish
  chunks and usage where supported.
- Management endpoints live under `/admin/v1`, require an admin token, and are
  absent or return `404` when management is disabled.
- Evaluation and dashboard APIs expose aggregates only. Raw prompt or document
  content is available solely through authorized trace views when capture is on.
- Every persisted index records `schema_version`, `embedding_model`,
  `embedding_dimensions`, `chunker_version`, and `created_at`.

## Definition of done

The architecture is achieved when the Phase 7 offline acceptance test passes,
the active generation profile can switch during load without request failures,
an embedding migration can roll forward and back through aliases, specialist
agent trajectories pass the evaluation suite, and Grafana panels link a failing
aggregate to an authorized Langfuse trace search.
