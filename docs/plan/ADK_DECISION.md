# Agent Runtime Decision: Google ADK Behind an Adapter

Status: proposed, gated by Phase 3 spike
Decision date: 2026-08-19

## Decision

Use Google Agent Development Kit (ADK) for specialist-agent orchestration only
after task P3-T1 passes. Keep it behind the repository-owned `AgentRuntime`
interface so the public API, retrieval service, model providers, telemetry, and
evaluation datasets do not depend on ADK types.

Retain the current agent loop as a temporary fallback through Phase 3. Remove it
only after parity tests cover synchronous chat, streaming, tool calls, timeouts,
session continuity, and trace propagation.

## Why ADK is a fit

- It supports LLM agents plus deterministic sequential, parallel, and loop
  workflows, which matches the desired coordinator/specialist design.
- It supports local Ollama through the LiteLLM `ollama_chat` connector and can
  also address other providers, helping model portability.
- Its evaluation tooling covers tool trajectory, answer quality, hallucination,
  safety, and multi-turn task behavior.
- Its callbacks and event model provide integration points for repository-owned
  telemetry and streaming adapters.
- It is open source and can run locally; managed Google services are not required
  for the proposed runtime.

References:

- [ADK overview](https://adk.dev/)
- [ADK agents](https://github.com/google/adk-docs/blob/main/docs/agents/index.md)
- [ADK workflows](https://github.com/google/adk-docs/blob/main/docs/workflows/index.md)
- [ADK with Ollama](https://adk.dev/agents/models/ollama/)
- [ADK evaluation](https://adk.dev/evaluate/)

## Conditions and risks

### LiteLLM dependency risk

The current ADK LiteLLM documentation reports unauthorized packages in LiteLLM
versions `1.82.7` and `1.82.8` published in March 2026. The implementation must:

- never install those versions;
- pin ADK and LiteLLM exactly with hashes in the lock file;
- run dependency and image scanning in CI;
- document key rotation if a compromised version was ever installed;
- prefer a repository-owned model-provider interface outside the ADK adapter.

Source: [ADK LiteLLM connector and advisory](https://adk.dev/agents/models/litellm/).

### Framework churn

ADK is evolving quickly. Framework-native session, memory, deployment, UI, and
model types must remain inside `api/agent_runtime/adk/`. Stable repository types
live one layer above. Upgrades require adapter contract and trajectory tests.

### Local model quality

Tool use differs materially across small local models. A model being installed
does not make it agent-capable. Profile activation must run a tool-call probe,
and promotion must pass Phase 6 trajectory tests. ADK's Ollama documentation
specifically requires a tool-capable model and recommends `ollama_chat` rather
than the `ollama` provider to avoid context and looping problems.

### Observability duplication

ADK and Langfuse can both instrument model calls. Use one repository-owned
OpenTelemetry/Langfuse integration path and verify that a generation produces
one generation observation, not duplicate nested records.

## Spike acceptance gate

P3-T1 must demonstrate all of the following in a disposable branch or isolated
module before production migration begins:

1. The currently configured Ollama model completes a direct answer and a
   two-step tool-call flow through ADK.
2. A second installed tool-capable model can be selected through the same
   repository model profile contract without changing agent definitions.
3. The adapter emits ordered repository `AgentEvent` records for streaming.
4. Cancellation, timeout, malformed tool arguments, and maximum-loop behavior
   terminate predictably.
5. One request ID correlates gateway, agent, tool, retrieval, and generation
   spans in Langfuse without duplicate generations.
6. The spike runs with internet access disabled after dependencies and models
   are present.
7. Median latency overhead versus the legacy loop is measured and documented;
   a default acceptance threshold of 10% excludes model inference time.

If the gate fails, keep the `AgentRuntime` interface and implement the same
specialist workflows with a minimal repository-owned state machine. The rest of
the roadmap remains unchanged.

## Deliberate non-decisions

- Do not use an agent for ingestion, chunking, authorization, profile activation,
  retries, or collection migration. These are deterministic operations.
- Do not expose the ADK development UI as the product UI.
- Do not adopt ADK's managed cloud services in the default standalone profile.
- Do not make every user request multi-agent; route simple requests directly.
