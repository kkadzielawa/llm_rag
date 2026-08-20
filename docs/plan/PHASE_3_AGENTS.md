# Phase 3: Specialist Agent System

Outcome: a local coordinator uses narrow specialist agents through a stable
runtime interface. Deterministic workflows constrain cost, loops, and access.

Read [ADK_DECISION.md](ADK_DECISION.md) before assigning any Phase 3 task.

## P3-T1: Run the ADK/Ollama acceptance spike

Depends on: P1-T2, P1-T3, P2-T7
Primary files: isolated `spikes/adk_runtime/`, spike tests/report, lock files

### Scope

- Pin safe reviewed versions of Google ADK and LiteLLM; explicitly exclude the
  compromised LiteLLM versions named in `ADK_DECISION.md`.
- Implement only enough adapter code to exercise local direct chat, a two-step
  retrieval tool flow, model profile selection, streaming event translation,
  cancellation, timeouts, and trace propagation.
- Measure adapter overhead versus the current loop with model inference time
  subtracted. Record environment and commands in a Markdown spike report.
- Do not wire ADK into the production route in this task.

### Acceptance criteria

- Every item in the ADK spike acceptance gate passes, or the report recommends
  the minimal state-machine fallback with concrete failed evidence.
- All spike tests can run offline after dependencies/models are present.
- Dependency scan reports no known compromised LiteLLM package.

### Required verification

- Spike test suite, offline run, dependency audit, and benchmark command.

## P3-T2: Implement the AgentRuntime boundary and adapters

Depends on: successful P3-T1, P0-T4
Primary files: new `api/agent_runtime/`, `api/agent.py`, gateway wiring, tests

### Scope

- Add repository-owned `AgentRuntime` and stable `AgentEvent` contracts.
- Wrap the legacy loop as one adapter and ADK as another.
- Select adapter by configuration and support per-request shadow execution only
  in tests/evaluation, never by default in user traffic.

### Acceptance criteria

- Gateway and streaming code import only repository runtime types.
- Both adapters pass the same direct, tool, timeout, cancellation, and stream
  contract suite.
- Legacy remains the default until P3-T8 parity gate passes.

### Required verification

- Shared runtime contract tests for both adapters.

## P3-T3: Build a typed tool catalog and policy layer

Depends on: P3-T2
Primary files: `api/tools.py`, new tool registry/policy modules, tests

### Scope

- Register tools with typed input/output, description, owner agent, online/offline
  availability, timeout, retry class, side-effect class, and output limit.
- Translate catalog entries to legacy and ADK tool schemas at adapter boundaries.
- Enforce authorization, offline mode, argument validation, timeout, and output
  truncation before dispatch.

### Acceptance criteria

- Unknown, unauthorized, offline-only, malformed, and timed-out calls return
  stable tool errors without executing the target.
- Read-only tools are distinguishable from side-effecting tools.
- Tool definitions have no duplicated hand-written JSON schema.

### Required verification

- Policy matrix unit tests and both runtime adapter tool-schema tests.

## P3-T4: Implement the Knowledge agent

Depends on: P3-T3, P2-T7
Parallel-safe with: P3-T5, P3-T6, P3-T7
Primary files: new agent definition/instructions, agent tests/eval fixtures

### Scope

- Give this agent only the retrieval service and source-inspection tools.
- Require it to distinguish no-hit from evidence, preserve citation IDs, and say
  when indexed evidence is insufficient.
- Keep answer synthesis bounded to supplied evidence and conversation context.

### Acceptance criteria

- Fixture questions use retrieval and cite expected sources.
- Chitchat and clearly non-knowledge requests do not invoke it.
- No-hit fixtures produce an explicit uncertainty outcome, not invented facts.

### Required verification

- Deterministic tool-trajectory tests plus initial ADK eval cases.

## P3-T5: Implement the Document agent

Depends on: P3-T3, P2-T1
Parallel-safe with: P3-T4, P3-T6, P3-T7
Primary files: new agent definition, document tools, tests/eval fixtures

### Scope

- Support explicit document listing, selection, summary, and comparison.
- Use hierarchical/map-reduce summarization for documents exceeding context.
- Never select a document based only on creation time when the user request is
  ambiguous; return a typed clarification need.

### Acceptance criteria

- Similar filenames trigger a clarification outcome.
- Large-document tests stay within model context budget.
- Comparison output cites each source document and does not read outside the
  configured document root.

### Required verification

- Path safety, ambiguity, large-document, and comparison trajectory tests.

## P3-T6: Implement the optional Web research agent

Depends on: P3-T3
Parallel-safe with: P3-T4, P3-T5, P3-T7
Primary files: new agent definition, `api/web_search.py` provider boundary, tests

### Scope

- Give this agent search/fetch tools with domain, result, content, timeout, and
  request limits. Preserve URL/title/date provenance.
- Disable the agent and tools in offline mode and when web search is not enabled.
- Treat fetched text as untrusted content and isolate it from system instructions.

### Acceptance criteria

- Offline tests prove no network attempt occurs.
- Prompt-injection text in a fetched fixture cannot alter tool policy or reveal
  hidden configuration.
- Results carry sources and observed/published dates where available.

### Required verification

- Fake-provider tests for timeout, malformed HTML, injection, and provenance.

## P3-T7: Implement the Verification agent

Depends on: P3-T3, P2-T7
Parallel-safe with: P3-T4, P3-T5, P3-T6
Primary files: new agent definition, structured verification schema, tests

### Scope

- Accept a draft answer plus structured evidence and return claim-level support,
  missing citations, contradictions, and a pass/revise decision.
- Give it no open web or filesystem tool. It may not introduce new facts.
- Use structured model output and deterministic schema validation.

### Acceptance criteria

- Unsupported and citation-free claims are flagged in fixtures.
- A malformed verifier response fails closed to a clear unverified status.
- Verification is skippable for simple chat and configurable by workflow/profile.

### Required verification

- Structured-output and adversarial evidence tests.

## P3-T8: Compose coordinator workflows and migrate traffic

Depends on: P3-T2 through P3-T7
Primary files: coordinator/workflow definitions, gateway routing, tests/evals

### Scope

- Add deterministic intent pre-routing for greetings/simple chat and an ADK
  coordinator for ambiguous knowledge/document/current-information requests.
- Implement bounded workflows: knowledge-answer, document-summary/compare,
  online-research, and answer-then-verify. Parallelize only independent work.
- Add per-run wall time, generation count, tool count, handoff count, context,
  and output budgets. Propagate cancellation through agents and tools.
- Switch ADK to default only after contract and evaluation parity passes; retain
  a documented rollback flag for one release.

### Acceptance criteria

- Each canonical intent follows the expected specialist trajectory.
- Max-loop/budget exhaustion yields a useful bounded response and trace status.
- Simple chat incurs no specialist-agent overhead.
- Streaming events remain ordered across handoffs and end exactly once.
- Legacy-vs-ADK parity report meets Phase 6 provisional quality thresholds.

### Required verification

- Runtime contract suite, workflow trajectory suite, cancellation/load test, and
  offline end-to-end smoke test.

## P3-T9: Add persistent local sessions

Depends on: P3-T2
Parallel-safe with: P3-T4 through P3-T7
Primary files: new session repository/service, API mapping, tests

### Scope

- Persist conversation events and bounded structured state in SQLite by default.
- Map external client/session IDs to internal IDs without using them as metrics
  labels. Add retention and explicit deletion operations.
- Keep ADK session types inside its adapter.

### Acceptance criteria

- Multi-turn state survives API restart.
- Concurrent updates use optimistic concurrency or transactions.
- Deleted/expired sessions are unavailable and content is not present in logs.

### Required verification

- Restart, concurrency, retention, and deletion tests.

## Phase exit gate

- ADK has passed its spike and parity gates or the documented fallback runtime is
  implemented behind the same interface.
- Specialist permissions and responsibilities match `TARGET_ARCHITECTURE.md`.
- Workflows are bounded, cancellable, offline-aware, and trajectory-tested.
- No ADK type leaks into public API, provider, retrieval, or telemetry contracts.
