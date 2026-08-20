# Phase 5: Visual Performance Dashboard

Outcome: a provisioned Grafana experience shows whether the local LLM stack is
healthy, fast, and useful, with links to Langfuse for request-level diagnosis.

Grafana is the operational dashboard; Langfuse remains the trace, prompt,
evaluation, and individual-run interface. Do not build a bespoke frontend until
these provisioned dashboards demonstrate a missing workflow.

## Dashboard information architecture

### Dashboard A: System overview

Audience: operator or developer asking "is it working?"

| Row | Panels |
| --- | --- |
| Status | active profile, API/Ollama/Qdrant/Langfuse up, loaded models, ingestion queue |
| Traffic | requests/min, success rate, concurrent requests, p50/p95/p99 latency |
| Generation | TTFT, output tokens/sec, prompt/output tokens, model load time, failures |
| RAG | query rate, hit/no-hit rate, p95 retrieval/rerank time, candidates selected |
| Agents | runs by workflow, handoffs/run, tool failures, budget/timeouts |
| Capacity | GPU utilization/VRAM, CPU, RAM, disk, Qdrant collection size |

### Dashboard B: Model comparison

Audience: owner choosing or hot-swapping a profile.

- Variables: time range, environment, provider, model, role, profile, release.
- Side-by-side request volume, p50/p95 TTFT, p50/p95 end-to-end latency,
  tokens/sec, input/output tokens, error rate, cold-load rate, agent success,
  retrieval-grounded answer score, and benchmark/evaluation scores.
- Annotate model activation events and application releases.
- Show "insufficient sample" instead of ranking models below a configurable count.

### Dashboard C: RAG quality and ingestion

Audience: developer tuning indexing and retrieval.

- Online hit/no-hit rate and no-hit reasons.
- Dense/sparse/fused/reranked candidate counts and stage latency.
- Score distributions by retrieval profile, never mixed across incompatible
  model/profile versions.
- Offline Recall@K, MRR, nDCG, citation precision/recall, groundedness, and answer
  relevance from Phase 6 runs.
- Documents/chunks by active index, ingestion throughput, queue depth, failures,
  index build progress, active alias, and last successful migration.

### Dashboard D: Agent operations

Audience: developer debugging task delegation.

- Runs and success by workflow; p50/p95 duration.
- Specialist selection and handoff matrix.
- Loops, generations, tools, and context use per run as distributions.
- Tool calls/error/timeout by tool.
- Budget exhaustion and cancellation rate.
- Verification pass/revise/unverified rate.
- Data link from panels to a filtered Langfuse observations/traces view.

## P5-T1: Provision Prometheus and Grafana

Depends on: P4-T5
Primary files: monitoring Compose overlay, Prometheus config, Grafana provisioning

### Scope

- Add an optional `monitoring` Compose profile/overlay with pinned Prometheus and
  Grafana images, persistent volumes, health checks, and internal scrape network.
- Provision the Prometheus data source and dashboard folder from versioned files.
- Add host/GPU metrics using a reviewed exporter that works with the existing
  NVIDIA Docker requirement. Keep GPU support optional for CPU-only development.

### Acceptance criteria

- `docker compose ... config` validates and Grafana starts with no manual clicks.
- API metrics appear within two scrape intervals.
- Grafana has no default admin password in committed configuration.
- Core runtime remains startable without monitoring services.

### Required verification

- Clean-volume startup, health checks, scrape target check, restart persistence.

Reference: [Grafana with Prometheus](https://grafana.com/docs/grafana/latest/fundamentals/getting-started/first-dashboards/get-started-grafana-prometheus/).

## P5-T2: Build the System overview dashboard

Depends on: P5-T1
Parallel-safe with: P5-T3, P5-T4, P5-T5
Primary files: provisioned dashboard JSON/source, dashboard tests/screenshots

### Scope

- Implement Dashboard A exactly as described above.
- Use compact status tiles, time-series charts, histograms, and tables appropriate
  to the data; avoid decorative panels.
- Include clear units, legends, thresholds, empty states, and data freshness.

### Acceptance criteria

- A seeded healthy run, provider failure, RAG no-hit, and ingestion backlog are
  visually distinguishable.
- Panels use rates for counters and histogram quantiles correctly.
- No panel query groups by a forbidden high-cardinality label.

### Required verification

- Import/provision test, PromQL lint/query test, and desktop screenshot review.

## P5-T3: Build the Model comparison dashboard

Depends on: P5-T1
Parallel-safe with: P5-T2, P5-T4, P5-T5

### Scope

- Implement Dashboard B with variables and profile activation annotations.
- Use operational metrics immediately and reserve clearly marked panels for
  Phase 6 evaluation metrics; P6-T7 wires those panels after evaluation lands.
- Provide a table suitable for deciding whether to promote a model/profile.

### Acceptance criteria

- Selecting two models makes latency, throughput, error, and quality differences
  directly comparable over the same time window.
- Low-sample models are never presented as definitively better.
- Activation annotation contains profile/model and outcome but no user/secret.

### Required verification

- Seed two model series and verify filters, empty state, and annotations.

## P5-T4: Build the RAG quality dashboard

Depends on: P5-T1, P4-T3
Parallel-safe with: P5-T2, P5-T3, P5-T5

### Scope

- Implement Dashboard C. Separate online operational signals from offline quality
  metrics visually and label their evaluation dataset/version.
- Add index/profile filters and migration annotations.

### Acceptance criteria

- Operators can identify whether a quality regression came from retrieval,
  reranking, ingestion freshness, or model answer quality.
- Scores from different retrieval profiles are not aggregated without grouping.
- Index build/alias state matches the management API.

### Required verification

- Seed hit/no-hit, failed ingestion, and index migration scenarios.

## P5-T5: Build the Agent operations dashboard

Depends on: P5-T1, P4-T4
Parallel-safe with: P5-T2, P5-T3, P5-T4

### Scope

- Implement Dashboard D with workflow and role filters.
- Add bounded-cardinality handoff matrix and tool table.
- Configure links to Langfuse filtered by time, environment, release, operation,
  profile, and model. Do not put trace IDs in metric labels to create direct links.

### Acceptance criteria

- A loop storm, failing tool, verifier regression, and coordinator misrouting are
  distinguishable from panels.
- Drill-down opens the narrowest feasible Langfuse search for the same interval.
- Dashboard still works when Langfuse is disabled, with a clear unavailable link.

### Required verification

- Seed all four failure patterns and manually verify the filtered drill-down.

## P5-T6: Add recording rules and alerts

Depends on: P5-T2 through P5-T5
Primary files: Prometheus rules, Grafana alert provisioning, runbook/tests

### Scope

- Add recording rules for expensive/common dashboard expressions.
- Add local alerts for API availability, high error rate, sustained p95 latency,
  model unavailability, GPU memory pressure, ingestion backlog/failures, Qdrant
  errors, Langfuse ingestion failure, and agent budget exhaustion.
- Every alert must link to a dashboard and a concise runbook entry.

### Acceptance criteria

- Alerts have a `for` duration and avoid firing on one transient sample.
- Synthetic fixtures test pending, firing, and recovery states.
- Alert labels are bounded and contain no sensitive content.

### Required verification

- `promtool` rule tests plus one end-to-end synthetic alert.

## P5-T7: Perform dashboard visual QA

Depends on: P5-T2 through P5-T6
Primary files: screenshots/QA report, dashboard fixes

### Scope

- Check 1440x900 and 1920x1080 desktop views plus a narrow 768px operator view.
- Verify no clipped legends, unreadable units, overlapping panels, misleading
  colors, broken variables, or unexplained empty states.
- Check keyboard navigation and color contrast for status/error encodings.

### Acceptance criteria

- QA report includes screenshots for healthy, no-data, and degraded states.
- All critical status is conveyed by text/value as well as color.
- Dashboard provisioning is deterministic after fixes.

### Required verification

- Automated or documented browser screenshot pass at all named viewport sizes.

## Phase exit gate

- Grafana is provisioned from source with no manual setup.
- Four dashboards answer health, model, RAG, and agent questions.
- Alerts are tested and link to runbooks.
- Aggregate problems can be narrowed to Langfuse without high-cardinality metrics.
