# Phase 7: Standalone Release Hardening

Outcome: the complete stack is secure by default, recoverable, resource-aware,
and proven to work on a fresh offline machine after artifact preparation.

## P7-T1: Pin and verify the complete software supply chain

Depends on: all dependency-adding tasks
Primary files: lock files, Dockerfiles, Compose files, CI/security docs

### Scope

- Pin Python packages with hashes and container images by reviewed version/digest.
- Generate SBOMs for the API image and full Compose release.
- Scan packages/images in CI and define time-bounded exception handling.
- Confirm excluded LiteLLM compromise versions cannot resolve transitively.

### Acceptance criteria

- Rebuild uses identical dependency/image identities.
- Critical/high findings fail release unless an owner, mitigation, and expiry are
  documented.
- SBOM and provenance artifacts are attached to a release build.

### Required verification

- Clean build, lock verification, dependency/image scans, SBOM generation.

## P7-T2: Harden authentication and network exposure

Depends on: P1-T5, P2-T2, P4-T7, P5-T1
Primary files: API auth/settings, Compose networks/ports, security tests/runbook

### Scope

- Require generated secrets for WebUI, admin API, Langfuse, Grafana, databases,
  and object storage; remove replacement/demo defaults.
- Bind internal services to Compose networks and avoid host-publishing Qdrant,
  databases, Redis, ClickHouse, MinIO, Prometheus, and exporters by default.
- Add configurable CORS, request size limits, rate/concurrency limits, and secure
  headers appropriate to local deployment.

### Acceptance criteria

- Default host exposure is limited to documented UI/API ports.
- Startup fails on known placeholder/short secrets in non-development mode.
- Unauthorized users cannot ingest, migrate indexes, activate models, inspect
  raw traces, or view operational dashboards.

### Required verification

- Port/network inspection and authorization matrix tests.

## P7-T3: Make readiness and degradation truthful

Depends on: P1-T4, P2-T4, P4-T1
Primary files: health service/endpoints, Compose health checks, tests

### Scope

- Separate liveness, readiness, and detailed authenticated diagnostics.
- Readiness checks active model/profile capability, embedding/index compatibility,
  Qdrant alias, session/job stores, and required local dependencies.
- Treat optional Web, Langfuse, Prometheus, and Grafana failures as degraded, not
  unready, unless the selected deployment profile requires them.

### Acceptance criteria

- Health responses identify stable categories without leaking credentials/paths.
- Compose dependency conditions match actual readiness.
- API does not report ready with a missing active chat model or incompatible index.

### Required verification

- Dependency failure matrix and recovery tests.

## P7-T4: Add backpressure and graceful lifecycle behavior

Depends on: P2-T2, P3-T8, P4-T5
Primary files: API lifecycle, worker/provider limits, tests/load scenarios

### Scope

- Add bounded queues/semaphores for generation, embedding, reranking, and tools.
- Return explicit overload/retry responses rather than growing memory unbounded.
- On shutdown, stop acceptance, cancel or finish within a deadline, persist job
  state, flush telemetry, close stores, and stop watchers.

### Acceptance criteria

- Load above configured concurrency stays within a measured memory bound.
- Client disconnect cancels downstream work where supported.
- Restart during ingestion or agent work leaves recoverable state.

### Required verification

- Concurrency/overload, disconnect, SIGTERM, and restart-recovery tests.

## P7-T5: Implement backup and restore procedures

Depends on: P2-T4, P3-T9, P4-T7, P5-T1
Primary files: backup scripts/config, runbook, restore tests

### Scope

- Back up model/profile registry state, Qdrant snapshots/aliases, source manifests,
  SQLite session/job stores, Grafana configuration, and Langfuse datastores.
- Do not back up downloadable model blobs by default; record exact model digests
  and pull/export instructions.
- Encrypt sensitive backups and define retention for local environments.

### Acceptance criteria

- Restore into empty volumes reproduces active profile/index and representative
  sessions/traces without manual database surgery.
- Partial/invalid backups fail safely with clear diagnostics.
- Recovery point and recovery time are measured in the runbook.

### Required verification

- Automated backup-then-empty-restore integration test using disposable volumes.

## P7-T6: Prove offline and fresh-machine operation

Depends on: all previous implementation tasks
Primary files: offline acceptance script, artifact manifest, release runbook

### Scope

- Add a preparation step that downloads/builds all allowed images, packages,
  model blobs, reranker files, and frontend assets and records hashes.
- Add an offline acceptance script that blocks external network access and starts
  the chosen local profile from prepared artifacts.
- Exercise health, ingestion, RAG answer/citations, all local specialist agents,
  generation model switch, evaluation smoke, Grafana metrics, and Langfuse trace.

### Acceptance criteria

- No runtime DNS or external HTTP attempt occurs in offline mode.
- A fresh supported machine can follow the runbook without hidden developer state.
- The acceptance run produces a machine-readable pass/fail report with versions.

### Required verification

- Run on a clean machine/VM or clean disposable environment with network blocked.

## P7-T7: Finalize operator and developer documentation

Depends on: P7-T1 through P7-T6
Primary files: `README.md`, architecture, configuration reference, runbooks

### Scope

- Document quick start, hardware sizing, profiles, model installation/switching,
  embedding migration/rollback, ingestion, agents, evaluation, dashboards,
  traces, alerts, backup/restore, upgrades, offline prep, and troubleshooting.
- Generate configuration reference from settings metadata where practical.
- Include explicit data/privacy behavior and which features make network calls.

### Acceptance criteria

- Every documented command is executed against the release candidate.
- A reader can distinguish core, observability, monitoring, and full profiles.
- Troubleshooting maps common symptoms to dashboard/trace/runbook evidence.

### Required verification

- Documentation command audit and fresh-user walkthrough.

## P7-T8: Run release qualification and remove migration scaffolding

Depends on: P7-T1 through P7-T7
Primary files: release checklist/report, feature flags, deprecated code

### Scope

- Run unit, integration, offline, evaluation, performance, security, backup, and
  visual dashboard qualification suites.
- Remove the legacy agent adapter only if ADK has been default for one release
  candidate and rollback evidence exists; otherwise retain it with an expiry.
- Remove deprecated environment configuration only after migration diagnostics
  and documentation have shipped.

### Acceptance criteria

- Release report lists exact versions, model digests, hardware, datasets, known
  limits, and every command/result.
- No expired temporary flag, expected-fail contract test, or security exception
  remains without a named owner and new expiry.
- Git status contains only intentional release artifacts.

### Required verification

- Full release checklist and a second clean offline acceptance run.

## Final acceptance scenario

1. Start `core`, `observability`, and `monitoring` from clean prepared artifacts.
2. Confirm truthful readiness and no unexpected host ports.
3. Ingest the test corpus and observe job/index progress in Grafana/Langfuse.
4. Ask exact, semantic, multi-document, no-answer, and adversarial questions.
5. Confirm expected specialist trajectories, citations, and verification outcomes.
6. Switch to a second generation profile during concurrent requests and confirm
   no failed/internally mixed request.
7. Build a new embedding index, reject one failed quality gate, then approve,
   activate, and roll back a passing index.
8. Run evaluation and benchmark smoke suites and inspect dashboard comparison.
9. Restart the stack and confirm profiles, index alias, jobs, sessions, traces,
   dashboards, and metrics recover as designed.
10. Block network access and repeat the offline smoke path.

The repository reaches the stated ideal only when all ten steps pass from a
clean environment using the documented commands.
