# Phase 6: Evaluation and Model Promotion

Outcome: retrieval, answers, agent trajectories, and performance are measured on
versioned datasets, and a model/profile cannot become the default by guesswork.

## P6-T1: Create versioned evaluation datasets

Depends on: P2-T7, P3-T8
Primary files: new `evals/datasets/`, schema, validation tests, documentation

### Scope

- Create a small repository-owned corpus and question sets for exact lookup,
  semantic lookup, multi-document synthesis, no-answer, conflicting sources,
  document selection, optional web research, and adversarial prompt injection.
- Record expected source/citation IDs, allowed answer facts, forbidden claims,
  expected/forbidden tools, workflow, and difficulty.
- Split development and held-out sets; version schema and data independently.

### Acceptance criteria

- Initial set contains at least 50 cases with at least 10 no-answer/adversarial
  cases and coverage for every specialist workflow.
- Dataset validator catches missing sources, duplicate IDs, leakage, and invalid
  expected trajectories.
- Fixtures contain no secrets, personal data, or copyrighted bulk content.

### Required verification

- Dataset schema/consistency test and a documented human review.

## P6-T2: Implement retrieval evaluation

Depends on: P6-T1, P2-T5
Primary files: new evaluation runner, report schema, tests

### Scope

- Evaluate Recall@K, precision@K, MRR, nDCG, no-answer accuracy, and retrieval
  stage latency against any index/retrieval profile.
- Produce machine-readable JSON and concise Markdown comparison reports.
- Export aggregate run metrics with dataset, index, retrieval profile, model, and
  release versions.

### Acceptance criteria

- Runner is deterministic for a fixed index/profile and fails on dataset mismatch.
- Reports compare candidate versus baseline and show per-category regressions.
- P2-T4 can consume pass/fail results before alias activation.

### Required verification

- Metric math unit tests with hand-calculated fixtures and one Qdrant run.

## P6-T3: Implement answer and citation evaluation

Depends on: P6-T1, P3-T7
Parallel-safe with: P6-T2
Primary files: evaluation runner/scorers, tests, Langfuse score export

### Scope

- Score groundedness, citation precision/recall, answer relevance/completeness,
  abstention correctness, and contradiction handling.
- Prefer deterministic citation/fact checks where possible. Keep LLM-as-judge
  optional, version its prompt/model, and report judge disagreement/samples.
- Attach scores to Langfuse traces/evaluation runs when enabled.

### Acceptance criteria

- Deterministic checks run fully offline.
- Judge-backed scores cannot silently run on an unapproved remote model.
- Reports separate deterministic and judge-derived metrics.

### Required verification

- Scorer unit tests for fully supported, partially supported, unsupported, and
  correctly abstained answers.

## P6-T4: Implement trajectory and workflow evaluation

Depends on: P6-T1, P3-T8
Parallel-safe with: P6-T2, P6-T3
Primary files: ADK/repository trajectory eval adapters, fixtures, tests

### Scope

- Evaluate specialist choice, required/forbidden tools, ordering, duplicate
  calls, handoffs, loop count, budget compliance, and final workflow outcome.
- Reuse ADK evaluation where it maps cleanly, but normalize results into a
  repository-owned report schema.

### Acceptance criteria

- Each specialist has positive and negative trajectory fixtures.
- A correct answer reached through a prohibited trajectory still fails policy.
- Evaluation works against legacy and ADK runtime adapters during migration.

### Required verification

- Trajectory metric tests and full specialist fixture run.

Reference: [ADK evaluation criteria](https://adk.dev/evaluate/criteria/).

## P6-T5: Implement local performance benchmarking

Depends on: P1-T4, P3-T8
Parallel-safe with: P6-T2 through P6-T4
Primary files: benchmark harness, scenario/config schema, reports

### Scope

- Benchmark cold/warm load, TTFT, prompt processing, output tokens/sec,
  end-to-end p50/p95/p99, error rate, concurrent throughput, VRAM, and agent/RAG
  stage overhead for selected profiles.
- Control prompt set, output cap, context size, concurrency, repetitions, warmup,
  hardware metadata, and random seed.
- Never mix results from different hardware or benchmark schema versions.

### Acceptance criteria

- Benchmark report contains hardware, software/image, model digest, quantization,
  profile, dataset, and run configuration.
- Cold and warm measurements are separate.
- A smoke mode completes quickly; a full mode provides stable comparison samples.

### Required verification

- Harness unit tests with fake timing and one documented local-model smoke run.

## P6-T6: Add profile promotion gates

Depends on: P6-T2 through P6-T5, P1-T5
Primary files: promotion policy/config, model registry/admin API, CI workflow

### Scope

- Define baseline-relative and absolute thresholds for retrieval quality, answer
  grounding/citations, trajectory success, p95 latency, throughput, and errors.
- Add candidate status: draft, evaluated, approved, active, rejected, retired.
- Require an approved evaluation artifact before activation as the default
  production profile; allow an explicitly audited development override.

### Acceptance criteria

- Promotion fails with a category-level explanation when any hard gate regresses.
- Evaluation artifacts are bound to exact model digest, profile, index, dataset,
  code release, and hardware class where performance is gated.
- Re-running an unchanged approved artifact is idempotent.

### Required verification

- Promotion unit/API tests for pass, quality fail, performance fail, stale
  artifact, wrong index, and audited override.

## P6-T7: Publish evaluation results to dashboards and Langfuse

Depends on: P6-T2 through P6-T5, P4-T1, P5-T3, P5-T4
Primary files: result exporter, dashboard queries, Langfuse integration, tests

### Scope

- Expose bounded aggregate metrics for Grafana and attach case-level scores to
  Langfuse experiment/evaluation traces.
- Include dataset/profile/release dimensions with bounded known values.
- Provide report links from model and RAG dashboards.

### Acceptance criteria

- Grafana updates after a completed run without manual data entry.
- Case-level failures are inspectable in Langfuse without placing case IDs in
  Prometheus labels.
- Re-export does not duplicate a run.

### Required verification

- Fake exporter idempotence test and one end-to-end evaluation publication smoke.

## Provisional promotion thresholds

Tune these after the first baseline; do not weaken them merely to pass a model:

| Metric | Initial gate |
| --- | --- |
| Retrieval Recall@5 | no worse than baseline by >2 percentage points |
| Retrieval MRR | no worse than baseline by >2 percentage points |
| Citation precision | >= 0.95 |
| Citation recall | >= 0.90 |
| Groundedness | >= 0.90 |
| Correct abstention on no-answer set | >= 0.90 |
| Required tool/workflow trajectory | >= 0.95 |
| Error rate | <= baseline +1 percentage point |
| Warm p95 latency | <= baseline * 1.15 unless quality waiver is approved |
| Output throughput | >= baseline * 0.85 unless quality waiver is approved |

## Phase exit gate

- Versioned datasets cover retrieval, answers, citations, trajectories, safety,
  and no-answer behavior.
- Candidate profiles have reproducible quality/performance reports.
- Production activation requires a valid approved artifact.
- Grafana and Langfuse display aggregate and case-level evaluation outcomes.
