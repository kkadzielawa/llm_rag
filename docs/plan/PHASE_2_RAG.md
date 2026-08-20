# Phase 2: RAG Data Plane

Outcome: ingestion and retrieval are versioned, resumable, testable, and able to
migrate embedding models without mixing vector spaces or stopping reads.

## P2-T1: Extract document loader and chunker interfaces

Depends on: P0-T4
Primary files: `api/ingestion.py`, new `api/documents/`, tests

### Scope

- Separate file discovery, loading, normalization, and chunking.
- Support current text and PDF behavior first; record loader/chunker versions.
- Return typed chunks with stable source ID, source path, content hash, chunk
  index/count, character offsets where available, and ingestion timestamp.
- Replace "newest file" fallback with explicit document selection at the
  document-service boundary.

### Acceptance criteria

- Hidden/unsupported/empty/corrupt files have explicit typed outcomes.
- Same content and chunker version yield stable chunk IDs across runs.
- PDF and text fixtures test metadata and Unicode handling.

### Required verification

- Focused document loader/chunker unit tests.

## P2-T2: Add ingestion jobs and document status

Depends on: P2-T1
Primary files: new ingestion service/job store, API routes/schemas, tests

### Scope

- Replace request-blocking bulk ingestion with queued local jobs and bounded
  workers. A simple SQLite-backed queue is sufficient for standalone use.
- Add authenticated endpoints to create, inspect, cancel, and retry jobs and to
  list document/index status.
- Make file-watch events enqueue jobs with debounce instead of embedding in the
  watchdog thread.

### Acceptance criteria

- Jobs survive API restart and cannot execute twice concurrently.
- Status includes queued/running/succeeded/failed/cancelled, counts, timestamps,
  target index version, and sanitized error text.
- Duplicate filesystem events coalesce into one pending job per source/version.

### Required verification

- Restart recovery, cancellation, duplicate-event, and failure-retry tests.

## P2-T3: Batch embeddings and reconcile deletions

Depends on: P1-T2, P2-T2
Primary files: ingestion service, provider adapter, Qdrant repository, tests

### Scope

- Embed configurable batches rather than one chunk per model call.
- Store a source manifest and remove stale points when a file changes or is
  deleted. Use content hash plus pipeline version for idempotence.
- Bound batch size, retries, and memory use; persist resumable progress.

### Acceptance criteria

- Re-ingesting unchanged content performs no embedding or Qdrant writes.
- Editing a file leaves no stale chunks; deleting a file removes its points.
- A failed batch resumes without duplicating completed points.

### Required verification

- Unit tests with failure injection at each batch boundary.

## P2-T4: Implement versioned collections and embedding migration

Depends on: P1-T4, P2-T3
Primary files: new index registry/migration service, Qdrant repository, admin API

### Scope

- Introduce a stable `knowledge_active` alias and versioned collections.
- Persist collection metadata: schema, embedding model/dimensions, distance,
  chunker version, source manifest version, and lifecycle state.
- Add authenticated prepare, build/resume, validate, activate, rollback, and
  retire operations. Activation moves the alias atomically.
- Require Phase 6 retrieval scores once an evaluation set exists; until then,
  require integrity checks and mark activation as not quality-gated.

### Acceptance criteria

- Reads continue against the old alias during a build.
- Dimension/model mismatch is detected before writes.
- Failed validation cannot move the alias.
- Rollback restores the previous collection without re-embedding.

### Required verification

- Integration test with Qdrant for build, alias switch, concurrent reads, and
  rollback; unit tests use a repository fake.

## P2-T5: Add hybrid retrieval

Depends on: P2-T4
Primary files: `api/rag.py`, Qdrant repository, settings/profile schema, tests

### Scope

- Add dense and sparse named-vector retrieval with Qdrant prefetch and RRF as the
  default fusion strategy.
- Keep dense-only mode available per index profile for comparison and rollback.
- Apply metadata filters before fusion and return each candidate's contributing
  retrieval legs/ranks.

### Acceptance criteria

- Exact identifiers and semantic paraphrases are both represented in fixtures.
- Fusion settings are versioned with the index/retrieval profile.
- No hard-coded score threshold is treated as universally valid; values come
  from evaluated profiles.

### Required verification

- Deterministic retrieval tests and a Qdrant integration test.

## P2-T6: Make reranking pluggable and batch-oriented

Depends on: P2-T5
Parallel-safe with: P2-T7
Primary files: new reranker interface/adapters, `api/clients.py`, tests

### Scope

- Define a reranker interface and wrap FlashRank behind it.
- Include disabled/identity mode and explicit model/version metadata.
- Bound candidate count and timeout; normalize scores without pretending they
  are comparable across reranker models.

### Acceptance criteria

- Retrieval works when reranking is disabled or unavailable according to the
  selected profile policy.
- Timeout and malformed ranker results produce deterministic behavior and spans.
- Reranker initialization is lazy and does not block health checks.

### Required verification

- Reranker contract tests and retrieval fallback tests.

## P2-T7: Stabilize citations and context assembly

Depends on: P2-T1, P2-T5
Primary files: `api/rag.py`, domain records, schemas, tests

### Scope

- Return stable citation IDs and structured source metadata separately from the
  text context passed to a model.
- Add token-aware context budgeting, neighboring-chunk merge rules,
  deduplication, and explicit no-hit reasons.
- Reject path traversal and do not expose absolute host paths to clients.

### Acceptance criteria

- Citation IDs map one-to-one to returned source records.
- Context never exceeds its configured token budget in tokenizer-backed tests.
- No-hit distinguishes empty index, filter exclusion, embedding failure, and
  below-threshold candidates.

### Required verification

- Citation, budget, deduplication, and path-redaction unit tests.

## Phase exit gate

- Generation continues while a new embedding index is built and validated.
- Index activation and rollback are atomic.
- Retrieval is structured, cited, hybrid-capable, and measurable.
- Ingestion is resumable and reconciles changed/deleted sources.
