# Domain Contracts

These modules define framework-neutral records for the core RAG gateway domain.
They must not import FastAPI, Ollama, Qdrant, Langfuse, ADK, or other provider
SDKs. Provider and web framework adapters should translate into these records at
module boundaries.

Field classification:

- Required: needed to represent a valid domain event or result.
- Optional: may be absent because a provider did not return it or a workflow has
  not reached that stage.
- Redacted: may contain user or document text and should be sanitized before
  trace export unless full-content tracing is explicitly enabled.
- Metrics-safe: low-cardinality or aggregate fields safe for counters, labels,
  and dashboards.

Metrics guidance:

- Safe labels: status, event type, model id from controlled config, provider,
  boolean flags, and bounded reason codes.
- Avoid labels: prompt text, generated text, document content, file paths, tool
  arguments, request ids, and arbitrary error strings.
- Trace payloads may include redacted text snippets, but metric attributes should
  stay low-cardinality.

Provider guidance:

- Provider contracts normalize model identity, capabilities, finish reasons,
  usage counters, timings, tool calls, and error categories before data reaches
  application services.
- Missing provider usage or timing fields are unknown and must stay `None`.
  Do not fabricate zero token counts or durations unless the provider explicitly
  returned zero.
