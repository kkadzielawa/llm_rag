# Local Agentic LLM with RAG

Local Qwen-based agent stack with document ingestion, vector search, reranking, web fallback, and Langfuse-ready tracing.

## What Runs

- Ollama for the local Qwen model and embeddings
- Qdrant for vector storage
- FastAPI as an OpenAI-compatible gateway
- Open WebUI as the chat surface
- Langfuse integration for request, retrieval, and tool traces

## Quick Start

1. Copy `.env.example` to `.env` and fill in any secrets you want to use.
2. Start the stack:

```bash
docker compose up --build
```

3. Pull the models into Ollama if they are not already present:

```bash
docker exec -it agent_llm_engine ollama pull qwen2.5:7b
docker exec -it agent_llm_engine ollama pull nomic-embed-text:latest
```

4. Open the UI at `http://localhost:3000`.

## API

- `GET /healthz` for process health
- `GET /readyz` for dependency readiness
- `GET /v1/models` for OpenAI-compatible model discovery
- `POST /v1/chat/completions` for chat and agentic tool use
- `POST /v1/ingest` for bulk indexing of files in `/app/docs`
- `POST /v1/rag/search` for retrieval debug output

## Ingestion

Drop text or PDF files into `./docs` and either wait for the folder watcher or call:

```bash
curl -X POST http://localhost:8000/v1/ingest
```

## Langfuse

The API emits request, generation, retrieval, and tool spans when these environment variables are set:

- `LANGFUSE_ENABLED=true`
- `LANGFUSE_PUBLIC_KEY=...`
- `LANGFUSE_SECRET_KEY=...`
- `LANGFUSE_BASE_URL=...`

If Langfuse is disabled, the app still runs normally and simply skips trace export.

To run Langfuse locally alongside the stack, start the overlay compose file:

```bash
docker compose -f docker-compose.yml -f docker-compose.langfuse.yml up --build
```

The Langfuse UI will be available at `http://localhost:3001` in that mode.

## Development Notes

- Configuration lives in environment variables and `api/config.py`.
- The agent loop is in `api/agent.py`.
- Retrieval and reranking are in `api/rag.py`.
- Ingestion and file watching are in `api/ingestion.py`.
- Tool dispatch is in `api/tools.py`.

## Tests

Run the unit tests with:

```bash
pytest
```
