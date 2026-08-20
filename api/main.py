from __future__ import annotations

import asyncio
import json
import os
import uuid
from contextlib import asynccontextmanager
from typing import Any

from agent import StreamEvent, run_agent
from clients import AppClients, build_clients, ensure_collection
from config import Settings, get_settings
from domain.chat import ChatCompletionResult, ChatRequestRecord, ChatStreamChunk
from domain.models import ModelDescriptor, ModelList
from fastapi import FastAPI, HTTPException
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import JSONResponse, StreamingResponse
from ingestion import ingest_directory, start_watchdog
from observability import Observability
from rag import retrieval_summary, search_knowledge_base
from schemas import ChatCompletionRequest, IngestResponse, RagSearchRequest, RagSearchResponse
from tools import build_agent_tools
from utils import sanitize_messages


def _get_runtime(app: FastAPI) -> tuple[Settings, AppClients, Observability]:
    settings = getattr(app.state, "settings", None) or get_settings()
    clients = getattr(app.state, "clients", None) or build_clients(settings)
    observability = getattr(app.state, "observability", None) or Observability(settings)
    return settings, clients, observability


def _model_list_response(settings: Settings) -> dict[str, Any]:
    return ModelList(
        data=(
            ModelDescriptor(id=settings.chat_model, owner="ollama"),
            ModelDescriptor(id=settings.rag_model, owner="llm_rag"),
        )
    ).as_api_response()


def _greeting_response() -> dict[str, Any]:
    return _response_from_text("Hello! How can I help you today?")


def _is_short_greeting(user_query: str) -> bool:
    chitchat_keywords = [
        "hi",
        "hello",
        "hey",
        "how are you",
        "who are you",
        "what's up",
        "good morning",
        "greetings",
    ]
    return len(user_query.split()) <= 3 and any(word in user_query.lower() for word in chitchat_keywords)


def _response_from_text(text: str) -> dict[str, Any]:
    return ChatCompletionResult(text=text).as_api_response()


def _plain_data(value: Any) -> Any:
    if hasattr(value, "model_dump"):
        return value.model_dump(exclude_none=True)
    if isinstance(value, dict):
        return {key: _plain_data(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_plain_data(item) for item in value]
    return value


def _content_from_ollama_response(response: Any) -> str:
    raw_message = response.get("message", {}) if isinstance(response, dict) else getattr(response, "message", {})
    message = _plain_data(raw_message)
    return message.get("content", "") if isinstance(message, dict) else ""


def _sse_chunk(content: str) -> str:
    payload = ChatStreamChunk(content=content).as_sse_payload()
    return f"data: {json.dumps(payload)}\n\n"


def _sse_done() -> str:
    return "data: [DONE]\n\n"


def _stream_event_to_sse(event: StreamEvent) -> str | None:
    if event.type == "status":
        return _sse_chunk(event.content)
    if event.type == "tool_start":
        return _sse_chunk(event.content)
    if event.type == "content":
        return _sse_chunk(event.content)
    if event.type == "timeout":
        return _sse_chunk(event.content)
    return None


def _ollama_model_names(clients: AppClients) -> set[str]:
    try:
        response = clients.ollama.list()
    except Exception:
        return set()

    names: set[str] = set()
    models = response.get("models", []) if isinstance(response, dict) else getattr(response, "models", [])
    for model in models:
        if isinstance(model, dict):
            name = model.get("name") or model.get("model")
        else:
            name = getattr(model, "name", None) or getattr(model, "model", None)
        if name:
            names.add(str(name))
    return names


def _ready_check(settings: Settings, clients: AppClients) -> tuple[bool, dict[str, Any]]:
    details: dict[str, Any] = {"qdrant": False, "ollama": False, "models": []}

    try:
        clients.qdrant.get_collection(settings.collection_name)
        details["qdrant"] = True
    except Exception as exc:
        details["qdrant_error"] = str(exc)

    try:
        details["ollama"] = True
        model_names = _ollama_model_names(clients)
        missing = [name for name in [settings.chat_model, settings.embedding_model] if name not in model_names]
        details["models"] = missing
    except Exception as exc:
        details["ollama"] = False
        details["ollama_error"] = str(exc)

    ready = bool(details["qdrant"] and details["ollama"] and not details["models"])
    return ready, details


async def _run_direct_chat(
    request: ChatCompletionRequest,
    messages: list[dict[str, str]],
    clients: AppClients,
    settings: Settings,
    observability: Observability,
    trace_input: dict[str, Any],
    request_id: str,
) -> dict[str, Any]:
    with observability.request(
        name="direct_chat_completions",
        input=trace_input,
        metadata={"request_id": request_id, "stream": False, "gateway_model": request.model},
        trace_id=request_id,
        session_id=request_id,
    ) as trace:
        with observability.span(
            trace,
            name="ollama.chat",
            as_type="generation",
            input={"messages": sanitize_messages(messages), "model": settings.chat_model},
        ) as generation:
            response = await run_in_threadpool(
                clients.ollama.chat,
                model=settings.chat_model,
                messages=messages,
                stream=False,
            )
            final_text = _content_from_ollama_response(response)
            generation.update(output=final_text)
            trace.update(output={"final_text": final_text})
    observability.flush()
    return _response_from_text(final_text)


def _traced_text_response(
    text: str,
    observability: Observability,
    trace_input: dict[str, Any],
    request_id: str,
    *,
    name: str,
) -> dict[str, Any]:
    with observability.request(
        name=name,
        input=trace_input,
        metadata={"request_id": request_id},
        trace_id=request_id,
        session_id=request_id,
    ) as trace:
        trace.update(output={"final_text": text})
    observability.flush()
    return _response_from_text(text)


def create_app(
    *,
    settings: Settings | None = None,
    clients: AppClients | None = None,
    observability: Observability | None = None,
    start_background_tasks: bool = True,
) -> FastAPI:
    settings = settings or get_settings()
    initial_clients = clients
    initial_observability = observability

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        app.state.settings = settings
        app.state.clients = initial_clients or build_clients(settings)
        app.state.observability = initial_observability or Observability(settings)
        app.state.observer = None

        current_clients = app.state.clients
        current_observability = app.state.observability

        try:
            ensure_collection(current_clients, settings)
        except Exception:
            pass

        if start_background_tasks and os.path.isdir(settings.docs_dir):
            try:
                app.state.observer = start_watchdog(current_clients, settings, current_observability)
            except Exception:
                app.state.observer = None

        try:
            yield
        finally:
            observer = getattr(app.state, "observer", None)
            if observer is not None:
                try:
                    observer.stop()
                    observer.join(timeout=5)
                except Exception:
                    pass
            app.state.observability.flush()

    app = FastAPI(title="Advanced Agentic RAG API", version="4.0", lifespan=lifespan)

    @app.get("/healthz")
    def healthz() -> dict[str, str]:
        return {"status": "ok"}

    @app.get("/readyz")
    def readyz() -> JSONResponse:
        current_settings, current_clients, _ = _get_runtime(app)
        ready, details = _ready_check(current_settings, current_clients)
        status_code = 200 if ready else 503
        return JSONResponse(
            status_code=status_code,
            content={
                "status": "ready" if ready else "not_ready",
                "details": details,
            },
        )

    @app.get("/v1/models")
    def get_models() -> dict[str, Any]:
        current_settings, _, _ = _get_runtime(app)
        return _model_list_response(current_settings)

    @app.post("/v1/ingest", response_model=IngestResponse)
    def bulk_ingest_docs() -> IngestResponse:
        current_settings, current_clients, current_observability = _get_runtime(app)
        if not os.path.exists(current_settings.docs_dir):
            return IngestResponse(status="error", message="Docs directory not found.")
        with current_observability.request(
            name="bulk_ingest_docs",
            input={"docs_dir": current_settings.docs_dir},
        ) as trace:
            results = ingest_directory(
                current_settings.docs_dir, current_clients, current_settings, current_observability, trace
            )
            indexed = sum(result.chunks_indexed for result in results if result.status == "success")
            trace.update(output={"files_processed": len(results), "chunks_indexed": indexed})
        return IngestResponse(status="success", message=f"Processed {len(results)} files and indexed {indexed} chunks.")

    @app.post("/v1/rag/search", response_model=RagSearchResponse)
    def rag_search(payload: RagSearchRequest) -> RagSearchResponse:
        current_settings, current_clients, current_observability = _get_runtime(app)
        with current_observability.request(
            name="rag_search_debug",
            input={"query": payload.query},
        ) as trace:
            result = search_knowledge_base(
                payload.query, current_clients, current_settings, current_observability, trace
            )
            trace.update(output=retrieval_summary(result))
        return RagSearchResponse(
            query=payload.query,
            hit=result.hit,
            context=result.context,
            matches=[match.__dict__ for match in result.matches],
        )

    @app.post("/v1/chat/completions")
    async def chat_completions(request: ChatCompletionRequest):
        current_settings, current_clients, current_observability = _get_runtime(app)
        if not request.messages:
            raise HTTPException(status_code=400, detail="messages must not be empty")
        if request.model not in {current_settings.chat_model, current_settings.rag_model}:
            raise HTTPException(status_code=404, detail=f"Model '{request.model}' is not available")

        chat_record = ChatRequestRecord.from_api_messages(
            model=request.model,
            messages=request.messages,
            stream=request.stream,
        )
        messages = chat_record.provider_messages()
        request_id = uuid.uuid4().hex
        trace_input = {
            "request_id": request_id,
            "model": chat_record.model,
            "stream": chat_record.stream,
            "messages": sanitize_messages(messages),
            "tool_count": len(build_agent_tools()),
        }

        user_query = request.messages[-1].content
        if _is_short_greeting(user_query):
            return _traced_text_response(
                "Hello! How can I help you today?",
                current_observability,
                trace_input,
                request_id,
                name="greeting_chat_completions",
            )

        if request.model == current_settings.chat_model:
            if request.stream:

                async def direct_event_generator():
                    result = await _run_direct_chat(
                        request,
                        messages,
                        current_clients,
                        current_settings,
                        current_observability,
                        trace_input,
                        request_id,
                    )
                    content = result["choices"][0]["message"]["content"]
                    for chunk in content.split():
                        yield _sse_chunk(chunk + " ")
                    yield _sse_done()

                return StreamingResponse(
                    direct_event_generator(),
                    media_type="text/event-stream",
                    headers={"Cache-Control": "no-cache", "Connection": "keep-alive"},
                )
            return await _run_direct_chat(
                request,
                messages,
                current_clients,
                current_settings,
                current_observability,
                trace_input,
                request_id,
            )

        if request.stream:

            async def event_generator():
                queue: asyncio.Queue[StreamEvent | object] = asyncio.Queue()
                sentinel = object()

                async def emit(event: StreamEvent) -> None:
                    await queue.put(event)

                async def runner() -> None:
                    with current_observability.request(
                        name="chat_completions",
                        input=trace_input,
                        metadata={"request_id": request_id, "stream": True},
                        trace_id=request_id,
                        session_id=request_id,
                    ) as trace:
                        try:
                            result = await run_agent(
                                messages,
                                current_clients,
                                current_settings,
                                current_observability,
                                trace,
                                emit=emit,
                            )
                            trace.update(
                                output={
                                    "final_text": result.final_text,
                                    "loop_count": result.loop_count,
                                    "tool_calls": result.tool_calls,
                                    "timed_out": result.timed_out,
                                }
                            )
                        finally:
                            current_observability.flush()
                            await queue.put(sentinel)

                task = asyncio.create_task(runner())
                try:
                    while True:
                        event = await queue.get()
                        if event is sentinel:
                            break
                        payload = _stream_event_to_sse(event)
                        if payload:
                            yield payload
                    await task
                    yield _sse_done()
                finally:
                    if not task.done():
                        task.cancel()

            return StreamingResponse(
                event_generator(),
                media_type="text/event-stream",
                headers={"Cache-Control": "no-cache", "Connection": "keep-alive"},
            )

        with current_observability.request(
            name="chat_completions",
            input=trace_input,
            metadata={"request_id": request_id, "stream": False},
            trace_id=request_id,
            session_id=request_id,
        ) as trace:
            result = await run_agent(
                messages,
                current_clients,
                current_settings,
                current_observability,
                trace,
            )
            trace.update(
                output={
                    "final_text": result.final_text,
                    "loop_count": result.loop_count,
                    "tool_calls": result.tool_calls,
                    "timed_out": result.timed_out,
                }
            )
        current_observability.flush()
        return _response_from_text(result.final_text)

    return app


app = create_app()
