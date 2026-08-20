from __future__ import annotations

import ast
from pathlib import Path

import domain
import pytest

from domain.agent import AgentRunResult, AgentStreamEvent
from domain.chat import ChatCompletionResult, ChatMessage, ChatRequestRecord, ChatStreamChunk
from domain.ingestion import IngestionJobResult
from domain.models import ModelDescriptor, ModelList, ModelUsage
from domain.retrieval import RetrievedChunk, RetrievalResult
from domain.telemetry import TelemetryAttributes


pytestmark = [pytest.mark.unit, pytest.mark.offline]


def test_chat_domain_serializes_current_public_api_shape():
    result = ChatCompletionResult(text="hello there")
    chunk = ChatStreamChunk(content="hello ")

    assert result.as_api_response() == {
        "id": "chatcmpl",
        "choices": [{"message": {"role": "assistant", "content": "hello there"}}],
    }
    assert chunk.as_sse_payload() == {"id": "chatcmpl", "choices": [{"delta": {"content": "hello "}}]}


def test_chat_request_adapts_api_messages_to_provider_messages():
    class ApiMessage:
        role = "user"
        content = "alpha"

    record = ChatRequestRecord.from_api_messages(model="qwen2.5:7b", messages=[ApiMessage()], stream=True)

    assert record.provider_messages() == [{"role": "user", "content": "alpha"}]
    assert record.stream is True


def test_model_domain_serializes_openai_model_list_shape():
    result = ModelList(data=(ModelDescriptor(id="qwen2.5:7b", owner="ollama"),)).as_api_response()

    assert result == {
        "object": "list",
        "data": [{"id": "qwen2.5:7b", "object": "model", "created": 0, "owned_by": "ollama"}],
    }


def test_retrieval_domain_serializes_matches():
    chunk = RetrievedChunk(
        text="alpha fact",
        source="notes.txt",
        source_path="/tmp/notes.txt",
        doc_id="doc1",
        chunk_id="chunk1",
        chunk_index=0,
        vector_score=0.95,
        rerank_score=0.97,
    )
    result = RetrievalResult(hit=True, context="ctx", matches=[chunk])

    assert result.as_dict()["matches"] == [chunk.as_dict()]


def test_agent_and_ingestion_trace_records_serialize():
    agent_result = AgentRunResult(final_text="done", loop_count=2, tool_calls=1)
    ingestion_result = IngestionJobResult(status="success", message="indexed", chunks_indexed=1)

    assert agent_result.as_trace_output() == {
        "final_text": "done",
        "loop_count": 2,
        "tool_calls": 1,
        "timed_out": False,
    }
    assert ingestion_result.status == "success"


def test_telemetry_attributes_exclude_request_id_from_metrics_safe_values():
    attrs = TelemetryAttributes(
        request_id="req-123",
        model="qwen2.5:7b",
        route="/v1/chat/completions",
        status="ok",
        stream=False,
    )

    assert attrs.metrics_safe() == {
        "model": "qwen2.5:7b",
        "route": "/v1/chat/completions",
        "status": "ok",
        "stream": False,
    }


@pytest.mark.parametrize(
    "factory",
    [
        lambda: ChatMessage(role=""),
        lambda: ChatRequestRecord(model="", messages=()),
        lambda: ChatCompletionResult(text=None),  # type: ignore[arg-type]
        lambda: ModelDescriptor(id="", owner="ollama"),
        lambda: ModelUsage(prompt_tokens=-1),
        lambda: RetrievedChunk(
            text="alpha",
            source="notes.txt",
            source_path=None,
            doc_id=None,
            chunk_id=None,
            chunk_index=-1,
            vector_score=0.1,
        ),
        lambda: RetrievalResult(hit=True, context="", matches=[]),
        lambda: RetrievalResult(
            hit=False,
            context="",
            matches=[
                RetrievedChunk(
                    text="alpha",
                    source="notes.txt",
                    source_path=None,
                    doc_id=None,
                    chunk_id=None,
                    chunk_index=0,
                    vector_score=0.1,
                )
            ],
        ),
        lambda: AgentRunResult(final_text="done", loop_count=-1, tool_calls=0),
        lambda: AgentStreamEvent(type=""),
        lambda: IngestionJobResult(status="bogus", message="bad"),  # type: ignore[arg-type]
    ],
)
def test_domain_records_reject_invalid_states(factory):
    with pytest.raises(ValueError):
        factory()


def test_domain_modules_do_not_import_framework_or_provider_packages():
    forbidden_roots = {
        "adk",
        "fastapi",
        "flashrank",
        "langfuse",
        "ollama",
        "qdrant_client",
    }
    domain_dir = Path(domain.__file__).parent

    for module_path in domain_dir.glob("*.py"):
        tree = ast.parse(module_path.read_text(encoding="utf-8"))
        imports: set[str] = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                imports.update(alias.name.split(".")[0] for alias in node.names)
            elif isinstance(node, ast.ImportFrom) and node.module:
                imports.add(node.module.split(".")[0])
        assert forbidden_roots.isdisjoint(imports), f"{module_path.name} imports {forbidden_roots & imports}"
