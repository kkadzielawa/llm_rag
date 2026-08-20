from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from fastapi.testclient import TestClient

from clients import AppClients
from config import Settings
from main import create_app
from observability import Observability


CONTRACT_DIR = Path(__file__).parent / "contracts"


def load_contract(name: str) -> dict[str, Any]:
    with (CONTRACT_DIR / name).open(encoding="utf-8") as handle:
        return json.load(handle)


class FakeQdrant:
    def __init__(self) -> None:
        self.points: list[SimpleNamespace] = []
        self.query_results: list[SimpleNamespace] = []

    def collection_exists(self, name: str) -> bool:
        return True

    def create_collection(self, *args, **kwargs):
        return None

    def get_collection(self, name: str):
        return {"name": name}

    def scroll(self, collection_name, scroll_filter=None, limit=1000, with_payload=False, with_vectors=False):
        doc_id = None
        try:
            doc_id = scroll_filter.must[0].match.value
        except Exception:
            pass
        matches = [SimpleNamespace(id=point.id) for point in self.points if point.payload.get("doc_id") == doc_id]
        return matches, None

    def delete(self, collection_name, points_selector):
        ids = set(points_selector.points)
        self.points = [point for point in self.points if point.id not in ids]

    def upsert(self, collection_name, points):
        ids = {point.id for point in points}
        self.points = [point for point in self.points if point.id not in ids] + list(points)

    def query_points(self, collection_name, query, limit):
        return SimpleNamespace(points=self.query_results)


class FakeOllama:
    def __init__(self, chat_content: str = "hello there") -> None:
        self.chat_content = chat_content
        self.chat_calls: list[dict[str, Any]] = []
        self.embed_calls: list[tuple[str, str]] = []

    def list(self):
        return {
            "models": [
                {"name": "qwen2.5:7b"},
                {"name": "nomic-embed-text:latest"},
            ]
        }

    def embed(self, model, input):
        self.embed_calls.append((model, input))
        return {"embeddings": [[0.1] * 768]}

    def chat(self, model, messages, tools=None, stream=False):
        self.chat_calls.append(
            {
                "model": model,
                "messages": messages,
                "tools": tools,
                "stream": stream,
            }
        )
        return {"message": {"content": self.chat_content, "tool_calls": []}}


class FakeRanker:
    def rerank(self, request):
        return [{"id": "0", "score": 0.97}]


@pytest.fixture()
def app_client(tmp_path: Path):
    docs_dir = tmp_path / "docs"
    docs_dir.mkdir()
    settings = Settings(docs_dir=str(docs_dir), langfuse_enabled=False)
    qdrant = FakeQdrant()
    qdrant.query_results = [
        SimpleNamespace(
            score=0.95,
            payload={
                "text": "alpha fact",
                "source": "notes.txt",
                "source_path": "/tmp/notes.txt",
                "doc_id": "doc1",
                "chunk_id": "chunk1",
                "chunk_index": 0,
            },
        )
    ]
    ollama = FakeOllama()
    clients = AppClients(qdrant=qdrant, ollama=ollama, ranker=FakeRanker())
    app = create_app(
        settings=settings,
        clients=clients,
        observability=Observability(settings),
        start_background_tasks=False,
    )

    with TestClient(app) as client:
        yield client, settings, clients, docs_dir


def sse_payloads(response) -> list[str]:
    payloads: list[str] = []
    for line in response.iter_lines():
        if line.startswith("data: "):
            payloads.append(line.removeprefix("data: "))
    return payloads


def test_healthz_contract(app_client):
    client, _, _, _ = app_client

    response = client.get("/healthz")

    assert response.status_code == 200
    assert response.json() == load_contract("healthz.json")


def test_readyz_contract(app_client):
    client, _, _, _ = app_client

    response = client.get("/readyz")

    assert response.status_code == 200
    assert response.json() == load_contract("readyz.json")


def test_models_contract_has_openai_list_shape(app_client):
    client, settings, _, _ = app_client

    response = client.get("/v1/models")

    assert response.status_code == 200
    assert response.json() == load_contract("models.json")
    model_ids = {model["id"] for model in response.json()["data"]}
    assert model_ids == {settings.chat_model, settings.rag_model}


def test_chat_completion_contract_for_direct_model(app_client):
    client, settings, _, _ = app_client

    response = client.post(
        "/v1/chat/completions",
        json={
            "model": settings.chat_model,
            "stream": False,
            "messages": [{"role": "user", "content": "answer the contract test"}],
        },
    )

    assert response.status_code == 200
    body = response.json()
    assert body == load_contract("chat_completion_minimal.json")
    assert body["id"].startswith("chatcmpl")
    assert body["choices"][0]["message"]["role"] == "assistant"


def test_chat_completion_model_not_found_contract(app_client):
    client, _, _, _ = app_client

    response = client.post(
        "/v1/chat/completions",
        json={
            "model": "missing-model",
            "messages": [{"role": "user", "content": "hello"}],
        },
    )

    assert response.status_code == 404
    assert response.json() == load_contract("chat_model_not_found.json")


def test_chat_completion_empty_messages_error_contract(app_client):
    client, settings, _, _ = app_client

    response = client.post(
        "/v1/chat/completions",
        json={"model": settings.chat_model, "messages": []},
    )

    assert response.status_code == 400
    assert response.json() == load_contract("chat_empty_messages.json")


def test_chat_completion_streaming_sse_order_and_done(app_client):
    client, settings, _, _ = app_client

    with client.stream(
        "POST",
        "/v1/chat/completions",
        json={
            "model": settings.chat_model,
            "stream": True,
            "messages": [{"role": "user", "content": "answer the streaming contract"}],
        },
    ) as response:
        assert response.status_code == 200
        assert response.headers["content-type"].startswith("text/event-stream")
        payloads = sse_payloads(response)

    assert payloads == [
        json.dumps({"id": "chatcmpl", "choices": [{"delta": {"content": "hello "}}]}),
        json.dumps({"id": "chatcmpl", "choices": [{"delta": {"content": "there "}}]}),
        "[DONE]",
    ]


def test_ingest_contract(app_client):
    client, _, clients, docs_dir = app_client
    (docs_dir / "notes.txt").write_text("one two three", encoding="utf-8")

    response = client.post("/v1/ingest")

    assert response.status_code == 200
    assert response.json() == load_contract("ingest_success.json")
    assert len(clients.qdrant.points) == 1


def test_rag_search_contract(app_client):
    client, _, _, _ = app_client

    response = client.post("/v1/rag/search", json={"query": "alpha"})

    assert response.status_code == 200
    assert response.json() == load_contract("rag_search_hit.json")


def test_rag_search_empty_query_validation_contract(app_client):
    client, _, _, _ = app_client

    response = client.post("/v1/rag/search", json={"query": ""})

    assert response.status_code == 422
    detail = response.json()["detail"][0]
    assert detail["loc"] == ["body", "query"]
    assert detail["type"] == "string_too_short"


@pytest.mark.xfail(reason="planned OpenAI compatibility gap: chat response lacks object, created, and model fields")
def test_chat_completion_planned_openai_response_metadata_fields(app_client):
    client, settings, _, _ = app_client

    body = client.post(
        "/v1/chat/completions",
        json={
            "model": settings.chat_model,
            "messages": [{"role": "user", "content": "answer the metadata contract"}],
        },
    ).json()

    assert body["object"] == "chat.completion"
    assert isinstance(body["created"], int)
    assert body["model"] == settings.chat_model


@pytest.mark.xfail(reason="planned OpenAI compatibility gap: choices lack index and finish_reason")
def test_chat_completion_planned_openai_choice_fields(app_client):
    client, settings, _, _ = app_client

    body = client.post(
        "/v1/chat/completions",
        json={
            "model": settings.chat_model,
            "messages": [{"role": "user", "content": "answer the choice contract"}],
        },
    ).json()

    assert body["choices"][0]["index"] == 0
    assert body["choices"][0]["finish_reason"] == "stop"


@pytest.mark.xfail(reason="planned OpenAI compatibility gap: streaming chunks lack object, created, model, and finish_reason")
def test_streaming_planned_openai_chunk_metadata_fields(app_client):
    client, settings, _, _ = app_client

    with client.stream(
        "POST",
        "/v1/chat/completions",
        json={
            "model": settings.chat_model,
            "stream": True,
            "messages": [{"role": "user", "content": "answer the chunk metadata contract"}],
        },
    ) as response:
        first_payload = json.loads(sse_payloads(response)[0])

    assert first_payload["object"] == "chat.completion.chunk"
    assert isinstance(first_payload["created"], int)
    assert first_payload["model"] == settings.chat_model
    assert first_payload["choices"][0]["finish_reason"] is None
