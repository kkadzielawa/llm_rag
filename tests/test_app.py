from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
from config import Settings
from fastapi.testclient import TestClient
from main import create_app
from observability import Observability

from tests.fakes import FakeQdrant, build_app_clients, qdrant_point

CONTRACT_DIR = Path(__file__).parent / "contracts"
pytestmark = [pytest.mark.unit, pytest.mark.offline]


def load_contract(name: str) -> dict[str, Any]:
    with (CONTRACT_DIR / name).open(encoding="utf-8") as handle:
        return json.load(handle)


@pytest.fixture()
def app_client(tmp_path: Path):
    docs_dir = tmp_path / "docs"
    docs_dir.mkdir()
    settings = Settings(docs_dir=str(docs_dir), langfuse_enabled=False)
    qdrant = FakeQdrant(
        query_results=[
            qdrant_point(
                text="alpha fact",
                source="notes.txt",
                source_path="/tmp/notes.txt",
                doc_id="doc1",
                chunk_id="chunk1",
                chunk_index=0,
            )
        ]
    )
    clients = build_app_clients(qdrant=qdrant)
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


@pytest.mark.xfail(
    reason="planned OpenAI compatibility gap: streaming chunks lack object, created, model, and finish_reason"
)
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
