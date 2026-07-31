from __future__ import annotations

from types import SimpleNamespace

from fastapi.testclient import TestClient

from clients import AppClients
from config import Settings
from main import create_app
from observability import Observability


class FakeQdrant:
    def collection_exists(self, name: str) -> bool:
        return True

    def create_collection(self, *args, **kwargs):
        return None

    def get_collection(self, name: str):
        return {"name": name}

    def scroll(self, *args, **kwargs):
        return [], None

    def delete(self, *args, **kwargs):
        return None

    def upsert(self, *args, **kwargs):
        return None

    def query_points(self, *args, **kwargs):
        return SimpleNamespace(points=[])


class FakeOllama:
    def list(self):
        return {
            "models": [
                {"name": "qwen2.5:7b"},
                {"name": "nomic-embed-text:latest"},
            ]
        }

    def embed(self, model, input):
        return {"embeddings": [[0.1] * 768]}

    def chat(self, model, messages, tools=None, stream=False):
        return {"message": {"content": "hello there", "tool_calls": []}}


class FakeRanker:
    def rerank(self, request):
        return []


def test_api_smoke_routes():
    settings = Settings(langfuse_enabled=False)
    clients = AppClients(qdrant=FakeQdrant(), ollama=FakeOllama(), ranker=FakeRanker())
    app = create_app(settings=settings, clients=clients, observability=Observability(settings), start_background_tasks=False)

    with TestClient(app) as client:
        assert client.get("/healthz").status_code == 200
        ready = client.get("/readyz")
        assert ready.status_code == 200
        assert ready.json()["status"] == "ready"

        models = client.get("/v1/models").json()
        model_ids = {model["id"] for model in models["data"]}
        assert settings.chat_model in model_ids
        assert settings.rag_model in model_ids

        response = client.post(
            "/v1/chat/completions",
            json={
                "model": settings.chat_model,
                "stream": False,
                "messages": [{"role": "user", "content": "answer the smoke test"}],
            },
        )
        assert response.status_code == 200
        assert response.json()["choices"][0]["message"]["content"] == "hello there"
