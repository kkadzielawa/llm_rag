from __future__ import annotations

from dataclasses import dataclass
from datetime import UTC, datetime
from types import SimpleNamespace
from typing import Any

from clients import AppClients
from providers.ollama import OllamaProvider

DEFAULT_CHAT_RESPONSE = {"message": {"content": "hello there", "tool_calls": []}}


@dataclass
class FakePoint:
    id: str
    score: float
    payload: dict[str, Any]


class FakeClock:
    def __init__(self, now: datetime | None = None) -> None:
        self._now = now or datetime(2026, 8, 19, 12, 0, tzinfo=UTC)

    def now(self) -> datetime:
        return self._now


def qdrant_point(score: float = 0.95, **payload: Any) -> SimpleNamespace:
    return SimpleNamespace(score=score, payload=payload)


class FakeQdrant:
    def __init__(self, query_results: list[Any] | None = None) -> None:
        self.points: list[Any] = []
        self.upserted: list[list[Any]] = []
        self.deleted_ids: list[str] = []
        self.query_results = query_results or []

    def collection_exists(self, name: str) -> bool:
        return True

    def create_collection(self, *args: Any, **kwargs: Any) -> None:
        return None

    def get_collection(self, name: str) -> dict[str, str]:
        return {"name": name}

    def scroll(
        self,
        collection_name: str,
        scroll_filter: Any = None,
        limit: int = 1000,
        with_payload: bool = False,
        with_vectors: bool = False,
    ) -> tuple[list[SimpleNamespace], None]:
        doc_id = None
        try:
            doc_id = scroll_filter.must[0].match.value
        except Exception:
            pass
        matches = [SimpleNamespace(id=point.id) for point in self.points if point.payload.get("doc_id") == doc_id]
        return matches, None

    def delete(self, collection_name: str, points_selector: Any) -> None:
        self.deleted_ids.extend(points_selector.points)
        ids = set(points_selector.points)
        self.points = [point for point in self.points if point.id not in ids]

    def upsert(self, collection_name: str, points: list[Any]) -> None:
        self.upserted.append(list(points))
        ids = {point.id for point in points}
        self.points = [point for point in self.points if point.id not in ids] + list(points)

    def query_points(self, collection_name: str, query: list[float], limit: int) -> SimpleNamespace:
        return SimpleNamespace(points=self.query_results)


class FakeOllama:
    def __init__(self, chat_responses: list[dict[str, Any]] | None = None) -> None:
        self.chat_responses = chat_responses or [DEFAULT_CHAT_RESPONSE]
        self.chat_calls: list[dict[str, Any]] = []
        self.embed_calls: list[tuple[str, str]] = []

    @classmethod
    def with_chat_content(cls, content: str) -> FakeOllama:
        return cls([{"message": {"content": content, "tool_calls": []}}])

    def list(self) -> dict[str, list[dict[str, str]]]:
        return {
            "models": [
                {"name": "qwen2.5:7b"},
                {"name": "nomic-embed-text:latest"},
            ]
        }

    def embed(self, model: str, input: str) -> dict[str, list[list[float]]]:
        if isinstance(input, list):
            self.embed_calls.extend((model, item) for item in input)
            return {"embeddings": [[0.1] * 768 for _ in input]}
        self.embed_calls.append((model, input))
        return {"embeddings": [[0.1] * 768]}

    def chat(
        self, model: str, messages: list[dict[str, Any]], tools: Any = None, stream: bool = False
    ) -> Any:
        index = min(len(self.chat_calls), len(self.chat_responses) - 1)
        self.chat_calls.append(
            {
                "model": model,
                "messages": messages,
                "tools": tools,
                "stream": stream,
            }
        )
        response = self.chat_responses[index]
        if stream:
            content = response.get("message", {}).get("content", "")
            midpoint = max(1, len(content) // 2)
            return iter(
                [
                    {"message": {"content": content[:midpoint]}, "done": False},
                    {
                        "message": {"content": content[midpoint:]},
                        "done": True,
                        "done_reason": "stop",
                    },
                ]
            )
        return response


class FakeRanker:
    def __init__(self, rerank_results: list[dict[str, Any]] | None = None) -> None:
        self.rerank_results = rerank_results or [{"id": "0", "score": 0.97}]
        self.requests: list[Any] = []

    def rerank(self, request: Any) -> list[dict[str, Any]]:
        self.requests.append(request)
        return self.rerank_results


def build_app_clients(
    *,
    qdrant: FakeQdrant | None = None,
    ollama: FakeOllama | None = None,
    ranker: FakeRanker | None = None,
) -> AppClients:
    ollama_client = ollama or FakeOllama()
    ollama_provider = OllamaProvider(ollama_client)
    return AppClients(
        qdrant=qdrant or FakeQdrant(),
        chat_provider=ollama_provider,
        embedding_provider=ollama_provider,
        ranker=ranker or FakeRanker(),
    )
