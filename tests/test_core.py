from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace

import pytest

from agent import run_agent
from clients import AppClients
from config import Settings
from ingestion import ingest_file
from observability import Observability
from rag import search_knowledge_base


@dataclass
class FakePoint:
    id: str
    score: float
    payload: dict


class FakeQdrant:
    def __init__(self) -> None:
        self.points: list[SimpleNamespace] = []
        self.upserted: list[list[SimpleNamespace]] = []
        self.deleted_ids: list[str] = []
        self.query_results: list[SimpleNamespace] = []

    def collection_exists(self, name: str) -> bool:
        return True

    def create_collection(self, *args, **kwargs) -> None:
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
        self.deleted_ids.extend(points_selector.points)
        ids = set(points_selector.points)
        self.points = [point for point in self.points if point.id not in ids]

    def upsert(self, collection_name, points):
        self.upserted.append(list(points))
        ids = {point.id for point in points}
        self.points = [point for point in self.points if point.id not in ids] + list(points)

    def query_points(self, collection_name, query, limit):
        return SimpleNamespace(points=self.query_results)


class FakeOllama:
    def __init__(self, chat_responses: list[dict]):
        self.chat_responses = chat_responses
        self.chat_calls = 0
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
        index = min(self.chat_calls, len(self.chat_responses) - 1)
        self.chat_calls += 1
        return self.chat_responses[index]


class FakeRanker:
    def rerank(self, request):
        return [{"id": "0", "score": 0.97}]


@pytest.mark.asyncio
async def test_agent_executes_tool_loop_and_returns_final_answer(tmp_path: Path):
    settings = Settings(docs_dir=str(tmp_path), langfuse_enabled=False)
    qdrant = FakeQdrant()
    qdrant.query_results = [
        SimpleNamespace(score=0.95, payload={"text": "alpha fact", "source": "notes.txt", "chunk_index": 0}),
    ]
    ollama = FakeOllama(
        [
            {
                "message": {
                    "content": "Searching now.",
                    "tool_calls": [
                        {"function": {"name": "search_knowledge_base", "arguments": {"query": "alpha"}}}
                    ],
                }
            },
            {"message": {"content": "Alpha is in notes.txt.", "tool_calls": []}},
        ]
    )
    clients = AppClients(qdrant=qdrant, ollama=ollama, ranker=FakeRanker())
    observability = Observability(settings)

    result = await run_agent(
        [{"role": "user", "content": "what is alpha?"}],
        clients,
        settings,
        observability,
    )

    assert result.final_text == "Alpha is in notes.txt."
    assert result.tool_calls == 1
    assert qdrant.query_results
    assert ollama.chat_calls == 2


def test_ingestion_is_idempotent(tmp_path: Path):
    settings = Settings(
        docs_dir=str(tmp_path),
        langfuse_enabled=False,
        chunk_size_words=4,
        chunk_stride_words=3,
    )
    qdrant = FakeQdrant()
    ollama = FakeOllama([{ "message": {"content": "unused", "tool_calls": []}}])
    clients = AppClients(qdrant=qdrant, ollama=ollama, ranker=FakeRanker())
    observability = Observability(settings)

    doc_path = tmp_path / "notes.txt"
    doc_path.write_text("one two three four five six seven eight nine ten eleven twelve")

    first = ingest_file(str(doc_path), clients, settings, observability)
    second = ingest_file(str(doc_path), clients, settings, observability)

    assert first.status == "success"
    assert second.status == "success"
    assert len(qdrant.upserted) == 2
    assert [point.id for point in qdrant.upserted[0]] == [point.id for point in qdrant.upserted[1]]
    assert len(qdrant.points) == len(qdrant.upserted[1])


def test_retrieval_returns_cited_context():
    settings = Settings(langfuse_enabled=False)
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
    clients = AppClients(qdrant=qdrant, ollama=FakeOllama([{ "message": {"content": "unused", "tool_calls": []}}]), ranker=FakeRanker())
    observability = Observability(settings)

    result = search_knowledge_base("alpha", clients, settings, observability)

    assert result.hit is True
    assert "notes.txt" in result.context
    assert result.matches[0].source == "notes.txt"
