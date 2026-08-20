from __future__ import annotations

from pathlib import Path

import pytest

from agent import run_agent
from config import Settings
from ingestion import ingest_file
from observability import Observability
from rag import search_knowledge_base
from tests.fakes import FakeOllama, FakeQdrant, FakeRanker, build_app_clients, qdrant_point


pytestmark = [pytest.mark.unit, pytest.mark.offline]


@pytest.mark.asyncio
async def test_agent_executes_tool_loop_and_returns_final_answer(tmp_path: Path):
    settings = Settings(docs_dir=str(tmp_path), langfuse_enabled=False)
    qdrant = FakeQdrant(query_results=[qdrant_point(text="alpha fact", source="notes.txt", chunk_index=0)])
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
    clients = build_app_clients(qdrant=qdrant, ollama=ollama, ranker=FakeRanker())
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
    assert len(ollama.chat_calls) == 2


def test_ingestion_is_idempotent(tmp_path: Path):
    settings = Settings(
        docs_dir=str(tmp_path),
        langfuse_enabled=False,
        chunk_size_words=4,
        chunk_stride_words=3,
    )
    qdrant = FakeQdrant()
    ollama = FakeOllama([{"message": {"content": "unused", "tool_calls": []}}])
    clients = build_app_clients(qdrant=qdrant, ollama=ollama, ranker=FakeRanker())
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
    clients = build_app_clients(
        qdrant=qdrant,
        ollama=FakeOllama([{"message": {"content": "unused", "tool_calls": []}}]),
        ranker=FakeRanker(),
    )
    observability = Observability(settings)

    result = search_knowledge_base("alpha", clients, settings, observability)

    assert result.hit is True
    assert "notes.txt" in result.context
    assert result.matches[0].source == "notes.txt"
