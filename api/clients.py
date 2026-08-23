from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from config import Settings
from ollama import Client as OllamaClient
from providers.base import ChatProvider, EmbeddingProvider
from providers.ollama import OllamaProvider
from qdrant_client import QdrantClient
from qdrant_client.http import models


@dataclass
class AppClients:
    qdrant: QdrantClient
    chat_provider: ChatProvider
    embedding_provider: EmbeddingProvider
    ranker: Any


def build_clients(settings: Settings) -> AppClients:
    qdrant = QdrantClient(host=settings.qdrant_host, port=settings.qdrant_port)
    ollama = OllamaClient(host=settings.ollama_base_url)
    ollama_provider = OllamaProvider(ollama)
    try:
        from flashrank import Ranker

        ranker: Any = Ranker(model_name="ms-marco-MiniLM-L-12-v2", cache_dir="/app/flashrank_cache")
    except Exception:
        ranker = None
    return AppClients(
        qdrant=qdrant,
        chat_provider=ollama_provider,
        embedding_provider=ollama_provider,
        ranker=ranker,
    )


def ensure_collection(clients: AppClients, settings: Settings) -> None:
    if not clients.qdrant.collection_exists(settings.collection_name):
        clients.qdrant.create_collection(
            collection_name=settings.collection_name,
            vectors_config=models.VectorParams(
                size=settings.rag_vector_size,
                distance=models.Distance.COSINE,
            ),
        )
