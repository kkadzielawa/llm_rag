from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from flashrank import Ranker
from ollama import Client as OllamaClient
from qdrant_client import QdrantClient
from qdrant_client.http import models

from config import Settings


@dataclass
class AppClients:
    qdrant: QdrantClient
    ollama: OllamaClient
    ranker: Any


def build_clients(settings: Settings) -> AppClients:
    qdrant = QdrantClient(host=settings.qdrant_host, port=settings.qdrant_port)
    ollama = OllamaClient(host=settings.ollama_base_url)
    try:
        ranker: Any = Ranker(model_name="ms-marco-MiniLM-L-12-v2", cache_dir="/app/flashrank_cache")
    except Exception:
        ranker = None
    return AppClients(qdrant=qdrant, ollama=ollama, ranker=ranker)


def ensure_collection(clients: AppClients, settings: Settings) -> None:
    if not clients.qdrant.collection_exists(settings.collection_name):
        clients.qdrant.create_collection(
            collection_name=settings.collection_name,
            vectors_config=models.VectorParams(
                size=settings.rag_vector_size,
                distance=models.Distance.COSINE,
            ),
        )

