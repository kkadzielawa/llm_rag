from __future__ import annotations

import asyncio
import datetime as dt
import os
import threading
import uuid
from pathlib import Path
from typing import Any

from clients import AppClients
from config import Settings
from domain.ingestion import IngestionJobResult
from observability import Observability
from pypdf import PdfReader
from qdrant_client.http import models
from utils import is_hidden_path, normalize_whitespace, stable_hash, truncate_text
from watchdog.events import PatternMatchingEventHandler
from watchdog.observers.polling import PollingObserver as Observer

IngestResult = IngestionJobResult


def read_file_text(filepath: str) -> str:
    if filepath.lower().endswith(".pdf"):
        reader = PdfReader(filepath)
        return normalize_whitespace(" ".join(page.extract_text() for page in reader.pages if page.extract_text()))

    try:
        with open(filepath, encoding="utf-8") as handle:
            return handle.read()
    except Exception:
        with open(filepath, encoding="latin-1") as handle:
            return handle.read()


def chunk_text(text: str, chunk_size_words: int, chunk_stride_words: int) -> list[str]:
    words = text.split()
    if not words:
        return []
    if chunk_stride_words <= 0 or chunk_stride_words > chunk_size_words:
        chunk_stride_words = chunk_size_words
    chunks: list[str] = []
    for start in range(0, len(words), chunk_stride_words):
        chunk = words[start : start + chunk_size_words]
        if not chunk:
            break
        chunks.append(" ".join(chunk))
        if start + chunk_size_words >= len(words):
            break
    return chunks


def make_document_id(filepath: str, content_hash: str) -> str:
    normalized_path = str(Path(filepath).resolve())
    return stable_hash(f"{normalized_path}::{content_hash}")


def make_chunk_id(document_id: str, chunk_index: int) -> str:
    return str(uuid.UUID(hex=stable_hash(f"{document_id}:{chunk_index}")[:32]))


def should_skip_file(filepath: str) -> bool:
    return is_hidden_path(filepath) or not os.path.isfile(filepath)


def delete_existing_document_points(clients: AppClients, settings: Settings, document_id: str) -> int:
    existing_points, _ = clients.qdrant.scroll(
        collection_name=settings.collection_name,
        scroll_filter=models.Filter(
            must=[models.FieldCondition(key="doc_id", match=models.MatchValue(value=document_id))]
        ),
        limit=1000,
        with_payload=False,
        with_vectors=False,
    )
    if not existing_points:
        return 0
    clients.qdrant.delete(
        collection_name=settings.collection_name,
        points_selector=models.PointIdsList(points=[point.id for point in existing_points]),
    )
    return len(existing_points)


def _run_provider_call(coro: Any) -> Any:
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return asyncio.run(coro)

    result: dict[str, Any] = {}

    def runner() -> None:
        try:
            result["value"] = asyncio.run(coro)
        except Exception as exc:  # pragma: no cover - re-raised in caller thread
            result["error"] = exc

    thread = threading.Thread(target=runner)
    thread.start()
    thread.join()
    if "error" in result:
        raise result["error"]
    return result["value"]


def _embed_chunk(clients: AppClients, settings: Settings, chunk: str) -> list[float]:
    embed_res = _run_provider_call(clients.embedding_provider.embed(settings.embedding_model, [chunk]))
    return list(embed_res.vectors[0])


def ingest_file(
    filepath: str,
    clients: AppClients,
    settings: Settings,
    observability: Observability,
    parent_observation: object | None = None,
) -> IngestResult:
    if should_skip_file(filepath):
        return IngestResult(status="skipped", message="Skipped non-file or hidden file.")

    source = os.path.basename(filepath)
    with observability.span(
        parent_observation,
        name="ingest_file",
        as_type="span",
        input={"source": source},
    ) as span:
        try:
            text = read_file_text(filepath)
            if not text.strip():
                return IngestResult(status="skipped", message="No text content found.", source=source)

            content_hash = stable_hash(text)
            document_id = make_document_id(filepath, content_hash)
            delete_existing_document_points(clients, settings, document_id)
            chunks = chunk_text(text, settings.chunk_size_words, settings.chunk_stride_words)

            if not chunks:
                return IngestResult(
                    status="skipped", message="No chunks generated.", document_id=document_id, source=source
                )

            points = []
            for index, chunk in enumerate(chunks):
                with observability.span(
                    span,
                    name="embed_chunk",
                    as_type="embedding",
                    input={"source": source, "chunk_index": index, "text": truncate_text(chunk, 500)},
                ) as embed_span:
                    vector = _embed_chunk(clients, settings, chunk)
                    embed_span.update(output={"dimensions": len(vector)})
                points.append(
                    models.PointStruct(
                        id=make_chunk_id(document_id, index),
                        vector=vector,
                        payload={
                            "text": chunk,
                            "source": source,
                            "source_path": str(Path(filepath).resolve()),
                            "doc_id": document_id,
                            "chunk_id": make_chunk_id(document_id, index),
                            "content_hash": content_hash,
                            "chunk_index": index,
                            "chunk_count": len(chunks),
                            "ingested_at": dt.datetime.utcnow().isoformat(),
                        },
                    )
                )

            clients.qdrant.upsert(collection_name=settings.collection_name, points=points)
            if hasattr(span, "update"):
                span.update(output={"chunks_indexed": len(points), "source": source})
            return IngestResult(
                status="success",
                message=f"Indexed {len(points)} chunks from {source}.",
                document_id=document_id,
                chunks_indexed=len(points),
                source=source,
            )
        except Exception as exc:
            if hasattr(span, "update"):
                span.update(output={"error": str(exc)})
            return IngestResult(status="error", message=str(exc), source=source)


def ingest_directory(
    docs_dir: str,
    clients: AppClients,
    settings: Settings,
    observability: Observability,
    parent_observation: object | None = None,
) -> list[IngestResult]:
    results: list[IngestResult] = []
    for name in os.listdir(docs_dir):
        filepath = os.path.join(docs_dir, name)
        if os.path.isfile(filepath):
            results.append(ingest_file(filepath, clients, settings, observability, parent_observation))
    return results


def summarize_document(filename_hint: str, docs_dir: str) -> str:
    files = [os.path.join(docs_dir, name) for name in os.listdir(docs_dir)]
    files = [path for path in files if os.path.isfile(path)]
    if not files:
        return "Error: There are no files in the docs directory to summarize."

    target_file: str | None = None
    if filename_hint:
        hint = filename_hint.lower()
        for path in files:
            basename = os.path.basename(path).lower()
            if hint in os.path.splitext(basename)[0]:
                target_file = path
                break

    if target_file is None:
        target_file = max(files, key=os.path.getctime)

    try:
        text = read_file_text(target_file)
        return f"Contents of {os.path.basename(target_file)}:\n\n{text}"
    except Exception as exc:
        return f"Error reading file: {str(exc)}"


class DocHandler(PatternMatchingEventHandler):
    def __init__(self, clients: AppClients, settings: Settings, observability: Observability) -> None:
        super().__init__()
        self.clients = clients
        self.settings = settings
        self.observability = observability

    def _wait_for_stable_size(self, path: str) -> None:
        size = -1
        while True:
            try:
                current_size = os.path.getsize(path)
                if current_size == size:
                    break
                size = current_size
            except Exception:
                pass
            import time

            time.sleep(1)

    def on_created(self, event) -> None:
        if event.is_directory or should_skip_file(event.src_path):
            return
        self._wait_for_stable_size(event.src_path)
        ingest_file(event.src_path, self.clients, self.settings, self.observability)

    def on_modified(self, event) -> None:
        if event.is_directory or should_skip_file(event.src_path):
            return
        self._wait_for_stable_size(event.src_path)
        ingest_file(event.src_path, self.clients, self.settings, self.observability)


def start_watchdog(clients: AppClients, settings: Settings, observability: Observability) -> Observer:
    os.makedirs(settings.docs_dir, exist_ok=True)
    observer = Observer()
    observer.schedule(DocHandler(clients, settings, observability), path=settings.docs_dir, recursive=False)
    observer.start()
    return observer
