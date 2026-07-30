from __future__ import annotations

from dataclasses import dataclass, asdict
from typing import Any

from flashrank import RerankRequest

from clients import AppClients
from config import Settings
from observability import Observability


@dataclass
class RetrievedChunk:
    text: str
    source: str
    source_path: str | None
    doc_id: str | None
    chunk_id: str | None
    chunk_index: int | None
    vector_score: float | None
    rerank_score: float | None = None


@dataclass
class RetrievalResult:
    hit: bool
    context: str
    matches: list[RetrievedChunk]
    reason: str = ""

    def as_dict(self) -> dict[str, Any]:
        return {
            "hit": self.hit,
            "context": self.context,
            "reason": self.reason,
            "matches": [asdict(match) for match in self.matches],
        }


def _format_chunk(match: RetrievedChunk) -> str:
    source_bits = [f"source={match.source}"]
    if match.chunk_index is not None:
        source_bits.append(f"chunk={match.chunk_index + 1}")
    if match.vector_score is not None:
        source_bits.append(f"vector_score={match.vector_score:.4f}")
    if match.rerank_score is not None:
        source_bits.append(f"rerank_score={match.rerank_score:.4f}")
    return f"[{' | '.join(source_bits)}]\n{match.text}"


def search_knowledge_base(
    query: str,
    clients: AppClients,
    settings: Settings,
    observability: Observability,
    parent_observation: object | None = None,
) -> RetrievalResult:
    with observability.span(
        parent_observation,
        name="search_knowledge_base",
        as_type="span",
        input={"query": query},
    ) as span:
        try:
            query_input = f"search_query: {query}"
            with observability.span(span, name="embed_query", as_type="embedding", input={"query": query}) as embed_span:
                embed_res = clients.ollama.embed(model=settings.embedding_model, input=query_input)
                vector = embed_res["embeddings"][0]
                embed_span.update(output={"dimensions": len(vector)})

            qdrant_results = clients.qdrant.query_points(
                collection_name=settings.collection_name,
                query=vector,
                limit=settings.rag_vector_top_k,
            ).points

            if not qdrant_results:
                return RetrievalResult(hit=False, context="No internal data found.", matches=[], reason="no_results")

            top_score = qdrant_results[0].score or 0.0
            if hasattr(span, "update"):
                span.update(output={"top_vector_score": top_score})
            if top_score < settings.rag_vector_score_threshold:
                return RetrievalResult(hit=False, context="No internal data found.", matches=[], reason="low_vector_score")

            unique_passages: dict[str, Any] = {}
            for hit in qdrant_results:
                text = hit.payload.get("text") if hit.payload else None
                if text and text not in unique_passages:
                    unique_passages[text] = hit

            passages = []
            ordered_chunks: list[RetrievedChunk] = []
            for index, (text, hit) in enumerate(unique_passages.items()):
                payload = hit.payload or {}
                chunk = RetrievedChunk(
                    text=text,
                    source=payload.get("source", "unknown"),
                    source_path=payload.get("source_path"),
                    doc_id=payload.get("doc_id"),
                    chunk_id=payload.get("chunk_id"),
                    chunk_index=payload.get("chunk_index"),
                    vector_score=hit.score,
                )
                ordered_chunks.append(chunk)
                passages.append({"id": str(index), "text": text, "meta": payload})

            rerank_scores: dict[str, float] = {}
            if clients.ranker is not None and passages:
                rerank_request = RerankRequest(query=query, passages=passages)
                reranked = clients.ranker.rerank(rerank_request)
                if reranked:
                    best_score = reranked[0].get("score", 0.0)
                    if hasattr(span, "update"):
                        span.update(output={"best_rerank_score": best_score})
                    if best_score < settings.rag_rerank_score_threshold:
                        return RetrievalResult(
                            hit=False,
                            context="No internal data found.",
                            matches=[],
                            reason="low_rerank_score",
                        )
                    for item in reranked:
                        rerank_scores[str(item.get("id"))] = float(item.get("score", 0.0))
            else:
                rerank_scores = {str(i): match.vector_score or 0.0 for i, match in enumerate(ordered_chunks)}

            for idx, match in enumerate(ordered_chunks):
                match.rerank_score = rerank_scores.get(str(idx))

            top_matches = sorted(
                ordered_chunks,
                key=lambda chunk: (
                    chunk.rerank_score if chunk.rerank_score is not None else (chunk.vector_score or 0.0)
                ),
                reverse=True,
            )[: settings.rag_return_top_k]
            if not top_matches:
                return RetrievalResult(hit=False, context="No internal data found.", matches=[], reason="no_reranked_results")

            context = "\n\n".join(_format_chunk(match) for match in top_matches)
            if hasattr(span, "update"):
                span.update(output={"selected_sources": [match.source for match in top_matches]})
            return RetrievalResult(hit=True, context=context, matches=top_matches)
        except Exception as exc:
            if hasattr(span, "update"):
                span.update(output={"error": str(exc)})
            return RetrievalResult(hit=False, context=f"No internal data found. {exc}", matches=[], reason="error")


def retrieval_summary(result: RetrievalResult) -> dict[str, Any]:
    return result.as_dict()
