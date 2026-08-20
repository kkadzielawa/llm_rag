from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any


@dataclass
class RetrievedChunk:
    """Retrieved document text and citation metadata."""

    text: str
    source: str
    source_path: str | None
    doc_id: str | None
    chunk_id: str | None
    chunk_index: int | None
    vector_score: float | None
    rerank_score: float | None = None

    def __post_init__(self) -> None:
        if not self.text:
            raise ValueError("retrieved chunk text is required")
        if not self.source:
            raise ValueError("retrieved chunk source is required")
        if self.chunk_index is not None and self.chunk_index < 0:
            raise ValueError("chunk index must be non-negative")

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class RetrievalResult:
    hit: bool
    context: str
    matches: list[RetrievedChunk]
    reason: str = ""

    def __post_init__(self) -> None:
        if self.hit and not self.matches:
            raise ValueError("retrieval hit requires at least one match")
        if not self.hit and self.matches:
            raise ValueError("retrieval miss must not include matches")

    def as_dict(self) -> dict[str, Any]:
        return {
            "hit": self.hit,
            "context": self.context,
            "reason": self.reason,
            "matches": [match.as_dict() for match in self.matches],
        }
