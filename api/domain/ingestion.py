from __future__ import annotations

from dataclasses import dataclass
from typing import Literal


IngestionStatus = Literal["success", "error", "skipped"]


@dataclass(frozen=True)
class IngestionJobResult:
    status: IngestionStatus
    message: str
    document_id: str | None = None
    chunks_indexed: int = 0
    source: str | None = None

    def __post_init__(self) -> None:
        if self.status not in {"success", "error", "skipped"}:
            raise ValueError("unsupported ingestion status")
        if not self.message:
            raise ValueError("ingestion message is required")
        if self.chunks_indexed < 0:
            raise ValueError("chunks indexed must be non-negative")
