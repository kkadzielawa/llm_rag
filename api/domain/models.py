from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class ModelDescriptor:
    """Metrics-safe model descriptor from controlled configuration."""

    id: str
    owner: str
    created: int = 0
    object: str = "model"

    def __post_init__(self) -> None:
        if not self.id:
            raise ValueError("model id is required")
        if not self.owner:
            raise ValueError("model owner is required")

    def as_api_response(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "object": self.object,
            "created": self.created,
            "owned_by": self.owner,
        }


@dataclass(frozen=True)
class ModelUsage:
    """Optional token counters from a model provider; metrics-safe as values."""

    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0

    def __post_init__(self) -> None:
        if min(self.prompt_tokens, self.completion_tokens, self.total_tokens) < 0:
            raise ValueError("token counts must be non-negative")


@dataclass(frozen=True)
class ModelList:
    data: tuple[ModelDescriptor, ...]
    object: str = "list"

    def as_api_response(self) -> dict[str, Any]:
        return {"object": self.object, "data": [model.as_api_response() for model in self.data]}
