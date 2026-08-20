from __future__ import annotations

from collections.abc import AsyncIterator, Sequence
from typing import Protocol

from domain.provider import (
    ChatProviderRequest,
    ChatProviderResult,
    ChatProviderStreamEvent,
    EmbeddingBatch,
    EmbeddingDescriptor,
    ModelHealth,
    ModelIdentity,
)


class ChatProvider(Protocol):
    """Async port implemented by generation model providers."""

    provider_id: str

    async def list_models(self) -> Sequence[ModelIdentity]:
        """Return installed or otherwise selectable chat-capable models."""
        ...

    async def chat(self, request: ChatProviderRequest) -> ChatProviderResult:
        """Return a complete chat response."""
        ...

    async def stream_chat(self, request: ChatProviderRequest) -> AsyncIterator[ChatProviderStreamEvent]:
        """Yield provider deltas and a final message_end event."""
        ...

    async def warm(self, model_id: str) -> ModelHealth:
        """Load or probe a model before routing production traffic to it."""
        ...


class EmbeddingProvider(Protocol):
    """Async port implemented by embedding model providers."""

    provider_id: str

    async def describe(self, model_id: str) -> EmbeddingDescriptor:
        """Return embedding dimensions and provider identity for a model."""
        ...

    async def embed(self, model_id: str, texts: Sequence[str]) -> EmbeddingBatch:
        """Return one vector per input text."""
        ...
