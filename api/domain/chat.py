from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Literal


ChatRole = Literal["system", "user", "assistant", "tool"]


@dataclass(frozen=True)
class ChatMessage:
    """Required role/content pair; content is redacted for metrics."""

    role: str
    content: str = ""

    def __post_init__(self) -> None:
        if not self.role:
            raise ValueError("chat message role is required")
        if self.content is None:
            raise ValueError("chat message content must not be None")

    def as_provider_dict(self) -> dict[str, str]:
        return {"role": self.role, "content": self.content}


@dataclass(frozen=True)
class ChatRequestRecord:
    """Boundary record for a chat request."""

    model: str
    messages: tuple[ChatMessage, ...]
    stream: bool = False

    def __post_init__(self) -> None:
        if not self.model:
            raise ValueError("chat request model is required")

    @classmethod
    def from_api_messages(
        cls,
        *,
        model: str,
        messages: list[Any],
        stream: bool,
    ) -> "ChatRequestRecord":
        return cls(
            model=model,
            messages=tuple(ChatMessage(role=message.role, content=message.content) for message in messages),
            stream=stream,
        )

    def provider_messages(self) -> list[dict[str, str]]:
        return [message.as_provider_dict() for message in self.messages]


@dataclass(frozen=True)
class ChatCompletionResult:
    """Current minimal OpenAI-style response; content is redacted for metrics."""

    text: str
    response_id: str = "chatcmpl"
    role: str = "assistant"

    def __post_init__(self) -> None:
        if not self.response_id:
            raise ValueError("chat response id is required")
        if not self.role:
            raise ValueError("chat response role is required")
        if self.text is None:
            raise ValueError("chat response text must not be None")

    def as_api_response(self) -> dict[str, Any]:
        return {
            "id": self.response_id,
            "choices": [{"message": {"role": self.role, "content": self.text}}],
        }


@dataclass(frozen=True)
class ChatStreamChunk:
    """Current minimal streaming chunk; content is redacted for metrics."""

    content: str
    response_id: str = "chatcmpl"

    def __post_init__(self) -> None:
        if not self.response_id:
            raise ValueError("stream chunk response id is required")
        if self.content is None:
            raise ValueError("stream chunk content must not be None")

    def as_sse_payload(self) -> dict[str, Any]:
        return {"id": self.response_id, "choices": [{"delta": {"content": self.content}}]}
