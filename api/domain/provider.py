from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any, Literal

from domain.chat import ChatMessage
from domain.models import ModelDescriptor

ProviderCapability = Literal["chat", "streaming", "tools", "embeddings", "model_inspection", "warm"]
ProviderErrorCategory = Literal[
    "unavailable",
    "not_found",
    "incompatible",
    "overloaded",
    "timeout",
    "invalid_request",
    "provider_failure",
]
FinishReason = Literal["stop", "length", "tool_calls", "content_filter", "error", "unknown"]
StreamEventType = Literal["message_start", "content_delta", "tool_call", "message_end", "error"]


@dataclass(frozen=True)
class ModelIdentity:
    """Stable model identity from a provider; metrics-safe except display_name."""

    provider: str
    model_id: str
    display_name: str | None = None

    def __post_init__(self) -> None:
        if not self.provider:
            raise ValueError("provider is required")
        if not self.model_id:
            raise ValueError("model id is required")

    def as_descriptor(self) -> ModelDescriptor:
        return ModelDescriptor(id=self.model_id, owner=self.provider)


@dataclass(frozen=True)
class ModelCapabilities:
    """Provider-neutral capabilities discovered from config or inspection."""

    values: frozenset[ProviderCapability]
    context_length: int | None = None

    def __post_init__(self) -> None:
        if self.context_length is not None and self.context_length <= 0:
            raise ValueError("context length must be positive when known")

    def supports(self, capability: ProviderCapability) -> bool:
        return capability in self.values


@dataclass(frozen=True)
class ProviderUsage:
    """Optional provider usage counters; unknown values remain None."""

    input_tokens: int | None = None
    output_tokens: int | None = None
    total_tokens: int | None = None

    def __post_init__(self) -> None:
        values = (self.input_tokens, self.output_tokens, self.total_tokens)
        if any(value is not None and value < 0 for value in values):
            raise ValueError("usage counters must be non-negative when known")


@dataclass(frozen=True)
class ProviderTimings:
    """Optional provider timings in nanoseconds; unknown values remain None."""

    load_ns: int | None = None
    prompt_eval_ns: int | None = None
    generation_ns: int | None = None
    total_ns: int | None = None

    def __post_init__(self) -> None:
        values = (self.load_ns, self.prompt_eval_ns, self.generation_ns, self.total_ns)
        if any(value is not None and value < 0 for value in values):
            raise ValueError("timings must be non-negative when known")


@dataclass(frozen=True)
class ProviderToolCall:
    """Normalized tool call request from a chat provider."""

    name: str
    arguments: Mapping[str, Any] = field(default_factory=dict)
    call_id: str | None = None

    def __post_init__(self) -> None:
        if not self.name:
            raise ValueError("tool call name is required")
        if self.call_id == "":
            raise ValueError("tool call id must be omitted or non-empty")


@dataclass(frozen=True)
class ChatProviderRequest:
    """Provider-neutral chat request; message content is redacted for metrics."""

    model: ModelIdentity
    messages: tuple[ChatMessage, ...]
    tools: tuple[Mapping[str, Any], ...] = ()
    max_tokens: int | None = None
    temperature: float | None = None

    def __post_init__(self) -> None:
        if not self.messages:
            raise ValueError("at least one chat message is required")
        if self.max_tokens is not None and self.max_tokens <= 0:
            raise ValueError("max tokens must be positive when set")
        if self.temperature is not None and self.temperature < 0:
            raise ValueError("temperature must be non-negative when set")


@dataclass(frozen=True)
class ChatProviderResult:
    """Final normalized chat response from any provider."""

    model: ModelIdentity
    message: ChatMessage
    finish_reason: FinishReason = "unknown"
    tool_calls: tuple[ProviderToolCall, ...] = ()
    usage: ProviderUsage = field(default_factory=ProviderUsage)
    timings: ProviderTimings = field(default_factory=ProviderTimings)

    def __post_init__(self) -> None:
        if self.message.role != "assistant":
            raise ValueError("chat provider result message must be from assistant")
        if self.finish_reason == "tool_calls" and not self.tool_calls:
            raise ValueError("tool_calls finish reason requires at least one tool call")


@dataclass(frozen=True)
class ChatProviderStreamEvent:
    """Normalized streaming event; final result appears only on message_end."""

    type: StreamEventType
    model: ModelIdentity
    delta: str | None = None
    tool_call: ProviderToolCall | None = None
    final_result: ChatProviderResult | None = None
    error: ProviderErrorCategory | None = None

    def __post_init__(self) -> None:
        if self.type == "content_delta" and self.delta is None:
            raise ValueError("content_delta events require delta text")
        if self.type == "tool_call" and self.tool_call is None:
            raise ValueError("tool_call events require a tool call")
        if self.type == "message_end" and self.final_result is None:
            raise ValueError("message_end events require a final result")
        if self.type == "error" and self.error is None:
            raise ValueError("error events require an error category")


@dataclass(frozen=True)
class EmbeddingDescriptor:
    """Provider-neutral embedding model metadata."""

    model: ModelIdentity
    dimensions: int

    def __post_init__(self) -> None:
        if self.dimensions <= 0:
            raise ValueError("embedding dimensions must be positive")


@dataclass(frozen=True)
class EmbeddingBatch:
    """Batch of embedding vectors normalized across providers."""

    model: ModelIdentity
    vectors: tuple[tuple[float, ...], ...]
    usage: ProviderUsage = field(default_factory=ProviderUsage)
    timings: ProviderTimings = field(default_factory=ProviderTimings)

    def __post_init__(self) -> None:
        if not self.vectors:
            raise ValueError("embedding batch requires at least one vector")
        expected = len(self.vectors[0])
        if expected == 0:
            raise ValueError("embedding vectors must not be empty")
        if any(len(vector) != expected for vector in self.vectors):
            raise ValueError("embedding vectors in a batch must have equal dimensions")


@dataclass(frozen=True)
class ModelHealth:
    """Warm/probe result for a candidate model."""

    model: ModelIdentity
    ok: bool
    reason: str | None = None
    timings: ProviderTimings = field(default_factory=ProviderTimings)

    def __post_init__(self) -> None:
        if not self.ok and not self.reason:
            raise ValueError("unhealthy model probes require a reason")


class ProviderError(Exception):
    """Normalized provider exception safe to catch at application boundaries."""

    def __init__(
        self,
        category: ProviderErrorCategory,
        message: str,
        *,
        provider: str,
        model_id: str | None = None,
        retryable: bool = False,
    ) -> None:
        if not message:
            raise ValueError("provider error message is required")
        if not provider:
            raise ValueError("provider is required")
        super().__init__(message)
        self.category = category
        self.provider = provider
        self.model_id = model_id
        self.retryable = retryable
