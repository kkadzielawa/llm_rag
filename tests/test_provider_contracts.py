from __future__ import annotations

from collections.abc import AsyncIterator, Sequence

import pytest
from domain.chat import ChatMessage
from domain.provider import (
    ChatProviderRequest,
    ChatProviderResult,
    ChatProviderStreamEvent,
    EmbeddingBatch,
    EmbeddingDescriptor,
    ModelCapabilities,
    ModelHealth,
    ModelIdentity,
    ProviderError,
    ProviderErrorCategory,
    ProviderTimings,
    ProviderToolCall,
    ProviderUsage,
)
from providers.base import ChatProvider, EmbeddingProvider

pytestmark = [pytest.mark.unit, pytest.mark.offline]


class ContractChatProvider:
    provider_id = "contract-fake"

    def __init__(self, error: ProviderErrorCategory | None = None) -> None:
        self.model = ModelIdentity(provider=self.provider_id, model_id="fake-chat")
        self.error = error

    async def list_models(self) -> Sequence[ModelIdentity]:
        return [self.model]

    async def chat(self, request: ChatProviderRequest) -> ChatProviderResult:
        if self.error is not None:
            raise ProviderError(
                self.error, f"{self.error} mapped", provider=self.provider_id, model_id=request.model.model_id
            )
        return ChatProviderResult(
            model=request.model,
            message=ChatMessage(role="assistant", content="hello from provider"),
            finish_reason="stop",
            usage=ProviderUsage(input_tokens=4, output_tokens=3, total_tokens=7),
            timings=ProviderTimings(load_ns=10, prompt_eval_ns=20, generation_ns=30, total_ns=60),
        )

    async def stream_chat(self, request: ChatProviderRequest) -> AsyncIterator[ChatProviderStreamEvent]:
        yield ChatProviderStreamEvent(type="message_start", model=request.model)
        yield ChatProviderStreamEvent(type="content_delta", model=request.model, delta="hello ")
        final = ChatProviderResult(
            model=request.model,
            message=ChatMessage(role="assistant", content="hello stream"),
            finish_reason="stop",
        )
        yield ChatProviderStreamEvent(type="message_end", model=request.model, final_result=final)

    async def warm(self, model_id: str) -> ModelHealth:
        return ModelHealth(model=ModelIdentity(provider=self.provider_id, model_id=model_id), ok=True)


class ContractEmbeddingProvider:
    provider_id = "contract-fake"

    async def describe(self, model_id: str) -> EmbeddingDescriptor:
        return EmbeddingDescriptor(model=ModelIdentity(provider=self.provider_id, model_id=model_id), dimensions=3)

    async def embed(self, model_id: str, texts: Sequence[str]) -> EmbeddingBatch:
        model = ModelIdentity(provider=self.provider_id, model_id=model_id)
        return EmbeddingBatch(model=model, vectors=tuple((1.0, 0.0, float(index)) for index, _ in enumerate(texts)))


async def assert_chat_provider_contract(provider: ChatProvider) -> None:
    models = await provider.list_models()
    assert models

    request = ChatProviderRequest(
        model=models[0],
        messages=(ChatMessage(role="user", content="hello"),),
    )
    result = await provider.chat(request)
    assert result.model == request.model
    assert result.message.role == "assistant"
    assert result.usage.input_tokens is not None
    assert result.timings.generation_ns is not None


async def assert_streaming_contract(provider: ChatProvider) -> None:
    models = await provider.list_models()
    request = ChatProviderRequest(
        model=models[0],
        messages=(ChatMessage(role="user", content="stream"),),
    )
    events = [event async for event in provider.stream_chat(request)]

    assert [event.type for event in events] == ["message_start", "content_delta", "message_end"]
    assert events[1].delta == "hello "
    assert events[-1].final_result is not None
    assert events[-1].final_result.finish_reason == "stop"


async def assert_embedding_provider_contract(provider: EmbeddingProvider) -> None:
    descriptor = await provider.describe("fake-embed")
    batch = await provider.embed("fake-embed", ["a", "b"])

    assert descriptor.dimensions == 3
    assert batch.model == descriptor.model
    assert len(batch.vectors) == 2
    assert all(len(vector) == descriptor.dimensions for vector in batch.vectors)


@pytest.mark.asyncio
async def test_chat_provider_contract_valid_result():
    await assert_chat_provider_contract(ContractChatProvider())


@pytest.mark.asyncio
async def test_chat_provider_contract_streaming_completion():
    await assert_streaming_contract(ContractChatProvider())


@pytest.mark.asyncio
async def test_embedding_provider_contract_valid_batch():
    await assert_embedding_provider_contract(ContractEmbeddingProvider())


@pytest.mark.parametrize(
    "category",
    [
        "unavailable",
        "not_found",
        "incompatible",
        "overloaded",
        "timeout",
        "invalid_request",
        "provider_failure",
    ],
)
@pytest.mark.asyncio
async def test_provider_error_categories_are_normalized(category: ProviderErrorCategory):
    provider = ContractChatProvider(error=category)
    request = ChatProviderRequest(
        model=ModelIdentity(provider=provider.provider_id, model_id="fake-chat"),
        messages=(ChatMessage(role="user", content="hello"),),
    )

    with pytest.raises(ProviderError) as exc_info:
        await provider.chat(request)

    assert exc_info.value.category == category
    assert exc_info.value.provider == provider.provider_id
    assert exc_info.value.model_id == "fake-chat"


def test_missing_provider_metrics_are_unknown_not_zero():
    result = ChatProviderResult(
        model=ModelIdentity(provider="contract-fake", model_id="fake-chat"),
        message=ChatMessage(role="assistant", content="no metrics"),
    )

    assert result.usage.input_tokens is None
    assert result.usage.output_tokens is None
    assert result.usage.total_tokens is None
    assert result.timings.load_ns is None
    assert result.timings.total_ns is None


def test_model_capabilities_and_tool_calls_are_normalized():
    capabilities = ModelCapabilities(values=frozenset({"chat", "tools"}), context_length=8192)
    result = ChatProviderResult(
        model=ModelIdentity(provider="contract-fake", model_id="fake-chat"),
        message=ChatMessage(role="assistant", content=""),
        finish_reason="tool_calls",
        tool_calls=(ProviderToolCall(name="search_knowledge_base", arguments={"query": "alpha"}),),
    )

    assert capabilities.supports("tools")
    assert result.tool_calls[0].arguments["query"] == "alpha"


@pytest.mark.parametrize(
    "factory",
    [
        lambda: ModelIdentity(provider="", model_id="fake"),
        lambda: ModelCapabilities(values=frozenset({"chat"}), context_length=0),
        lambda: ProviderUsage(input_tokens=-1),
        lambda: ProviderTimings(total_ns=-1),
        lambda: ProviderToolCall(name=""),
        lambda: ChatProviderRequest(
            model=ModelIdentity(provider="fake", model_id="fake-chat"),
            messages=(),
        ),
        lambda: ChatProviderResult(
            model=ModelIdentity(provider="fake", model_id="fake-chat"),
            message=ChatMessage(role="user", content="wrong role"),
        ),
        lambda: ChatProviderResult(
            model=ModelIdentity(provider="fake", model_id="fake-chat"),
            message=ChatMessage(role="assistant", content=""),
            finish_reason="tool_calls",
        ),
        lambda: ChatProviderStreamEvent(
            type="content_delta",
            model=ModelIdentity(provider="fake", model_id="fake-chat"),
        ),
        lambda: EmbeddingDescriptor(model=ModelIdentity(provider="fake", model_id="fake-embed"), dimensions=0),
        lambda: EmbeddingBatch(model=ModelIdentity(provider="fake", model_id="fake-embed"), vectors=()),
        lambda: ModelHealth(model=ModelIdentity(provider="fake", model_id="fake-chat"), ok=False),
        lambda: ProviderError("unavailable", "", provider="fake"),  # type: ignore[arg-type]
    ],
)
def test_provider_records_reject_invalid_states(factory):
    with pytest.raises(ValueError):
        factory()
