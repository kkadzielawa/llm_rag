from __future__ import annotations

import os
from typing import Any

import pytest
from domain.chat import ChatMessage
from domain.provider import ChatProviderRequest, ModelIdentity, ProviderError
from providers.ollama import OllamaProvider

from tests.test_provider_contracts import (
    assert_chat_provider_contract,
    assert_embedding_provider_contract,
    assert_streaming_contract,
)

pytestmark = [pytest.mark.unit, pytest.mark.offline]


class FakeResponseError(Exception):
    def __init__(self, error: str, status_code: int) -> None:
        super().__init__(error)
        self.error = error
        self.status_code = status_code


class FakeOllamaClient:
    def __init__(self) -> None:
        self.chat_response: Any = {
            "message": {"role": "assistant", "content": "hello from provider"},
            "done_reason": "stop",
            "prompt_eval_count": 4,
            "eval_count": 3,
            "load_duration": 10,
            "prompt_eval_duration": 20,
            "eval_duration": 30,
            "total_duration": 60,
        }
        self.stream_chunks: list[dict[str, Any]] = [
            {"message": {"content": "hello "}, "done": False},
            {"message": {"content": ""}, "done": True, "done_reason": "stop"},
        ]
        self.embed_response: Any = {
            "embeddings": [[1.0, 0.0, 0.0]],
            "prompt_eval_count": 2,
            "total_duration": 11,
        }
        self.chat_calls: list[dict[str, Any]] = []

    def list(self) -> dict[str, Any]:
        return {"models": [{"model": "fake-chat"}, {"name": "fake-embed"}]}

    def show(self, model: str) -> dict[str, Any]:
        return {
            "capabilities": ["completion", "tools"],
            "model_info": {
                "llama.context_length": 4096,
                "nomic_bert.embedding_length": 3,
            },
        }

    def chat(
        self,
        model: str,
        messages: list[dict[str, Any]],
        tools: Any = None,
        stream: bool = False,
        options: dict[str, Any] | None = None,
    ) -> Any:
        self.chat_calls.append({"model": model, "messages": messages, "tools": tools, "stream": stream, "options": options})
        if stream:
            return iter(self.stream_chunks)
        return self.chat_response

    def embed(self, model: str, input: list[str]) -> Any:
        return {
            **self.embed_response,
            "embeddings": self.embed_response["embeddings"] * len(input),
        }

    def generate(self, model: str, prompt: str, keep_alive: Any) -> dict[str, Any]:
        return {"done": True, "load_duration": 5, "total_duration": 7}

    def ps(self) -> dict[str, Any]:
        return {"models": [{"model": "fake-chat"}]}


@pytest.mark.asyncio
async def test_ollama_chat_provider_contract_against_fake_transport():
    await assert_chat_provider_contract(OllamaProvider(FakeOllamaClient()))


@pytest.mark.asyncio
async def test_ollama_streaming_contract_against_fake_transport():
    await assert_streaming_contract(OllamaProvider(FakeOllamaClient()))


@pytest.mark.asyncio
async def test_ollama_embedding_provider_contract_against_fake_transport():
    await assert_embedding_provider_contract(OllamaProvider(FakeOllamaClient()))


@pytest.mark.asyncio
async def test_ollama_provider_captures_usage_and_nanosecond_timings():
    provider = OllamaProvider(FakeOllamaClient())
    request = ChatProviderRequest(
        model=ModelIdentity(provider=provider.provider_id, model_id="fake-chat"),
        messages=(ChatMessage(role="user", content="hello"),),
    )

    result = await provider.chat(request)

    assert result.usage.input_tokens == 4
    assert result.usage.output_tokens == 3
    assert result.usage.total_tokens == 7
    assert result.timings.load_ns == 10
    assert result.timings.prompt_eval_ns == 20
    assert result.timings.generation_ns == 30
    assert result.timings.total_ns == 60


@pytest.mark.asyncio
async def test_ollama_streaming_uses_provider_deltas():
    client = FakeOllamaClient()
    client.stream_chunks = [
        {"message": {"content": "hel"}, "done": False},
        {"message": {"content": "lo"}, "done": False},
        {"message": {"content": ""}, "done": True, "done_reason": "stop"},
    ]
    provider = OllamaProvider(client)
    request = ChatProviderRequest(
        model=ModelIdentity(provider=provider.provider_id, model_id="fake-chat"),
        messages=(ChatMessage(role="user", content="stream"),),
    )

    events = [event async for event in provider.stream_chat(request)]

    assert [event.delta for event in events if event.type == "content_delta"] == ["hel", "lo"]
    assert events[-1].final_result is not None
    assert events[-1].final_result.message.content == "hello"


@pytest.mark.asyncio
async def test_ollama_partial_chat_response_keeps_unknown_metrics_as_none():
    client = FakeOllamaClient()
    client.chat_response = {"message": {"content": "partial"}}
    provider = OllamaProvider(client)
    request = ChatProviderRequest(
        model=ModelIdentity(provider=provider.provider_id, model_id="fake-chat"),
        messages=(ChatMessage(role="user", content="hello"),),
    )

    result = await provider.chat(request)

    assert result.message.content == "partial"
    assert result.usage.input_tokens is None
    assert result.timings.total_ns is None


@pytest.mark.asyncio
async def test_ollama_malformed_chat_response_maps_to_provider_failure():
    client = FakeOllamaClient()
    client.chat_response = {"done_reason": "stop"}
    provider = OllamaProvider(client)
    request = ChatProviderRequest(
        model=ModelIdentity(provider=provider.provider_id, model_id="fake-chat"),
        messages=(ChatMessage(role="user", content="hello"),),
    )

    with pytest.raises(ProviderError) as exc_info:
        await provider.chat(request)

    assert exc_info.value.category == "provider_failure"
    assert exc_info.value.provider == provider.provider_id
    assert exc_info.value.model_id == "fake-chat"


@pytest.mark.asyncio
async def test_ollama_malformed_embedding_response_maps_to_provider_failure():
    client = FakeOllamaClient()
    client.embed_response = {"not_embeddings": []}
    provider = OllamaProvider(client)

    with pytest.raises(ProviderError) as exc_info:
        await provider.embed("fake-embed", ["hello"])

    assert exc_info.value.category == "provider_failure"
    assert exc_info.value.model_id == "fake-embed"


@pytest.mark.parametrize(
    ("status_code", "category"),
    [
        (404, "not_found"),
        (400, "invalid_request"),
        (429, "overloaded"),
        (504, "timeout"),
        (503, "unavailable"),
        (500, "provider_failure"),
    ],
)
@pytest.mark.asyncio
async def test_ollama_response_errors_are_normalized(status_code: int, category: str):
    class ErroringClient(FakeOllamaClient):
        def chat(self, *args: Any, **kwargs: Any) -> Any:
            raise FakeResponseError("provider said no", status_code)

    provider = OllamaProvider(ErroringClient())
    request = ChatProviderRequest(
        model=ModelIdentity(provider=provider.provider_id, model_id="fake-chat"),
        messages=(ChatMessage(role="user", content="hello"),),
    )

    with pytest.raises(ProviderError) as exc_info:
        await provider.chat(request)

    assert exc_info.value.category == category


@pytest.mark.asyncio
async def test_ollama_inspection_warm_running_and_unload_helpers():
    provider = OllamaProvider(FakeOllamaClient())

    capabilities = await provider.inspect_model("fake-chat")
    warm = await provider.warm("fake-chat")
    running = await provider.running_models()
    unloaded = await provider.unload("fake-chat")

    assert capabilities.supports("chat")
    assert capabilities.supports("tools")
    assert capabilities.context_length == 4096
    assert warm.ok is True
    assert running[0].model_id == "fake-chat"
    assert unloaded.ok is True


@pytest.mark.live_model
@pytest.mark.integration
@pytest.mark.skipif(not os.getenv("OLLAMA_LIVE_MODEL"), reason="set OLLAMA_LIVE_MODEL to run against live Ollama")
@pytest.mark.asyncio
async def test_ollama_provider_optional_live_chat_smoke():
    from ollama import Client

    model = os.environ["OLLAMA_LIVE_MODEL"]
    provider = OllamaProvider(Client(host=os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")))
    request = ChatProviderRequest(
        model=ModelIdentity(provider=provider.provider_id, model_id=model),
        messages=(ChatMessage(role="user", content="Say ok."),),
        max_tokens=4,
        temperature=0,
    )

    result = await provider.chat(request)

    assert result.message.role == "assistant"
    assert result.message.content
