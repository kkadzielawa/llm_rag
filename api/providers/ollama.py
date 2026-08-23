from __future__ import annotations

import json
from collections.abc import AsyncIterator, Iterable, Mapping, Sequence
from typing import Any

from domain.chat import ChatMessage
from domain.provider import (
    ChatProviderRequest,
    ChatProviderResult,
    ChatProviderStreamEvent,
    EmbeddingBatch,
    EmbeddingDescriptor,
    FinishReason,
    ModelCapabilities,
    ModelHealth,
    ModelIdentity,
    ProviderCapability,
    ProviderError,
    ProviderErrorCategory,
    ProviderTimings,
    ProviderToolCall,
    ProviderUsage,
)


class OllamaProvider:
    """Provider adapter that contains all direct Ollama SDK access."""

    provider_id = "ollama"

    def __init__(self, client: Any) -> None:
        self._client = client

    async def list_models(self) -> Sequence[ModelIdentity]:
        response = await self._call(self._client.list)
        data = _plain_data(response)
        models = data.get("models") if isinstance(data, dict) else None
        if not isinstance(models, list):
            raise self._provider_failure("Ollama list response did not include a models list")

        identities: list[ModelIdentity] = []
        for item in models:
            model = _model_name(item)
            if model:
                identities.append(ModelIdentity(provider=self.provider_id, model_id=model))
        return identities

    async def inspect_model(self, model_id: str) -> ModelCapabilities:
        response = await self._call(self._client.show, model=model_id)
        data = _plain_data(response)
        if not isinstance(data, dict):
            raise self._provider_failure("Ollama show response was not an object", model_id=model_id)

        raw_capabilities = data.get("capabilities") or ()
        values: set[ProviderCapability] = {"model_inspection", "warm"}
        if isinstance(raw_capabilities, list):
            if "completion" in raw_capabilities or "chat" in raw_capabilities:
                values.add("chat")
                values.add("streaming")
            if "tools" in raw_capabilities:
                values.add("tools")
            if "embedding" in raw_capabilities or "embeddings" in raw_capabilities:
                values.add("embeddings")

        context_length = _context_length(data)
        return ModelCapabilities(values=frozenset(values), context_length=context_length)

    async def chat(self, request: ChatProviderRequest) -> ChatProviderResult:
        response = await self._call(
            self._client.chat,
            model=request.model.model_id,
            messages=[message.as_provider_dict() for message in request.messages],
            tools=list(request.tools) if request.tools else None,
            stream=False,
            **_options_kwargs(request),
        )
        return self._chat_result(response, request.model)

    async def stream_chat(self, request: ChatProviderRequest) -> AsyncIterator[ChatProviderStreamEvent]:
        yield ChatProviderStreamEvent(type="message_start", model=request.model)

        iterator = await self._call(
            self._client.chat,
            model=request.model.model_id,
            messages=[message.as_provider_dict() for message in request.messages],
            tools=list(request.tools) if request.tools else None,
            stream=True,
            **_options_kwargs(request),
        )
        if not isinstance(iterator, Iterable):
            raise self._provider_failure("Ollama streaming response was not iterable", model_id=request.model.model_id)

        content_parts: list[str] = []
        tool_calls: list[ProviderToolCall] = []
        last_chunk: Any = {}

        stream_iter = iter(iterator)
        while True:
            try:
                has_item, chunk = _next_chunk(stream_iter)
            except Exception as exc:
                raise _map_provider_error(exc, provider=self.provider_id, model_id=request.model.model_id) from exc
            if not has_item:
                break
            last_chunk = chunk
            data = _plain_data(chunk)
            if not isinstance(data, dict):
                raise self._provider_failure("Ollama stream chunk was not an object", model_id=request.model.model_id)

            raw_message = data.get("message") or {}
            message = _plain_data(raw_message)
            if not isinstance(message, dict):
                raise self._provider_failure("Ollama stream chunk message was not an object", model_id=request.model.model_id)

            delta = message.get("content")
            if isinstance(delta, str) and delta:
                content_parts.append(delta)
                yield ChatProviderStreamEvent(type="content_delta", model=request.model, delta=delta)

            for tool_call in _tool_calls_from_message(message, self.provider_id, request.model.model_id):
                tool_calls.append(tool_call)
                yield ChatProviderStreamEvent(type="tool_call", model=request.model, tool_call=tool_call)

        final = self._chat_result(
            {
                **(_plain_data(last_chunk) if isinstance(_plain_data(last_chunk), dict) else {}),
                "message": {
                    "role": "assistant",
                    "content": "".join(content_parts),
                    "tool_calls": [_tool_call_as_ollama(call) for call in tool_calls],
                },
            },
            request.model,
        )
        yield ChatProviderStreamEvent(type="message_end", model=request.model, final_result=final)

    async def warm(self, model_id: str) -> ModelHealth:
        try:
            response = await self._call(self._client.generate, model=model_id, prompt="", keep_alive="5m")
            return ModelHealth(
                model=ModelIdentity(provider=self.provider_id, model_id=model_id),
                ok=True,
                timings=_timings_from_data(_plain_data(response)),
            )
        except ProviderError as exc:
            return ModelHealth(
                model=ModelIdentity(provider=self.provider_id, model_id=model_id),
                ok=False,
                reason=str(exc),
            )

    async def running_models(self) -> Sequence[ModelIdentity]:
        response = await self._call(self._client.ps)
        data = _plain_data(response)
        models = data.get("models") if isinstance(data, dict) else None
        if not isinstance(models, list):
            raise self._provider_failure("Ollama ps response did not include a models list")
        return [ModelIdentity(provider=self.provider_id, model_id=model) for item in models if (model := _model_name(item))]

    async def unload(self, model_id: str) -> ModelHealth:
        try:
            response = await self._call(self._client.generate, model=model_id, prompt="", keep_alive=0)
            return ModelHealth(
                model=ModelIdentity(provider=self.provider_id, model_id=model_id),
                ok=True,
                timings=_timings_from_data(_plain_data(response)),
            )
        except AttributeError as exc:
            return ModelHealth(
                model=ModelIdentity(provider=self.provider_id, model_id=model_id),
                ok=False,
                reason=f"Ollama SDK does not support unload: {exc}",
            )
        except ProviderError as exc:
            return ModelHealth(
                model=ModelIdentity(provider=self.provider_id, model_id=model_id),
                ok=False,
                reason=str(exc),
            )

    async def describe(self, model_id: str) -> EmbeddingDescriptor:
        dimensions = await self._embedding_dimensions_from_show(model_id)
        if dimensions is None:
            batch = await self.embed(model_id, ["dimension probe"])
            dimensions = len(batch.vectors[0])
        return EmbeddingDescriptor(model=ModelIdentity(provider=self.provider_id, model_id=model_id), dimensions=dimensions)

    async def embed(self, model_id: str, texts: Sequence[str]) -> EmbeddingBatch:
        if not texts:
            raise ProviderError(
                "invalid_request",
                "embedding request requires at least one text",
                provider=self.provider_id,
                model_id=model_id,
            )
        response = await self._call(self._client.embed, model=model_id, input=list(texts))
        data = _plain_data(response)
        if not isinstance(data, dict) or not isinstance(data.get("embeddings"), list):
            raise self._provider_failure("Ollama embed response did not include embeddings", model_id=model_id)

        try:
            vectors = tuple(tuple(float(value) for value in vector) for vector in data["embeddings"])
        except (TypeError, ValueError) as exc:
            raise self._provider_failure(f"Ollama embed response contained invalid vectors: {exc}", model_id=model_id) from exc
        if len(vectors) != len(texts):
            raise self._provider_failure("Ollama embed response vector count did not match input count", model_id=model_id)
        return EmbeddingBatch(
            model=ModelIdentity(provider=self.provider_id, model_id=model_id),
            vectors=vectors,
            usage=_usage_from_data(data),
            timings=_timings_from_data(data),
        )

    async def _embedding_dimensions_from_show(self, model_id: str) -> int | None:
        try:
            response = await self._call(self._client.show, model=model_id)
        except (AttributeError, ProviderError):
            return None
        data = _plain_data(response)
        if not isinstance(data, dict):
            return None
        model_info = data.get("model_info")
        if not isinstance(model_info, dict):
            return None
        for key in ("embedding_length", "bert.embedding_length", "nomic_bert.embedding_length"):
            value = model_info.get(key)
            if isinstance(value, int) and value > 0:
                return value
        for key, value in model_info.items():
            if key.endswith(".embedding_length") and isinstance(value, int) and value > 0:
                return value
        return None

    async def _call(self, func: Any, *args: Any, **kwargs: Any) -> Any:
        try:
            return func(*args, **kwargs)
        except ProviderError:
            raise
        except Exception as exc:
            raise _map_provider_error(exc, provider=self.provider_id, model_id=kwargs.get("model")) from exc

    def _chat_result(self, response: Any, model: ModelIdentity) -> ChatProviderResult:
        data = _plain_data(response)
        if not isinstance(data, dict):
            raise self._provider_failure("Ollama chat response was not an object", model_id=model.model_id)
        raw_message = data.get("message")
        if raw_message is None:
            raise self._provider_failure("Ollama chat response did not include a message", model_id=model.model_id)
        message = _plain_data(raw_message)
        if not isinstance(message, dict):
            raise self._provider_failure("Ollama chat message was not an object", model_id=model.model_id)

        content = message.get("content", "")
        if content is None:
            content = ""
        if not isinstance(content, str):
            raise self._provider_failure("Ollama chat message content was not text", model_id=model.model_id)

        tool_calls = tuple(_tool_calls_from_message(message, self.provider_id, model.model_id))
        return ChatProviderResult(
            model=model,
            message=ChatMessage(role="assistant", content=content),
            finish_reason=_finish_reason(data, has_tool_calls=bool(tool_calls)),
            tool_calls=tool_calls,
            usage=_usage_from_data(data),
            timings=_timings_from_data(data),
        )

    def _provider_failure(self, message: str, *, model_id: str | None = None) -> ProviderError:
        return ProviderError("provider_failure", message, provider=self.provider_id, model_id=model_id)


def _plain_data(value: Any) -> Any:
    if hasattr(value, "model_dump"):
        return value.model_dump(exclude_none=True)
    if isinstance(value, Mapping):
        return {key: _plain_data(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_plain_data(item) for item in value]
    return value


def _model_name(item: Any) -> str | None:
    data = _plain_data(item)
    if isinstance(data, dict):
        value = data.get("model") or data.get("name")
        return str(value) if value else None
    value = getattr(item, "model", None) or getattr(item, "name", None)
    return str(value) if value else None


def _context_length(data: dict[str, Any]) -> int | None:
    model_info = data.get("model_info")
    if not isinstance(model_info, dict):
        return None
    for key in ("llama.context_length", "context_length", "num_ctx"):
        value = model_info.get(key)
        if isinstance(value, int) and value > 0:
            return value
    for key, value in model_info.items():
        if key.endswith(".context_length") and isinstance(value, int) and value > 0:
            return value
    return None


def _options_kwargs(request: ChatProviderRequest) -> dict[str, Any]:
    options: dict[str, Any] = {}
    if request.max_tokens is not None:
        options["num_predict"] = request.max_tokens
    if request.temperature is not None:
        options["temperature"] = request.temperature
    return {"options": options} if options else {}


def _usage_from_data(data: Any) -> ProviderUsage:
    if not isinstance(data, dict):
        return ProviderUsage()
    input_tokens = _int_or_none(data.get("prompt_eval_count"))
    output_tokens = _int_or_none(data.get("eval_count"))
    total_tokens = _int_or_none(data.get("total_tokens"))
    if total_tokens is None and input_tokens is not None and output_tokens is not None:
        total_tokens = input_tokens + output_tokens
    return ProviderUsage(input_tokens=input_tokens, output_tokens=output_tokens, total_tokens=total_tokens)


def _timings_from_data(data: Any) -> ProviderTimings:
    if not isinstance(data, dict):
        return ProviderTimings()
    return ProviderTimings(
        load_ns=_int_or_none(data.get("load_duration")),
        prompt_eval_ns=_int_or_none(data.get("prompt_eval_duration")),
        generation_ns=_int_or_none(data.get("eval_duration")),
        total_ns=_int_or_none(data.get("total_duration")),
    )


def _int_or_none(value: Any) -> int | None:
    if value is None:
        return None
    if isinstance(value, bool):
        return None
    try:
        result = int(value)
    except (TypeError, ValueError):
        return None
    return result if result >= 0 else None


def _tool_calls_from_message(message: dict[str, Any], provider: str, model_id: str) -> list[ProviderToolCall]:
    raw_tool_calls = message.get("tool_calls") or []
    if not isinstance(raw_tool_calls, list):
        raise ProviderError("provider_failure", "Ollama tool_calls field was not a list", provider=provider, model_id=model_id)

    tool_calls: list[ProviderToolCall] = []
    for raw_call in raw_tool_calls:
        call = _plain_data(raw_call)
        if not isinstance(call, dict):
            raise ProviderError("provider_failure", "Ollama tool call was not an object", provider=provider, model_id=model_id)
        function = call.get("function")
        if not isinstance(function, dict):
            raise ProviderError(
                "provider_failure",
                "Ollama tool call did not include a function object",
                provider=provider,
                model_id=model_id,
            )
        name = function.get("name")
        if not isinstance(name, str) or not name:
            raise ProviderError("provider_failure", "Ollama tool call function name was missing", provider=provider, model_id=model_id)
        tool_calls.append(
            ProviderToolCall(
                name=name,
                arguments=_arguments(function.get("arguments")),
                call_id=str(call["id"]) if call.get("id") else None,
            )
        )
    return tool_calls


def _arguments(value: Any) -> Mapping[str, Any]:
    if value is None:
        return {}
    if isinstance(value, Mapping):
        return dict(value)
    if isinstance(value, str):
        try:
            parsed = json.loads(value)
        except json.JSONDecodeError:
            return {"raw": value}
        return parsed if isinstance(parsed, dict) else {"value": parsed}
    return {"value": value}


def _tool_call_as_ollama(call: ProviderToolCall) -> dict[str, Any]:
    payload: dict[str, Any] = {"function": {"name": call.name, "arguments": dict(call.arguments)}}
    if call.call_id is not None:
        payload["id"] = call.call_id
    return payload


def _finish_reason(data: dict[str, Any], *, has_tool_calls: bool) -> FinishReason:
    if has_tool_calls:
        return "tool_calls"
    raw_reason = data.get("done_reason") or data.get("finish_reason")
    if raw_reason == "stop":
        return "stop"
    if raw_reason in {"length", "max_tokens"}:
        return "length"
    if raw_reason == "content_filter":
        return "content_filter"
    if raw_reason == "error":
        return "error"
    return "unknown"


def _next_chunk(iterator: Any) -> tuple[bool, Any]:
    try:
        return True, next(iterator)
    except StopIteration:
        return False, None


def _map_provider_error(exc: Exception, *, provider: str, model_id: str | None) -> ProviderError:
    status_code = getattr(exc, "status_code", None)
    message = str(getattr(exc, "error", None) or exc)
    category: ProviderErrorCategory
    retryable = False

    if status_code == 404:
        category = "not_found"
    elif status_code in {400, 422}:
        category = "invalid_request"
    elif status_code in {408, 504}:
        category = "timeout"
        retryable = True
    elif status_code == 429:
        category = "overloaded"
        retryable = True
    elif status_code in {500, 502, 503}:
        category = "provider_failure" if status_code == 500 else "unavailable"
        retryable = status_code != 500
    else:
        name = type(exc).__name__.lower()
        text = message.lower()
        if "timeout" in name or "timeout" in text:
            category = "timeout"
            retryable = True
        elif any(fragment in text for fragment in ("connection", "connect", "refused", "unavailable")):
            category = "unavailable"
            retryable = True
        elif isinstance(exc, ValueError):
            category = "invalid_request"
        else:
            category = "provider_failure"

    return ProviderError(category, message or type(exc).__name__, provider=provider, model_id=model_id, retryable=retryable)
