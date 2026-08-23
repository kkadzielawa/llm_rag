from __future__ import annotations

import asyncio
import datetime as dt
from collections.abc import Callable
from typing import Any

from clients import AppClients
from config import Settings
from domain.agent import AgentRunResult, AgentStreamEvent
from domain.chat import ChatMessage
from domain.provider import ChatProviderRequest, ModelIdentity, ProviderToolCall
from observability import Observability
from tools import ToolContext, build_agent_tools, execute_tool_call
from utils import sanitize_messages, truncate_text

AgentResult = AgentRunResult
StreamEvent = AgentStreamEvent


def build_system_prompt(settings: Settings) -> str:
    return (
        "You are a precise Agentic AI.\n"
        "CRITICAL KNOWLEDGE RETRIEVAL RULES:\n"
        "1. If you are looking for a specific fact about a known entity or file and broad search keeps returning irrelevant text, "
        "switch to summarize_document immediately.\n"
        "2. Do not repeat the same query if it yields large irrelevant text. Change strategy.\n"
        "3. When you use retrieved internal context, cite the source filename and chunk number when possible.\n"
    )


def _merge_system_prompt(request_messages: list[dict[str, Any]], system_prompt: str) -> list[dict[str, Any]]:
    messages = list(request_messages)
    now = dt.datetime.now()
    time_context = (
        f"\n\n[SYSTEM CONTEXT: Today is {now.strftime('%A, %B %d, %Y at %I:%M %p')}. "
        "Use this absolute temporal anchor to calculate ages, dates, and relative time frames natively.]"
    )
    if messages and messages[0].get("role") == "system":
        messages[0] = {
            "role": "system",
            "content": system_prompt + "\n\n" + (messages[0].get("content") or "") + time_context,
        }
    else:
        messages.insert(0, {"role": "system", "content": system_prompt + time_context})
    return messages


def prune_context(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    if len(messages) <= 8:
        return messages
    sliced = messages[-7:]
    if sliced and sliced[0].get("role") == "tool":
        sliced = messages[-8:]
    return [messages[0]] + sliced


def _chunk_text_for_stream(text: str, chunk_size: int = 3) -> list[str]:
    words = text.split()
    if not words:
        return []
    return [" ".join(words[i : i + chunk_size]) + " " for i in range(0, len(words), chunk_size)]


def _provider_tool_call_as_agent_message(call: ProviderToolCall) -> dict[str, Any]:
    payload: dict[str, Any] = {"function": {"name": call.name, "arguments": dict(call.arguments)}}
    if call.call_id is not None:
        payload["id"] = call.call_id
    return payload


def _provider_request(messages: list[dict[str, Any]], settings: Settings, clients: AppClients) -> ChatProviderRequest:
    return ChatProviderRequest(
        model=ModelIdentity(provider=clients.chat_provider.provider_id, model_id=settings.chat_model),
        messages=tuple(ChatMessage(role=message["role"], content=message.get("content", "")) for message in messages),
        tools=tuple(build_agent_tools()),
    )


async def _emit(emit: Callable[[StreamEvent], Any] | None, event: StreamEvent) -> None:
    if emit is None:
        return
    result = emit(event)
    if asyncio.iscoroutine(result):
        await result


async def run_agent(
    request_messages: list[dict[str, Any]],
    clients: AppClients,
    settings: Settings,
    observability: Observability,
    parent_observation: object | None = None,
    emit: Callable[[StreamEvent], Any] | None = None,
) -> AgentResult:
    system_prompt = build_system_prompt(settings)
    messages = _merge_system_prompt(request_messages, system_prompt)
    tool_count = 0

    for loop_count in range(1, settings.agent_max_loops + 1):
        messages = prune_context(messages)
        await _emit(emit, StreamEvent(type="status", content="🔍 Thinking...\n" if loop_count == 1 else ""))

        with observability.span(
            parent_observation,
            name="model_provider.chat",
            as_type="generation",
            input={"messages": sanitize_messages(messages), "model": settings.chat_model},
        ) as generation:
            response = await clients.chat_provider.chat(_provider_request(messages, settings, clients))
            agent_message = {
                "role": response.message.role,
                "content": response.message.content,
                "tool_calls": [_provider_tool_call_as_agent_message(call) for call in response.tool_calls],
            }
            generation.update(
                output=truncate_text(agent_message.get("content", ""), 2000),
                metadata={"tool_calls": len(agent_message.get("tool_calls", []) or [])},
            )

        if not agent_message.get("tool_calls"):
            final_text = agent_message.get("content", "")
            if emit is not None and final_text:
                for chunk in _chunk_text_for_stream(final_text):
                    await _emit(emit, StreamEvent(type="content", content=chunk))
                    await asyncio.sleep(0.02)
            return AgentResult(final_text=final_text, loop_count=loop_count, tool_calls=tool_count, timed_out=False)

        messages.append(agent_message)

        for tool_call in agent_message["tool_calls"]:
            tool_name = tool_call.get("function", {}).get("name", "")
            await _emit(
                emit,
                StreamEvent(
                    type="tool_start", content=f"*(Executing {tool_name}...)*\n", data={"tool_name": tool_name}
                ),
            )

            tool_context = ToolContext(
                clients=clients,
                settings=settings,
                observability=observability,
                parent_observation=parent_observation,
            )
            result = execute_tool_call(tool_call, tool_context)
            tool_count += 1

            messages.append(
                {
                    "role": "tool",
                    "content": truncate_text(result.content, settings.tool_output_max_chars),
                    "name": result.name,
                }
            )
            await _emit(
                emit,
                StreamEvent(
                    type="tool_end",
                    content="",
                    data={"tool_name": result.name, "ok": result.ok, "metadata": result.metadata},
                ),
            )

        messages.append(
            {
                "role": "user",
                "content": "[SYSTEM REMINDER: Review the summarized tool data above. Fulfill all parts of the user's request.]",
            }
        )

    timed_out_text = "I apologize, but I had to stop thinking because the task was taking too many steps."
    await _emit(emit, StreamEvent(type="timeout", content=timed_out_text))
    return AgentResult(
        final_text=timed_out_text, loop_count=settings.agent_max_loops, tool_calls=tool_count, timed_out=True
    )
