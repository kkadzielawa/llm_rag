from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from clients import AppClients
from config import Settings
from ingestion import summarize_document
from observability import Observability
from pydantic import BaseModel, Field, ValidationError
from rag import RetrievalResult, search_knowledge_base
from utils import load_json_arguments, truncate_text
from web_search import web_search


class SearchKnowledgeBaseArgs(BaseModel):
    query: str = Field(min_length=1)


class WebSearchArgs(BaseModel):
    query: str = Field(min_length=1)


class SummarizeDocumentArgs(BaseModel):
    filename_hint: str = Field(default="")


@dataclass
class ToolExecutionResult:
    name: str
    content: str
    raw_content: str
    ok: bool
    metadata: dict[str, Any]


@dataclass
class ToolContext:
    clients: AppClients
    settings: Settings
    observability: Observability
    parent_observation: object | None = None


def build_agent_tools() -> list[dict[str, Any]]:
    return [
        {
            "type": "function",
            "function": {
                "name": "search_knowledge_base",
                "description": "Search the local vector database for private documents and specific facts.",
                "parameters": {
                    "type": "object",
                    "properties": {"query": {"type": "string"}},
                    "required": ["query"],
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "web_search",
                "description": "Search the live internet for real-time data and external facts.",
                "parameters": {
                    "type": "object",
                    "properties": {"query": {"type": "string"}},
                    "required": ["query"],
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "summarize_document",
                "description": "Read a file from the docs directory by name or summarize the newest file.",
                "parameters": {
                    "type": "object",
                    "properties": {"filename_hint": {"type": "string"}},
                    "required": ["filename_hint"],
                },
            },
        },
    ]


def _validate_args(name: str, raw_arguments: Any) -> BaseModel:
    arguments = load_json_arguments(raw_arguments)
    if name == "search_knowledge_base":
        return SearchKnowledgeBaseArgs.model_validate(arguments)
    if name == "web_search":
        return WebSearchArgs.model_validate(arguments)
    if name == "summarize_document":
        return SummarizeDocumentArgs.model_validate(arguments)
    raise ValueError(f"Unknown tool: {name}")


def execute_tool_call(tool_call: dict[str, Any], context: ToolContext) -> ToolExecutionResult:
    name = tool_call.get("function", {}).get("name", "")
    raw_arguments = tool_call.get("function", {}).get("arguments", {})
    try:
        arguments = _validate_args(name, raw_arguments)
    except (ValidationError, ValueError) as exc:
        content = f"Error: Invalid arguments for '{name}': {exc}"
        return ToolExecutionResult(
            name=name, content=content, raw_content=content, ok=False, metadata={"error": str(exc)}
        )

    with context.observability.span(
        context.parent_observation,
        name=f"tool:{name}",
        as_type="tool",
        input={"name": name, "arguments": arguments.model_dump()},
    ) as span:
        if name == "search_knowledge_base":
            result: RetrievalResult = search_knowledge_base(
                arguments.query,
                context.clients,
                context.settings,
                context.observability,
                span,
            )
            content = result.context
            metadata = {"hit": result.hit, "reason": result.reason, "matches": len(result.matches)}
            if hasattr(span, "update"):
                span.update(output=metadata)
            return ToolExecutionResult(
                name=name, content=content, raw_content=content, ok=result.hit, metadata=metadata
            )

        if name == "web_search":
            content = web_search(arguments.query, context.settings, context.observability, span)
            metadata = {"provider": context.settings.web_search_provider}
            if hasattr(span, "update"):
                span.update(output=truncate_text(content, 1000))
            return ToolExecutionResult(
                name=name, content=content, raw_content=content, ok="failed" not in content.lower(), metadata=metadata
            )

        if name == "summarize_document":
            content = summarize_document(arguments.filename_hint, context.settings.docs_dir)
            metadata = {"filename_hint": arguments.filename_hint}
            if hasattr(span, "update"):
                span.update(output=truncate_text(content, 1000))
            return ToolExecutionResult(
                name=name, content=content, raw_content=content, ok=not content.startswith("Error"), metadata=metadata
            )

        content = f"Error: Tool '{name}' not found."
        if hasattr(span, "update"):
            span.update(output=content)
        return ToolExecutionResult(name=name, content=content, raw_content=content, ok=False, metadata={})
