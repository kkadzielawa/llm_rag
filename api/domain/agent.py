from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class AgentRunResult:
    final_text: str
    loop_count: int
    tool_calls: int
    timed_out: bool = False

    def __post_init__(self) -> None:
        if self.final_text is None:
            raise ValueError("agent final text must not be None")
        if self.loop_count < 0:
            raise ValueError("agent loop count must be non-negative")
        if self.tool_calls < 0:
            raise ValueError("agent tool call count must be non-negative")

    def as_trace_output(self) -> dict[str, Any]:
        return {
            "final_text": self.final_text,
            "loop_count": self.loop_count,
            "tool_calls": self.tool_calls,
            "timed_out": self.timed_out,
        }


@dataclass(frozen=True)
class AgentStreamEvent:
    type: str
    content: str = ""
    data: dict[str, Any] | None = None

    def __post_init__(self) -> None:
        if not self.type:
            raise ValueError("agent stream event type is required")
        if self.content is None:
            raise ValueError("agent stream event content must not be None")
