from __future__ import annotations

import contextlib
import uuid
from collections.abc import Iterator
from dataclasses import dataclass
from typing import Any

from config import Settings


class NullObservation:
    def __init__(self, trace_id: str | None = None) -> None:
        self.trace_id = trace_id or uuid.uuid4().hex

    def update(self, **kwargs: Any) -> None:
        return None

    def score(self, *args: Any, **kwargs: Any) -> None:
        return None

    @contextlib.contextmanager
    def start_as_current_observation(self, *args: Any, **kwargs: Any) -> Iterator[NullObservation]:
        yield NullObservation(trace_id=self.trace_id)


@dataclass
class Observability:
    settings: Settings
    client: Any | None = None

    def __post_init__(self) -> None:
        self.enabled = False
        if not self.settings.langfuse_is_configured:
            return
        try:
            from langfuse import get_client

            self.client = get_client()
            self.enabled = True
        except Exception:
            self.client = None
            self.enabled = False

    @contextlib.contextmanager
    def request(
        self,
        *,
        name: str,
        input: Any | None = None,
        metadata: dict[str, Any] | None = None,
        trace_id: str | None = None,
        user_id: str | None = None,
        session_id: str | None = None,
    ) -> Iterator[Any]:
        if not self.enabled or self.client is None:
            yield NullObservation(trace_id=trace_id)
            return

        kwargs: dict[str, Any] = {
            "name": name,
            "as_type": "agent",
            "input": input,
            "metadata": metadata or {},
        }
        if trace_id:
            kwargs["trace_context"] = {"trace_id": trace_id}
        if user_id:
            kwargs["metadata"]["user_id"] = user_id
        if session_id:
            kwargs["metadata"]["session_id"] = session_id

        with self.client.start_as_current_observation(**kwargs) as observation:
            yield observation

    @contextlib.contextmanager
    def span(
        self,
        parent: Any,
        *,
        name: str,
        as_type: str = "span",
        input: Any | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> Iterator[Any]:
        if not self.enabled or parent is None or not hasattr(parent, "start_as_current_observation"):
            yield NullObservation()
            return

        with parent.start_as_current_observation(
            as_type=as_type,
            name=name,
            input=input,
            metadata=metadata or {},
        ) as observation:
            yield observation

    def flush(self) -> None:
        if self.enabled and self.client is not None:
            try:
                self.client.flush()
            except Exception:
                pass
