from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True)
class TelemetryAttributes:
    """Low-cardinality telemetry attributes safe for metrics by default."""

    request_id: str | None = None
    model: str | None = None
    route: str | None = None
    status: str | None = None
    stream: bool | None = None
    extra: dict[str, Any] = field(default_factory=dict)

    def metrics_safe(self) -> dict[str, Any]:
        values = {
            "model": self.model,
            "route": self.route,
            "status": self.status,
            "stream": self.stream,
            **self.extra,
        }
        return {key: value for key, value in values.items() if value is not None}
