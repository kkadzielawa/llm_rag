from __future__ import annotations

import hashlib
import json
import os
import re
from pathlib import Path
from typing import Any


def truncate_text(text: str, max_chars: int = 2000) -> str:
    if len(text) <= max_chars:
        return text
    return text[: max_chars - 3] + "..."


def sanitize_messages(messages: list[dict[str, Any]], max_chars: int = 1000) -> list[dict[str, Any]]:
    sanitized: list[dict[str, Any]] = []
    for message in messages:
        content = message.get("content", "")
        if isinstance(content, str):
            content = truncate_text(content, max_chars=max_chars)
        sanitized.append({**message, "content": content})
    return sanitized


def stable_hash(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def load_json_arguments(raw_arguments: Any) -> dict[str, Any]:
    if isinstance(raw_arguments, dict):
        return raw_arguments
    if raw_arguments in (None, ""):
        return {}
    if isinstance(raw_arguments, str):
        try:
            return json.loads(raw_arguments)
        except json.JSONDecodeError:
            return {}
    return {}


def is_hidden_path(path: str | os.PathLike[str]) -> bool:
    return Path(path).name.startswith(".")


def normalize_whitespace(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip()

