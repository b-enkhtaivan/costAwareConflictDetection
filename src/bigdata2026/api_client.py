"""Public OpenAI-compatible REST transport; no private service dependency.

This is a release-time replacement, not the transport used for the frozen runs.
The caller must configure credentials explicitly. Error messages never include
server bodies, submitted passages, URLs, or credentials.
"""
from __future__ import annotations

from dataclasses import dataclass
import json
import os
import time
from typing import Any
from urllib.parse import urlparse

import requests


class ChatError(RuntimeError):
    """Sanitized inference/transport error."""


@dataclass
class ChatResult:
    content: str
    in_tokens: int
    out_tokens: int
    wall_ms: float
    raw: dict[str, Any]


class _Client:
    def __init__(self, model: str, base_url: str | None = None,
                 api_key: str | None = None, user: str | None = None,
                 max_retries: int = 3, timeout: float = 120.0):
        del user  # historical configuration field; never transmit user identity
        aliases = {"openai4.1": "gpt-4.1", "openai4.1-mini": "gpt-4.1-mini",
                   "openai4o-mini": "gpt-4o-mini", "openai5-mini": "gpt-5-mini"}
        aliases.update(json.loads(os.environ.get("MODEL_ALIASES", "{}")))
        self.model = aliases.get(model, model)
        self.base_url = (base_url or os.environ.get("OPENAI_BASE_URL")
                         or "https://api.openai.com/v1").rstrip("/")
        parsed = urlparse(self.base_url)
        local = parsed.hostname in {"localhost", "127.0.0.1", "::1"}
        if parsed.scheme != "https" and not (local and parsed.scheme == "http"):
            raise ValueError("Use HTTPS for remote endpoints; HTTP is allowed only on localhost")
        key = api_key or os.environ.get("OPENAI_API_KEY")
        if not key and not local:
            raise ValueError("Set OPENAI_API_KEY for live remote inference")
        self._headers = {"Authorization": f"Bearer {key or 'EMPTY'}",
                         "Content-Type": "application/json"}
        self.max_retries = max(1, int(max_retries))
        self.timeout = timeout

    def _post(self, endpoint: str, body: dict) -> dict:
        reason = "transport failure"
        for attempt in range(self.max_retries):
            try:
                response = requests.post(f"{self.base_url}/{endpoint}",
                                         headers=self._headers, json=body,
                                         timeout=self.timeout, allow_redirects=False)
            except requests.RequestException:
                reason = "transport failure"
            else:
                status = response.status_code
                if 200 <= status < 300:
                    try:
                        data = response.json()
                        if not isinstance(data, dict):
                            raise ValueError("not an object")
                        return data
                    except ValueError:
                        raise ChatError("Invalid JSON API response") from None
                reason = f"HTTP {status}"
                if status != 429 and status < 500:
                    raise ChatError(f"API request failed ({reason})")
            if attempt + 1 < self.max_retries:
                time.sleep(min(2 ** attempt, 8))
        raise ChatError(f"API request failed after {self.max_retries} attempts ({reason})")


class ChatClient(_Client):
    def chat(self, messages: list[dict[str, str]], *,
             temperature: float | None = None, max_tokens: int | None = None,
             max_completion_tokens: int | None = None, **extra: Any) -> ChatResult:
        body: dict[str, Any] = {"model": self.model, "messages": messages}
        # Historical scripts use max_tokens; reasoning-model endpoints may
        # require max_completion_tokens. The public adapter maps the argument.
        reasoning = self.model.startswith(("gpt-5", "o1", "o3", "o4"))
        if temperature is not None and not reasoning:
            body["temperature"] = temperature
        limit = max_completion_tokens if max_completion_tokens is not None else max_tokens
        if limit is not None:
            body["max_completion_tokens" if reasoning or max_completion_tokens is not None
                 else "max_tokens"] = limit
        body.update({key: value for key, value in extra.items() if value is not None})
        start = time.monotonic()
        data = self._post("chat/completions", body)
        try:
            content = data["choices"][0]["message"].get("content")
            if not isinstance(content, str) or not content.strip():
                raise ValueError("missing content")
            usage = data.get("usage") or {}
            return ChatResult(content, int(usage.get("prompt_tokens", 0)),
                              int(usage.get("completion_tokens", 0)),
                              1000 * (time.monotonic() - start), data)
        except (KeyError, IndexError, TypeError, ValueError):
            raise ChatError("API returned no usable text response") from None


class EmbeddingsClient(_Client):
    def embed(self, texts: list[str], batch_size: int = 64) -> list[list[float]]:
        if batch_size < 1:
            raise ValueError("batch_size must be positive")
        vectors = []
        for start in range(0, len(texts), batch_size):
            batch = texts[start:start + batch_size]
            data = self._post("embeddings", {"model": self.model, "input": batch})
            try:
                rows = sorted(data["data"], key=lambda row: row["index"])
                if [row["index"] for row in rows] != list(range(len(batch))):
                    raise ValueError("missing embedding rows")
                vectors.extend([row["embedding"] for row in rows])
            except (KeyError, TypeError, ValueError):
                raise ChatError("Malformed embedding response") from None
        return vectors
