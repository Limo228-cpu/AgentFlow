"""
Model adapter — unified interface for LLM inference.

Supports any OpenAI-API-compatible endpoint, including Ollama, LM Studio,
LocalAI, and cloud providers (OpenAI, Anthropic via proxy).

Why singleton?
A single model instance is shared across the entire application process.
Instantiating multiple adapters would open redundant connections and make
config changes invisible to existing callers without careful synchronization.
Using a singleton keeps the adapter lifecycle simple and ensures every call
uses the same base URL, timeout, and model name from the config.
"""
from __future__ import annotations

import logging
import time
import traceback
from dataclasses import dataclass, field
from typing import Any

import requests
from requests.exceptions import ConnectionError, Timeout

from config import get_config

import os

logger = logging.getLogger("app")


class ModelNotAvailableError(Exception):
    """Raised when the model endpoint is unreachable or returns an error."""
    pass


class ModelTimeoutError(Exception):
    """Raised when the request exceeds the configured timeout."""
    pass


class InvalidResponseError(Exception):
    """Raised when the model returns a response that cannot be parsed."""
    pass


@dataclass
class ModelAdapter:
    """
    Unified LLM interface backed by an OpenAI-API-compatible HTTP endpoint.

    Two public methods:
      generate(system, user)  — single-shot prompt with optional system instruction.
      chat(messages)           — multi-turn message list (OpenAI chat format).

    Configuration is read from ``config.model`` (name, temperature, max_tokens).
    The base URL is read from the ``OLLAMA_BASE_URL`` environment variable and
    defaults to ``http://localhost:11434/v1`` (Ollama in default configuration).
    """

    base_url: str = field(default_factory=lambda: os.environ.get("OLLAMA_BASE_URL", "http://localhost:11434/v1"))
    timeout: int = 60  # seconds per request

    _instance: ModelAdapter | None = None

    def __new__(cls, *args: Any, **kwargs: Any) -> ModelAdapter:
        """Enforce singleton — return the existing instance if one is already created."""
        if cls._instance is None:
            cls._instance = super().__new__(cls)
            cls._instance._initialized = False
        return cls._instance

    def __post_init__(self) -> None:
        if self._initialized:
            return
        self._initialized = True
        self._config = get_config().model
        logger.info(
            f"ModelAdapter initialized",
            extra={
                "event": "adapter_init",
                "model": self._config.name,
                "base_url": self.base_url,
            },
        )

    @property
    def model_name(self) -> str:
        return self._config.name

    @property
    def temperature(self) -> float:
        return self._config.temperature

    @property
    def max_tokens(self) -> int:
        return self._config.max_tokens

    # ── public API ────────────────────────────────────────────────────────────

    def generate(self, system: str, user: str) -> str:
        """
        Single-shot generation with an optional system instruction.
        Equivalent to chat([{"role": "system", "content": system},
                            {"role": "user",   "content": user}])
        """
        messages = []
        if system:
            messages.append({"role": "system", "content": system})
        messages.append({"role": "user", "content": user})
        return self.chat(messages)

    def chat(self, messages: list[dict[str, str]]) -> str:
        """
        Multi-turn chat in OpenAI message format.
        Each message dict must have "role" and "content" keys.
        """
        return self._request("/chat/completions", {"messages": messages})

    # ── internals ─────────────────────────────────────────────────────────────

    def _request(self, endpoint: str, payload: dict[str, Any]) -> str:
        """POST to the OpenAI-API-compatible endpoint and return the content string."""
        url = f"{self.base_url}{endpoint}"
        body = {
            "model": self.model_name,
            "temperature": self.temperature,
            "max_tokens": self.max_tokens,
            **payload,
        }

        start = time.perf_counter()

        try:
            response = requests.post(
                url,
                json=body,
                timeout=self.timeout,
                headers={"Content-Type": "application/json"},
            )
            latency_ms = (time.perf_counter() - start) * 1000

        except Timeout:
            raise ModelTimeoutError(
                f"Request to {url} timed out after {self.timeout}s"
            ) from None

        except ConnectionError as exc:
            raise ModelNotAvailableError(
                f"Cannot connect to model endpoint: {url}. "
                "Is Ollama (or another compatible runtime) running? "
                f"Original error: {exc}"
            ) from exc

        if not response.ok:
            raise ModelNotAvailableError(
                f"Model endpoint returned HTTP {response.status_code}: "
                f"{response.text[:300]}"
            )

        try:
            data = response.json()
        except ValueError as exc:
            raise InvalidResponseError(
                f"Non-JSON response from model endpoint: {exc}"
            ) from exc

        try:
            content = data["choices"][0]["message"]["content"]
        except (KeyError, IndexError) as exc:
            raise InvalidResponseError(
                f"Unexpected response shape: {str(data)[:200]}"
            ) from exc

        self._log_call(endpoint, latency_ms, payload, content)

        return content

    def _log_call(
        self,
        endpoint: str,
        latency_ms: float,
        payload: dict[str, Any],
        content: str,
    ) -> None:
        """Emit a structured model_call log event."""
        # truncate for log readability
        input_preview = self._summarize_payload(payload)
        output_preview = content[:300] + ("..." if len(content) > 300 else "")

        logger.info(
            "Model call completed",
            extra={
                "event": "model_call",
                "endpoint": endpoint,
                "model": self.model_name,
                "latency_ms": round(latency_ms, 2),
                "input": input_preview,
                "output": output_preview,
            },
        )

    @staticmethod
    def _summarize_payload(payload: dict[str, Any]) -> str:
        """Compact single-line preview of the request payload."""
        messages = payload.get("messages", [])
        if isinstance(messages, list) and messages:
            last = messages[-1]
            role = last.get("role", "?")
            content = last.get("content", "") or ""
            preview = content[:120] + ("..." if len(content) > 120 else "")
            return f"[{len(messages)} msg(s), last={role}] {preview}"
        prompt = payload.get("prompt", "")
        if prompt:
            return str(prompt)[:120] + ("..." if len(str(prompt)) > 120 else "")
        return str(payload)[:120]


def get_adapter() -> ModelAdapter:
    """Return the singleton ModelAdapter instance."""
    return ModelAdapter()
