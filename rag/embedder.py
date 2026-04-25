"""Embedder: converts text into vector embeddings with in-process caching."""
from __future__ import annotations

import hashlib
import json
import logging
import os
from pathlib import Path
from typing import Any

import requests

from config import get_config

logger = logging.getLogger("app")

# ── Cache ────────────────────────────────────────────────────────────────────

CACHE_DIR = Path(__file__).parent.parent / "data" / "embeddings_cache"
CACHE_DIR.mkdir(parents=True, exist_ok=True)


def _cache_key(text: str, model: str) -> str:
    h = hashlib.sha256(text.encode("utf-8")).hexdigest()[:16]
    return f"{model}_{h}"


def _cache_path(model: str, text: str) -> Path:
    return CACHE_DIR / f"{_cache_key(text, model)}.json"


# ── Embedder ─────────────────────────────────────────────────────────────────

class Embedder:
    """
    Generates vector embeddings for text using an OpenAI-API-compatible endpoint.

    Caches results on disk (data/embeddings_cache/) keyed by SHA256 of the text.
    Cache hits avoid redundant network calls and speed up repeated queries.
    """

    def __init__(
        self,
        base_url: str | None = None,
        model: str | None = None,
        timeout: int = 30,
    ) -> None:
        self._cfg = get_config()
        self._base_url = (base_url or os.environ.get("OLLAMA_BASE_URL", "http://localhost:11434")).rstrip("/")
        # Embedding model name — separate from the chat model
        self._model = model or "nomic-embed-text"
        self._timeout = timeout

    @property
    def model(self) -> str:
        return self._model

    def embed(self, text: str) -> list[float]:
        """
        Return a dense vector embedding for ``text``.
        Checks the disk cache first.
        """
        cache_hit = self._load_from_cache(text)
        if cache_hit is not None:
            logger.debug(
                "Embedding cache hit",
                extra={"event": "embed_cache_hit", "model": self._model},
            )
            return cache_hit

        embedding = self._fetch_embedding(text)
        self._save_to_cache(text, embedding)
        return embedding

    def embed_batch(self, texts: list[str]) -> list[list[float]]:
        """Embed multiple texts, using cache where available."""
        results: list[list[float]] = []
        for text in texts:
            results.append(self.embed(text))
        return results

    def _fetch_embedding(self, text: str) -> list[float]:
        url = f"{self._base_url}/embeddings"
        payload = {"model": self._model, "input": text}

        try:
            response = requests.post(
                url,
                json=payload,
                timeout=self._timeout,
                headers={"Content-Type": "application/json"},
            )
        except requests.exceptions.Timeout as exc:
            raise EmbeddingTimeoutError(f"Embedding request timed out after {self._timeout}s") from exc
        except requests.exceptions.ConnectionError as exc:
            raise EmbeddingError(f"Cannot connect to embedding endpoint {url}: {exc}") from exc

        if not response.ok:
            raise EmbeddingError(
                f"Embedding endpoint returned {response.status_code}: {response.text[:200]}"
            )

        try:
            data = response.json()
            return data["data"][0]["embedding"]
        except (KeyError, IndexError, ValueError) as exc:
            raise EmbeddingError(f"Unexpected embedding response shape: {exc}") from exc

    # ── cache helpers ──────────────────────────────────────────────────────────

    def _load_from_cache(self, text: str) -> list[float] | None:
        path = _cache_path(self._model, text)
        if not path.exists():
            return None
        try:
            with open(path, encoding="utf-8") as f:
                obj = json.load(f)
            return obj["embedding"]
        except Exception:
            return None

    def _save_to_cache(self, text: str, embedding: list[float]) -> None:
        path = _cache_path(self._model, text)
        try:
            with open(path, "w", encoding="utf-8") as f:
                json.dump({"model": self._model, "embedding": embedding}, f)
        except Exception:
            pass  # Cache write failure is non-fatal


# ── Errors ───────────────────────────────────────────────────────────────────

class EmbeddingError(Exception):
    """Raised when embedding generation fails."""
    pass


class EmbeddingTimeoutError(EmbeddingError):
    """Raised when the embedding request times out."""
    pass
