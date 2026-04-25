"""Retriever: top-k similarity search over a vector store."""
from __future__ import annotations

import logging
import time
from dataclasses import dataclass
from typing import Sequence

import numpy as np

from rag.embedder import Embedder
from rag.vector_store import IndexedChunk, VectorStore

logger = logging.getLogger("app")


@dataclass
class RetrievalResult:
    """A single retrieval result with text, source, and relevance score."""
    text: str
    source: str
    score: float
    chunk_index: int
    total_chunks: int
    doc_type: str

    def to_dict(self) -> dict:
        return {
            "text": self.text,
            "source": self.source,
            "score": round(self.score, 4),
            "chunk_index": self.chunk_index,
            "total_chunks": self.total_chunks,
            "doc_type": self.doc_type,
        }


@dataclass
class RetrievalBundle:
    """A batch of retrieval results for a single query."""
    query: str
    results: Sequence[RetrievalResult]
    latency_ms: float

    @property
    def sources(self) -> list[str]:
        return list({r.source for r in self.results})

    def context(self) -> str:
        """Render all retrieved chunks as a flat context string."""
        header = "=== Retrieved Context ===\n"
        parts = []
        for i, r in enumerate(self.results, 1):
            parts.append(f"[Source {i}] ({r.source}, chunk {r.chunk_index + 1}/{r.total_chunks}, score={r.score:.3f})\n{r.text}")
        return header + "\n\n".join(parts)


class Retriever:
    """
    Retrieval engine: embed query → FAISS search → return scored chunks.

    Provides top-k retrieval with latency logging and structured result bundles.
    """

    def __init__(self, vector_store: VectorStore, embedder: Embedder | None = None) -> None:
        self._store = vector_store
        self._embedder = embedder or Embedder()

    def retrieve(self, query: str, k: int | None = None) -> RetrievalBundle:
        """
        Embed ``query`` and return the top-k most similar chunks.

        Args:
            query: Natural-language search query.
            k: Number of chunks to return. Defaults to config.rag.top_k.

        Returns:
            RetrievalBundle with results, sources, and latency.
        """
        from config import get_config
        effective_k = k or get_config().rag.top_k

        start = time.perf_counter()

        query_embedding = self._embedder.embed(query)
        indexed = self._store.search(np.array(query_embedding, dtype=np.float32), k=effective_k)

        latency_ms = (time.perf_counter() - start) * 1000

        results: list[RetrievalResult] = [
            RetrievalResult(
                text=r.chunk.text,
                source=r.chunk.source,
                score=r.score,
                chunk_index=r.chunk.chunk_index,
                total_chunks=r.chunk.total_chunks,
                doc_type=r.chunk.doc_type,
            )
            for r in indexed
        ]

        logger.info(
            "RAG retrieval completed",
            extra={
                "event": "rag_retrieval",
                "query": query[:200],
                "top_k": effective_k,
                "sources": list({r.source for r in results}),
                "latency_ms": round(latency_ms, 2),
                "results_count": len(results),
            },
        )

        return RetrievalBundle(query=query, results=results, latency_ms=latency_ms)
