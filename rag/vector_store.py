"""FAISS-based vector store with save/load and metadata index."""
from __future__ import annotations

import json
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import numpy as np
import numpy.typing as npt

try:
    import faiss
except ImportError:
    faiss = None  # type: ignore

from rag.chunker import Chunk

logger = logging.getLogger("app")


@dataclass
class IndexedChunk:
    """A chunk paired with its embedding and similarity score."""
    chunk: Chunk
    score: float = 0.0


class VectorStore:
    """
    FAISS index wrapping chunks and their dense embeddings.

    Supports:
      - add(chunks, embeddings) — build or extend the index
      - save(path) / load(path) — persist to disk
      - search(query_embedding, k) — top-k nearest neighbors
    """

    INDEX_FILE = "index.faiss"
    META_FILE = "metadata.json"

    def __init__(self, dimension: int | None = None) -> None:
        if faiss is None:
            raise ImportError(
                "faiss is not installed. Install with: pip install faiss-cpu  (or faiss-gpu)"
            )
        self._dimension = dimension or 768
        self._index: faiss.IndexFlatIP | None = None
        self._chunks: list[Chunk] = []
        self._dimension = dimension or 768

    def _ensure_index(self) -> None:
        if self._index is None:
            # Inner Product (cosine sim for unit-normalized vectors)
            self._index = faiss.IndexFlatIP(self._dimension)
            logger.info(
                f"Created FAISS IndexFlatIP with dimension {self._dimension}",
                extra={"event": "index_init", "dimension": self._dimension},
            )

    def add(self, chunks: Sequence[Chunk], embeddings: Sequence[np.ndarray]) -> None:
        """
        Add chunks and their embeddings to the index.

        Embeddings must be float32 and are L2-normalized in-place for cosine similarity.
        """
        self._ensure_index()
        if len(chunks) != len(embeddings):
            raise ValueError(f"Number of chunks ({len(chunks)}) != number of embeddings ({len(embeddings)})")

        vectors = np.stack(embeddings).astype(np.float32)
        # Normalize for cosine similarity (FAISS Inner Product assumes unit vectors)
        norms = np.linalg.norm(vectors, axis=1, keepdims=True)
        vectors = vectors / (norms + 1e-8)

        self._index.add(vectors)  # type: ignore
        self._chunks.extend(chunks)

        logger.info(
            f"Added {len(chunks)} chunks to index (total: {self._index.ntotal})",
            extra={
                "event": "index_add",
                "added": len(chunks),
                "total": self._index.ntotal,  # type: ignore
            },
        )

    def search(self, query: np.ndarray, k: int) -> list[IndexedChunk]:
        """Return top-k nearest chunks to the query vector."""
        self._ensure_index()
        if self._index.ntotal == 0:  # type: ignore
            logger.warning("Search on empty index — returning empty results")
            return []

        k = min(k, self._index.ntotal)  # type: ignore

        q = query.astype(np.float32).reshape(1, -1)
        q = q / (np.linalg.norm(q) + 1e-8)  # normalize

        scores, indices = self._index.search(q, k)  # type: ignore

        results: list[IndexedChunk] = []
        for score, idx in zip(scores[0], indices[0]):
            if 0 <= idx < len(self._chunks):
                results.append(
                    IndexedChunk(chunk=self._chunks[idx], score=float(score))
                )
        return results

    def save(self, directory: str | Path) -> None:
        """Persist index and metadata to a directory."""
        self._ensure_index()
        dir_path = Path(directory)
        dir_path.mkdir(parents=True, exist_ok=True)

        faiss.write_index(self._index, str(dir_path / self.INDEX_FILE))  # type: ignore

        meta = [
            {
                "text": c.text,
                "source": c.source,
                "chunk_index": c.chunk_index,
                "total_chunks": c.total_chunks,
                "doc_type": c.doc_type,
            }
            for c in self._chunks
        ]
        with open(dir_path / self.META_FILE, "w", encoding="utf-8") as f:
            json.dump(meta, f, ensure_ascii=False, indent=2)

        logger.info(
            f"Saved index to {dir_path}",
            extra={
                "event": "index_save",
                "path": str(dir_path),
                "chunks": len(self._chunks),
            },
        )

    @classmethod
    def load(cls, directory: str | Path) -> "VectorStore":
        """Load a saved index and metadata from a directory."""
        dir_path = Path(directory)
        index_file = dir_path / cls.INDEX_FILE
        meta_file = dir_path / cls.META_FILE

        if not index_file.exists() or not meta_file.exists():
            raise FileNotFoundError(f"Index files not found in {dir_path}")

        with open(meta_file, encoding="utf-8") as f:
            meta = json.load(f)

        # Reconstruct chunks
        chunks: list[Chunk] = [
            Chunk(
                text=m["text"],
                source=m["source"],
                chunk_index=m["chunk_index"],
                total_chunks=m["total_chunks"],
                doc_type=m["doc_type"],
            )
            for m in meta
        ]

        # Load FAISS index
        index = faiss.read_index(str(index_file))
        dimension = index.d

        store = cls(dimension=dimension)
        store._index = index
        store._chunks = chunks

        logger.info(
            f"Loaded index from {dir_path}",
            extra={
                "event": "index_load",
                "path": str(dir_path),
                "chunks": len(chunks),
            },
        )
        return store

    def __len__(self) -> int:
        return len(self._chunks)
