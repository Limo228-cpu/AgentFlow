"""Chunking strategy: fixed-size word-based windows with overlap."""
from __future__ import annotations

import logging
import re
from dataclasses import dataclass, field
from typing import Sequence

from rag.loader import Document

logger = logging.getLogger("app")


@dataclass
class Chunk:
    """A text chunk with its position in the source document."""
    text: str
    source: str
    chunk_index: int
    total_chunks: int
    doc_type: str = "unknown"


def _rough_token_estimate(text: str) -> int:
    """
    Estimate token count from word count.
    Heuristic: ~1.3 words per token on average for English.
    For non-Latin scripts falls back to character count / 4.
    """
    # Count space-separated tokens
    words = text.split()
    if words:
        # Detect likely non-Latin content
        if re.match(r"^[\u0400-\u04FF]+$", words[0]) or re.match(r"^[\u4E00-\u9FFF]+$", words[0]):
            return sum(len(w) for w in words) // 2
        return int(len(words) / 1.3)
    return len(text) // 4


def chunk_document(doc: Document, chunk_size: int = 300, overlap: int = 50) -> list[Chunk]:
    """
    Split a document into overlapping word-based chunks.

    Args:
        doc: Source document from the loader.
        chunk_size: Target chunk size in words (roughly 200-500 tokens).
        overlap: Number of words shared between consecutive chunks.

    Returns:
        List of Chunk objects ordered by position in source.
    """
    if chunk_size <= overlap:
        raise ValueError("chunk_size must be greater than overlap")

    text = doc.content
    words = text.split()

    if len(words) <= chunk_size:
        # Document fits in one chunk — return as-is
        return [
            Chunk(
                text=text,
                source=str(doc.source),
                chunk_index=0,
                total_chunks=1,
                doc_type=doc.doc_type,
            )
        ]

    chunks: list[Chunk] = []
    start = 0
    total = 0

    while start < len(words):
        end = min(start + chunk_size, len(words))
        chunk_words = words[start:end]
        chunk_text = " ".join(chunk_words)

        # Skip chunks that are too small (< 20 words)
        if len(chunk_words) < 20:
            break

        total += 1
        chunks.append(
            Chunk(
                text=chunk_text,
                source=str(doc.source),
                chunk_index=len(chunks),
                total_chunks=0,  # will be fixed below
                doc_type=doc.doc_type,
            )
        )

        if end >= len(words):
            break

        # Advance by chunk_size - overlap
        step = chunk_size - overlap
        start += step

    # Fix total_chunks now that we know the count
    for c in chunks:
        c.total_chunks = len(chunks)

    logger.debug(
        f"Chunked {doc.source}: {len(words)} words → {len(chunks)} chunks",
        extra={"event": "chunking", "source": str(doc.source), "chunks": len(chunks)},
    )
    return chunks


def chunk_documents(docs: Sequence[Document], chunk_size: int = 300, overlap: int = 50) -> list[Chunk]:
    """Apply chunking to all documents in sequence."""
    result: list[Chunk] = []
    for doc in docs:
        result.extend(chunk_document(doc, chunk_size=chunk_size, overlap=overlap))
    return result
