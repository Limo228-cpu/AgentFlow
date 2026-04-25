"""RAG pipeline: query → retrieval → context → LLM answer."""
from __future__ import annotations

import logging
import time
from dataclasses import dataclass
from pathlib import Path

from config import get_config
from models.model_adapter import ModelAdapter, get_adapter
from rag.embedder import Embedder
from rag.retriever import RetrievalBundle, Retriever
from rag.vector_store import VectorStore

logger = logging.getLogger("app")


@dataclass
class RAGAnswer:
    """A full RAG pipeline result."""
    answer: str
    retrieval: RetrievalBundle
    latency_ms: float
    mode: str  # "rag", "baseline", "rag_k3", "rag_k5"


class RAGPipeline:
    """
    End-to-end RAG pipeline combining retrieval and generation.

    query → embed → retrieve → build_context → generate → answer
    """

    def __init__(
        self,
        vector_store: VectorStore,
        embedder: Embedder | None = None,
        model_adapter: ModelAdapter | None = None,
    ) -> None:
        self._store = vector_store
        self._embedder = embedder or Embedder()
        self._model = model_adapter or get_adapter()

    def answer(
        self,
        query: str,
        system_prompt: str | None = None,
        use_rag: bool | None = None,
        top_k: int | None = None,
    ) -> RAGAnswer:
        """
        Answer a query, optionally augmented with RAG context.

        Args:
            query: User question.
            system_prompt: Custom system instruction. If None, uses a default.
            use_rag: Override config rag.enabled. True=use RAG, False=baseline.
            top_k: Override config rag.top_k.

        Returns:
            RAGAnswer with text, retrieval metadata, latency, and mode.
        """
        cfg = get_config()
        effective_rag = use_rag if use_rag is not None else cfg.rag.enabled
        effective_k = top_k or cfg.rag.top_k

        start = time.perf_counter()
        retrieval_bundle: RetrievalBundle | None = None

        if effective_rag:
            retriever = Retriever(self._store, self._embedder)
            retrieval_bundle = retriever.retrieve(query, k=effective_k)

        context_block = retrieval_bundle.context() if retrieval_bundle else ""

        if system_prompt is None:
            system_prompt = (
                "You are a helpful AI assistant. Answer the user's question "
                "based on the provided context. If the context doesn't contain "
                "relevant information, say so honestly."
            )

        if context_block:
            full_system = f"{system_prompt}\n\n{context_block}"
        else:
            full_system = system_prompt

        answer = self._model.generate(system=full_system, user=query)
        latency_ms = (time.perf_counter() - start) * 1000

        mode = "baseline" if not effective_rag else f"rag_k{effective_k}"
        if not effective_rag:
            retrieval_bundle = None

        logger.info(
            "RAG pipeline completed",
            extra={
                "event": "rag_pipeline",
                "mode": mode,
                "latency_ms": round(latency_ms, 2),
                "retrieval_latency_ms": retrieval_bundle.latency_ms if retrieval_bundle else 0,
                "chunks_used": len(retrieval_bundle.results) if retrieval_bundle else 0,
            },
        )

        return RAGAnswer(
            answer=answer,
            retrieval=retrieval_bundle or RetrievalBundle(query=query, results=[], latency_ms=0),
            latency_ms=latency_ms,
            mode=mode,
        )


# ── Experiment runner ─────────────────────────────────────────────────────────

def run_comparison_experiment(
    vector_store: VectorStore,
    queries: list[str],
    embedder: Embedder | None = None,
    model_adapter: ModelAdapter | None = None,
) -> dict[str, list[RAGAnswer]]:
    """
    Run a comparison across three modes:
      1. baseline (no RAG)
      2. RAG k=3
      3. RAG k=5

    Returns a dict mapping mode name to list of RAGAnswer objects.
    """
    pipeline = RAGPipeline(vector_store, embedder, model_adapter)
    cfg = get_config()
    default_system = (
        "You are a helpful AI assistant. Answer the user's question "
        "based on the provided context. If the context doesn't contain "
        "relevant information, say so honestly."
    )

    results: dict[str, list[RAGAnswer]] = {
        "baseline": [],
        "rag_k3": [],
        "rag_k5": [],
    }

    for query in queries:
        logger.info(
            f"Running experiment for query: {query[:80]}...",
            extra={"event": "experiment_step", "query": query[:200]},
        )

        # Baseline
        results["baseline"].append(
            pipeline.answer(query, system_prompt=default_system, use_rag=False)
        )

        # RAG k=3
        results["rag_k3"].append(
            pipeline.answer(query, system_prompt=default_system, use_rag=True, top_k=3)
        )

        # RAG k=5
        results["rag_k5"].append(
            pipeline.answer(query, system_prompt=default_system, use_rag=True, top_k=5)
        )

    # Summary log
    for mode, answers in results.items():
        total_ms = sum(a.latency_ms for a in answers)
        avg_retrieval = (
            sum(a.retrieval.latency_ms for a in answers) / len(answers)
            if any(a.retrieval.latency_ms for a in answers)
            else 0
        )
        logger.info(
            f"Experiment mode '{mode}' complete",
            extra={
                "event": "experiment_summary",
                "mode": mode,
                "queries": len(queries),
                "total_latency_ms": round(total_ms, 2),
                "avg_latency_ms": round(total_ms / len(answers), 2),
                "avg_retrieval_ms": round(avg_retrieval, 2),
            },
        )

    return results
