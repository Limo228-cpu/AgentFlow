"""
FastAPI dependency injection — provides the Orchestrator, config, and runtime mode.
"""
from __future__ import annotations

import logging
import os
from pathlib import Path
from typing import Generator

from config import get_config, load_config

logger = logging.getLogger("app")

# ── Config dependency ──────────────────────────────────────────────────────

def get_api_config() -> "Config":
    """Return the loaded config, loading from CONFIG_PATH env or default."""
    return get_config()


# ── Runtime mode detection ─────────────────────────────────────────────────

def detect_live_model() -> bool:
    """
    Check if the Ollama / OpenAI-compatible endpoint is reachable.
    Returns True only if the endpoint responds within 5 seconds.
    """
    import requests

    base_url = os.environ.get(
        "OLLAMA_BASE_URL", "http://localhost:11434"
    ).rstrip("/")

    try:
        resp = requests.get(f"{base_url}/api/tags", timeout=5)
        return resp.ok
    except Exception:
        return False


def detect_rag_index() -> bool:
    """Check if the RAG index exists at the configured path."""
    cfg = get_config()
    index_path = Path(cfg.rag.index_dir)
    return index_path.exists() and (index_path / "index.faiss").exists()


# ── Orchestrator factory ──────────────────────────────────────────────────

def build_orchestrator(mode: str = "live") -> "Orchestrator":
    """
    Build and return an Orchestrator for the given runtime mode.

    - "live"   → real ModelAdapter + RAG
    - "mock"   → MockModelAdapter (no network needed)
    - "replay" → ReplayOrchestrator (reads saved traces)
    """
    from models.model_adapter import get_adapter
    from agents.orchestrator import Orchestrator

    if mode == "mock":
        from mocks.mock_model import MockModelAdapter
        adapter = MockModelAdapter()
        logger.info(
            "Building orchestrator in MOCK mode",
            extra={"event": "orchestrator_build", "mode": "mock"},
        )
    else:
        adapter = get_adapter()
        logger.info(
            "Building orchestrator in LIVE mode",
            extra={"event": "orchestrator_build", "mode": "live"},
        )

    return Orchestrator(model_adapter=adapter)


# ── LRU trace cache ───────────────────────────────────────────────────────

import threading
from datetime import datetime, timezone

_TRACES: dict[str, "PipelineTrace"] = {}
_TRACE_LOCK = threading.Lock()


def cache_trace(trace: "PipelineTrace") -> None:
    """Store a trace in the in-process cache."""
    with _TRACE_LOCK:
        _TRACES[trace.session_id] = trace


def get_cached_trace(session_id: str) -> "PipelineTrace | None":
    with _TRACE_LOCK:
        return _TRACES.get(session_id)


def list_trace_ids() -> list[str]:
    with _TRACE_LOCK:
        return list(_TRACES.keys())


# ── Metrics accumulator ────────────────────────────────────────────────────

_RAN_COUNT = 0
_FAILED_COUNT = 0
_TOTAL_LATENCY = 0.0
_DENIAL_COUNT = 0
_VERIFY_PASS = 0
_VERIFY_TOTAL = 0
_METRICS_LOCK = threading.Lock()


def record_run(
    latency_ms: float,
    status: str,
    safety_decision: str,
    verify_passed: bool | None,
) -> None:
    global _RAN_COUNT, _FAILED_COUNT, _TOTAL_LATENCY, _DENIAL_COUNT, _VERIFY_PASS, _VERIFY_TOTAL
    with _METRICS_LOCK:
        _RAN_COUNT += 1
        _TOTAL_LATENCY += latency_ms
        if status == "failed":
            _FAILED_COUNT += 1
        if safety_decision == "denied":
            _DENIAL_COUNT += 1
        if verify_passed is not None:
            _VERIFY_TOTAL += 1
            if verify_passed:
                _VERIFY_PASS += 1


def get_metrics_snapshot(mode: str) -> dict:
    from api.schemas import MetricsSnapshot
    with _METRICS_LOCK:
        avg = _TOTAL_LATENCY / _RAN_COUNT if _RAN_COUNT > 0 else 0.0
        vpass = _VERIFY_PASS / _VERIFY_TOTAL if _VERIFY_TOTAL > 0 else None
        return MetricsSnapshot(
            total_runs=_RAN_COUNT,
            successful_runs=_RAN_COUNT - _FAILED_COUNT,
            failed_runs=_FAILED_COUNT,
            total_latency_ms=_TOTAL_LATENCY,
            avg_latency_ms=round(avg, 2),
            denial_count=_DENIAL_COUNT,
            verification_pass_rate=round(vpass, 4) if vpass is not None else None,
            mode=mode,
        ).model_dump()


# ── Re-export PipelineTrace for schema use ─────────────────────────────────

from agents.schemas import PipelineTrace

__all__ = [
    "get_api_config",
    "detect_live_model",
    "detect_rag_index",
    "build_orchestrator",
    "cache_trace",
    "get_cached_trace",
    "list_trace_ids",
    "record_run",
    "get_metrics_snapshot",
    "PipelineTrace",
]
