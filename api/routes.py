"""FastAPI routes — separate module for clean organization."""
from __future__ import annotations

import json
import logging
import time
from datetime import datetime, timezone
from typing import Generator

from fastapi import APIRouter, HTTPException, status
from fastapi.responses import JSONResponse, PlainTextResponse, StreamingResponse

from pathlib import Path

from agents.schemas import TaskRequest
from api.schemas import (
    TaskRequestIn,
    RunResponse,
    SessionSummary,
    HealthResponse,
    MetricsSnapshot,
    DemoPreset,
    ErrorResponse,
)
from api import dependencies as dep
from api.demo_store import get_all_presets, get_preset_by_id
from mocks.replay import ReplayOrchestrator, load_trace, list_available_traces

TRACES_DIR = Path(__file__).parent.parent / "traces"

logger = logging.getLogger("app")

router = APIRouter()


def _build_orchestrator(mode: str):
    from agents.orchestrator import Orchestrator
    if mode == "replay":
        return ReplayOrchestrator(traces_dir=TRACES_DIR)
    if mode == "mock":
        from mocks.mock_model import MockModelAdapter
        return Orchestrator(model_adapter=MockModelAdapter())
    from models.model_adapter import get_adapter
    return Orchestrator(model_adapter=get_adapter())


def _run_and_cache(task_request: TaskRequest, mode: str) -> RunResponse:
    start = time.perf_counter()
    try:
        orch = _build_orchestrator(mode)
        trace = orch.run(task_request)
        latency = (time.perf_counter() - start) * 1000
        trace.total_latency_ms = latency

        from mocks.replay import save_trace
        save_trace(trace)
        dep.cache_trace(trace)
        dep.record_run(
            latency_ms=latency,
            status=trace.status,
            safety_decision=(
                trace.planner_output.safety_decision.value
                if trace.planner_output
                else "unknown"
            ),
            verify_passed=(
                trace.verification_result.passed
                if trace.verification_result
                else None
            ),
        )
        return RunResponse(
            session_id=trace.session_id,
            status=trace.status,
            final_answer=trace.final_answer,
            mode=mode,
            total_latency_ms=round(latency, 2),
            safety_decision=(
                trace.planner_output.safety_decision.value
                if trace.planner_output
                else None
            ),
            task_type=(
                trace.planner_output.task_type.value
                if trace.planner_output
                else None
            ),
            verification_score=(
                trace.verification_result.score
                if trace.verification_result
                else None
            ),
            verification_passed=(
                trace.verification_result.passed
                if trace.verification_result
                else None
            ),
            trace_id=trace.session_id,
        )
    except Exception as exc:
        logger.error(f"Pipeline error: {exc}", extra={"session_id": task_request.session_id, "mode": mode})
        raise HTTPException(status_code=status.HTTP_500_INTERNAL_SERVER_ERROR, detail=str(exc))


# ── Health ─────────────────────────────────────────────────────────────────

@router.get("/health", response_model=HealthResponse, tags=["system"])
def health():
    """System health check — model availability, RAG index, memory dir."""
    from config import get_config
    from agents.memory_manager import MEMORY_DIR

    cfg = get_config()
    model_ok = dep.detect_live_model()
    rag_ok = dep.detect_rag_index()
    mem_ok = MEMORY_DIR.exists() and MEMORY_DIR.is_dir()
    overall = "healthy" if (model_ok or cfg.runtime.mode != "live") else "degraded"

    return HealthResponse(
        status=overall,
        runtime_mode=cfg.runtime.mode,
        model_available=model_ok,
        rag_index_exists=rag_ok,
        memory_dir_ok=mem_ok,
        experiment_name=cfg.experiment.name,
    )


# ── Pipeline ────────────────────────────────────────────────────────────────

@router.post("/run", response_model=RunResponse, tags=["pipeline"])
def run_pipeline(body: TaskRequestIn):
    """Run the full agent pipeline. Mode is read from config.runtime.mode."""
    from config import get_config
    cfg = get_config()
    mode = cfg.runtime.mode

    logger.info(
        "api_request_received",
        extra={"event": "api_request_received", "mode": mode, "input_len": len(body.user_input)},
    )
    task_request = body.to_task_request()
    return _run_and_cache(task_request, mode)


@router.post("/run/mock", response_model=RunResponse, tags=["pipeline"])
def run_mock(body: TaskRequestIn):
    """Run in mock mode — no live model required."""
    logger.info(
        "api_request_received",
        extra={"event": "api_request_received", "mode": "mock"},
    )
    task_request = body.to_task_request()
    return _run_and_cache(task_request, mode="mock")


@router.post("/run/replay/{trace_id}", response_model=RunResponse, tags=["pipeline"])
def run_replay(trace_id: str, override_input: str | None = None):
    """Replay a saved trace by session ID."""
    try:
        orch = ReplayOrchestrator(traces_dir=TRACES_DIR)
        task_request = TaskRequest(
            user_input=override_input or "replay",
            session_id=trace_id,
        )
        trace = orch.run(task_request)
        dep.cache_trace(trace)
        return RunResponse(
            session_id=trace.session_id,
            status=trace.status,
            final_answer=trace.final_answer,
            mode="replay",
            total_latency_ms=trace.total_latency_ms,
            safety_decision=(
                trace.planner_output.safety_decision.value
                if trace.planner_output
                else None
            ),
            task_type=(
                trace.planner_output.task_type.value
                if trace.planner_output
                else None
            ),
            trace_id=trace.session_id,
        )
    except FileNotFoundError as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc))
    except Exception as exc:
        raise HTTPException(status_code=status.HTTP_500_INTERNAL_SERVER_ERROR, detail=str(exc))


# ── Session ───────────────────────────────────────────────────────────────

@router.get("/session/{session_id}", response_model=SessionSummary, tags=["sessions"])
def get_session(session_id: str):
    """Memory state for a session."""
    trace = dep.get_cached_trace(session_id)
    if trace is None:
        try:
            trace = load_trace(session_id)
        except FileNotFoundError:
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=f"Session '{session_id}' not found")

    memory = trace.memory_state
    if memory is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=f"No memory state for session '{session_id}'")

    return SessionSummary(
        session_id=memory.session_id,
        task_goal=memory.task_goal,
        step_count=memory.step_count,
        key_conclusions=memory.key_conclusions,
        warnings=memory.warnings,
        failed_steps=memory.failed_steps,
    )


# ── Traces ────────────────────────────────────────────────────────────────

@router.get("/trace/{trace_id}", tags=["traces"])
def get_trace(trace_id: str):
    """Full pipeline trace."""
    trace = dep.get_cached_trace(trace_id)
    if trace is None:
        try:
            trace = load_trace(trace_id)
        except FileNotFoundError:
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=f"Trace '{trace_id}' not found")
    return trace


@router.get("/traces", response_model=list[str], tags=["traces"])
def list_traces():
    """All saved trace IDs on disk."""
    return list_available_traces(TRACES_DIR)


# ── Metrics ───────────────────────────────────────────────────────────────

@router.get("/metrics", response_model=MetricsSnapshot, tags=["metrics"])
def get_metrics():
    """Aggregate metrics since startup (JSON format)."""
    from config import get_config
    cfg = get_config()
    return dep.get_metrics_snapshot(cfg.runtime.mode)


@router.get("/metrics/prometheus", response_class=PlainTextResponse, tags=["metrics"])
def get_metrics_prometheus():
    """Aggregate metrics in Prometheus text exposition format."""
    from config import get_config
    cfg = get_config()
    snapshot = dep.get_metrics_snapshot(cfg.runtime.mode)
    lines = [
        "# HELP agentflow_runs_total Total pipeline runs since startup",
        "# TYPE agentflow_runs_total counter",
        f'agentflow_runs_total {snapshot["total_runs"]}',
        "# HELP agentflow_runs_successful_total Successful pipeline runs",
        "# TYPE agentflow_runs_successful_total counter",
        f'agentflow_runs_successful_total {snapshot["successful_runs"]}',
        "# HELP agentflow_runs_failed_total Failed pipeline runs",
        "# TYPE agentflow_runs_failed_total counter",
        f'agentflow_runs_failed_total {snapshot["failed_runs"]}',
        "# HELP agentflow_safety_denials_total Requests denied by safety gate",
        "# TYPE agentflow_safety_denials_total counter",
        f'agentflow_safety_denials_total {snapshot["denial_count"]}',
        "# HELP agentflow_latency_ms_avg Average pipeline latency in milliseconds",
        "# TYPE agentflow_latency_ms_avg gauge",
        f'agentflow_latency_ms_avg {snapshot["avg_latency_ms"]}',
        "# HELP agentflow_latency_ms_total Total cumulative latency in milliseconds",
        "# TYPE agentflow_latency_ms_total counter",
        f'agentflow_latency_ms_total {snapshot["total_latency_ms"]}',
    ]
    vpass = snapshot.get("verification_pass_rate")
    if vpass is not None:
        lines += [
            "# HELP agentflow_verification_pass_rate Fraction of verifier checks that passed",
            "# TYPE agentflow_verification_pass_rate gauge",
            f"agentflow_verification_pass_rate {vpass}",
        ]
    return "\n".join(lines) + "\n"


# ── Demo ──────────────────────────────────────────────────────────────────

@router.get("/demo-presets", response_model=list[DemoPreset], tags=["demo"])
def get_demo_presets():
    """List all available demo presets."""
    return get_all_presets()


@router.post("/demo/{preset_id}", response_model=RunResponse, tags=["demo"])
def run_demo_preset(preset_id: str, body: TaskRequestIn | None = None):
    """Run a named demo preset in mock mode."""
    try:
        preset = get_preset_by_id(preset_id)
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc))

    logger.info(
        "api_request_received",
        extra={"event": "api_request_received", "mode": "mock", "preset_id": preset_id},
    )
    task_request = TaskRequest(
        user_input=body.user_input if body else preset.user_input,
        session_id=(
            body.session_id
            if body and body.session_id
            else datetime.now(timezone.utc).strftime("%Y%m%d%H%M%S")
        ),
        user_role=body.user_role if body else "student",
        require_verification=body.require_verification if body else False,
    )
    return _run_and_cache(task_request, mode="mock")


# ── Streaming ─────────────────────────────────────────────────────────────────

def _stream_pipeline_events(task_request: TaskRequest, mode: str) -> Generator[str, None, None]:
    """
    Run the pipeline and yield Server-Sent Events for each pipeline stage.

    Event format (SSE):
        data: {"event": "...", "message": "...", ...}\n\n
    """
    def _sse(payload: dict) -> str:
        return f"data: {json.dumps(payload)}\n\n"

    yield _sse({"event": "pipeline_started", "session_id": task_request.session_id})

    try:
        orch = _build_orchestrator(mode)
        start = time.perf_counter()

        # Emit planner start
        yield _sse({"event": "agent_planner_start", "message": "Planning your request..."})

        trace = orch.run(task_request)
        latency = (time.perf_counter() - start) * 1000

        # Emit planner result
        if trace.planner_output:
            yield _sse({
                "event": "agent_planner_end",
                "task_type": trace.planner_output.task_type.value,
                "safety_decision": trace.planner_output.safety_decision.value,
                "plan_steps": len(trace.planner_output.plan),
            })

        # Emit executor results per step
        for out in trace.executor_outputs:
            yield _sse({
                "event": "agent_executor_step",
                "step_id": out.step_id,
                "response_length": len(out.raw_response),
                "latency_ms": round(out.latency_ms, 2),
            })

        # Emit verifier result
        if trace.verification_result:
            yield _sse({
                "event": "agent_verifier_end",
                "passed": trace.verification_result.passed,
                "score": trace.verification_result.score,
            })

        # Final answer
        yield _sse({
            "event": "pipeline_completed",
            "status": trace.status,
            "final_answer": trace.final_answer,
            "total_latency_ms": round(latency, 2),
            "session_id": trace.session_id,
        })

        dep.cache_trace(trace)
        dep.record_run(
            latency_ms=latency,
            status=trace.status,
            safety_decision=(
                trace.planner_output.safety_decision.value
                if trace.planner_output else "unknown"
            ),
            verify_passed=(
                trace.verification_result.passed
                if trace.verification_result else None
            ),
        )

    except Exception as exc:
        logger.error(f"Streaming pipeline error: {exc}")
        yield _sse({"event": "pipeline_error", "error": str(exc)})


@router.post("/run/stream", tags=["pipeline"])
def run_pipeline_stream(body: TaskRequestIn):
    """
    Run the pipeline and stream progress as Server-Sent Events.

    Each event is a JSON object with an 'event' field describing the stage.
    The final event 'pipeline_completed' contains the full answer.

    Example client usage:
        const es = new EventSource('/api/run/stream');
        es.onmessage = (e) => console.log(JSON.parse(e.data));
    """
    from config import get_config
    cfg = get_config()
    mode = cfg.runtime.mode
    task_request = body.to_task_request()

    return StreamingResponse(
        _stream_pipeline_events(task_request, mode),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "X-Accel-Buffering": "no",
        },
    )
