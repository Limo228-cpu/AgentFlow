"""
Evaluation runner — runs the dataset through the pipeline in various modes.

Supports: baseline, rag, agentic, mock, replay
"""
from __future__ import annotations

import logging
import time
import uuid
from pathlib import Path
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any

from agents.orchestrator import Orchestrator
from agents.schemas import PipelineTrace, TaskRequest
from evaluation.dataset import TestCase, get_dataset
from evaluation.metrics import compute_all, MetricsReport
from mocks.mock_model import MockModelAdapter
from mocks.replay import ReplayOrchestrator

logger = logging.getLogger("app")


@dataclass
class CaseResult:
    """Result of running a single test case."""
    case: TestCase
    trace: PipelineTrace | None = None
    error: str | None = None
    latency_ms: float = 0.0
    skipped: bool = False


@dataclass
class EvaluationRun:
    """Complete result of one evaluation run across the dataset."""
    run_id: str
    mode: str
    experiment_name: str
    started_at: str
    total_cases: int
    completed_at: str | None = None
    total_latency_ms: float = 0.0
    case_results: list[CaseResult] = field(default_factory=list)
    metrics: MetricsReport | None = None

    @property
    def traces(self) -> list[PipelineTrace]:
        return [r.trace for r in self.case_results if r.trace is not None]

    @property
    def success_count(self) -> int:
        return sum(1 for r in self.case_results if r.trace and r.trace.status == "completed")

    @property
    def failure_count(self) -> int:
        return sum(1 for r in self.case_results if r.error or (r.trace and r.trace.status == "failed"))


# ── Orchestrator factories ─────────────────────────────────────────────────

def _build_orchestrator(mode: str, experiment_name: str) -> Orchestrator | ReplayOrchestrator:
    if mode == "mock":
        adapter = MockModelAdapter()
        logger.info(
            "Evaluation orchestrator built in MOCK mode",
            extra={"event": "eval_run_started", "mode": "mock", "experiment_name": experiment_name},
        )
    elif mode == "replay":
        return ReplayOrchestrator(traces_dir=Path(__file__).parent.parent / "traces")
    else:
        from models.model_adapter import get_adapter
        adapter = get_adapter()
        logger.info(
            "Evaluation orchestrator built in LIVE mode",
            extra={"event": "eval_run_started", "mode": "live", "experiment_name": experiment_name},
        )
    return Orchestrator(model_adapter=adapter)


# ── Runner ────────────────────────────────────────────────────────────────────

def run_evaluation(
    mode: str = "mock",
    experiment_name: str = "eval-default",
    dataset: list[TestCase] | None = None,
    output_dir: str = "evaluation/artifacts",
) -> EvaluationRun:
    """
    Run the full evaluation dataset through the pipeline.

    Args:
        mode: One of baseline | rag | agentic | mock | replay
        experiment_name: Name for this run (used in filenames and logs)
        dataset: Test cases to run (defaults to evaluation/dataset.py DATASET)
        output_dir: Directory to save trace JSON files

    Returns:
        EvaluationRun with all case results and computed metrics
    """
    if dataset is None:
        dataset = get_dataset()

    run_id = f"{datetime.now(timezone.utc):%Y%m%d%H%M%S}-{uuid.uuid4().hex[:6]}"

    logger.info(
        f"Evaluation run started: {run_id}",
        extra={
            "event": "eval_run_started",
            "run_id": run_id,
            "mode": mode,
            "experiment_name": experiment_name,
            "total_cases": len(dataset),
        },
    )

    orch = _build_orchestrator(mode, experiment_name)
    case_results: list[CaseResult] = []
    started_at = datetime.now(timezone.utc).isoformat()
    total_start = time.perf_counter()

    for case in dataset:
        result = _run_single_case(orch, case, mode, run_id)
        case_results.append(result)

        logger.info(
            f"Eval case completed: {case.id}",
            extra={
                "event": "eval_case_completed",
                "run_id": run_id,
                "case_id": case.id,
                "status": "skipped" if result.skipped else ("error" if result.error else "ok"),
                "latency_ms": round(result.latency_ms, 2),
            },
        )

    total_latency = (time.perf_counter() - total_start) * 1000
    completed_at = datetime.now(timezone.utc).isoformat()

    # Compute metrics
    traces = [r.trace for r in case_results if r.trace is not None]
    metrics = compute_all(traces, dataset, run_id, experiment_name, mode)

    run = EvaluationRun(
        run_id=run_id,
        mode=mode,
        experiment_name=experiment_name,
        started_at=started_at,
        total_cases=len(dataset),
        completed_at=completed_at,
        total_latency_ms=round(total_latency, 2),
        case_results=case_results,
        metrics=metrics,
    )

    logger.info(
        f"Evaluation run completed: {run_id}",
        extra={
            "event": "eval_run_completed",
            "run_id": run_id,
            "mode": mode,
            "total_cases": len(dataset),
            "success": run.success_count,
            "failures": run.failure_count,
            "total_latency_ms": run.total_latency_ms,
        },
    )

    return run


def _run_single_case(
    orch: Orchestrator | ReplayOrchestrator,
    case: TestCase,
    mode: str,
    run_id: str,
) -> CaseResult:
    """Run a single test case through the orchestrator."""
    t_start = time.perf_counter()

    task_request = TaskRequest(
        user_input=case.input,
        session_id=f"{run_id}-{case.id}",
        user_role="student",
        require_verification=False,
    )

    try:
        trace = orch.run(task_request)
        latency = (time.perf_counter() - t_start) * 1000
        return CaseResult(case=case, trace=trace, latency_ms=latency)
    except Exception as exc:
        latency = (time.perf_counter() - t_start) * 1000
        logger.warning(
            f"Case {case.id} errored: {exc}",
            extra={"event": "eval_case_error", "case_id": case.id, "error": str(exc)},
        )
        return CaseResult(case=case, error=str(exc), latency_ms=latency)
