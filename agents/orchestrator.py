"""
Orchestrator — ties all agents into a single pipeline with retry logic and trace.
"""
from __future__ import annotations

import logging
import time
from datetime import datetime, timezone
from typing import Sequence

from config import get_config
from models.model_adapter import ModelAdapter, get_adapter
from agents.schemas import (
    TaskRequest,
    PlannerOutput,
    RetrievalContext,
    ExecutorOutput,
    VerificationResult,
    MemoryState,
    PipelineTrace,
    PipelineEvent,
    RetrievedChunk,
    PlanStep,
    PlanAction,
)
from agents.planner import Planner
from agents.executor import Executor
from agents.verifier import Verifier
from agents.memory_manager import MemoryManager

logger = logging.getLogger("app")


# ── Orchestrator ──────────────────────────────────────────────────────────────

class Orchestrator:
    """
    Single entry point that runs the full agent pipeline:

      TaskRequest
          ↓
      [Planner] → PlannerOutput
          ↓
      [Retriever] → RetrievalContext  (if use_rag=True)
          ↓
      [Executor] → list[ExecutorOutput]
          ↓
      [Verifier] → VerificationResult  (if use_verifier=True)
          ↓
      [MemoryManager] → MemoryState (updated)
          ↓
      PipelineTrace

    Features:
      - Retry logic for transient failures (configurable limit).
      - Full execution trace saved as PipelineTrace.
      - Per-step event logging.
      - Graceful degradation: if RAG fails, continues with no context.
      - Safety gate: DENIED tasks never reach Executor.
      - Memory: state is persisted between steps and across sessions.
    """

    def __init__(
        self,
        planner: Planner | None = None,
        executor: Executor | None = None,
        verifier: Verifier | None = None,
        memory_manager: MemoryManager | None = None,
        model_adapter: ModelAdapter | None = None,
    ) -> None:
        self._planner = planner or Planner(model_adapter)
        self._executor = executor or Executor(model_adapter)
        self._verifier = verifier or Verifier(model_adapter)
        self._memory = memory_manager or MemoryManager()
        self._cfg = get_config()
        self._agent_cfg = self._cfg.agents

    def run(self, request: TaskRequest) -> PipelineTrace:
        """
        Run the full pipeline for a TaskRequest.

        Returns a PipelineTrace with the complete execution record.
        """
        trace = self._init_trace(request)
        start = time.perf_counter()

        self._emit(trace, "pipeline_started", "INFO", "Agent pipeline started")

        try:
            # ── 1. Planner ──────────────────────────────────────────────────────
            self._emit(trace, "agent_planner_start", "INFO", "Planner phase started")
            planner_output = self._run_with_retry(
                lambda: self._planner.plan(request, self._memory.get_prompt_context()),
                trace,
                "planner",
            )

            if planner_output is None:
                return self._fail(trace, "Planner failed after all retries", start)

            trace.planner_output = planner_output
            self._emit(
                trace, "agent_planner_end", "INFO",
                f"Planner completed: {planner_output.task_type.value}, "
                f"{len(planner_output.plan)} steps, rag={planner_output.use_rag}"
            )

            # ── 2. Safety denial — stop here ────────────────────────────────────
            if planner_output.safety_decision.value == "denied":
                answer = planner_output.plan[0].expected_output if planner_output.plan else "Request denied."
                trace.final_answer = answer
                trace.status = "completed"
                trace.total_latency_ms = (time.perf_counter() - start) * 1000
                self._memory.add_warning(planner_output.safety_note or "Safety denial")
                self._emit(trace, "pipeline_completed", "INFO", "Pipeline completed — safety denial")
                return trace

            # ── 3. Memory: init session ─────────────────────────────────────────
            memory_state = self._memory.init_session(request.session_id, request.user_input)

            # ── 4. Retriever ────────────────────────────────────────────────────
            retrieval_context: RetrievalContext | None = None
            if planner_output.use_rag and self._cfg.rag.enabled:
                self._emit(trace, "rag_context_load_start", "INFO", "RAG retrieval phase started")
                retrieval_context = self._run_rag(planner_output.plan, trace, request)
                trace.retrieval_context = retrieval_context
                if retrieval_context:
                    self._emit(
                        trace, "rag_context_loaded", "INFO",
                        f"Loaded {retrieval_context.total_count} chunks from {retrieval_context.sources}"
                    )
                else:
                    self._emit(trace, "rag_context_empty", "WARNING", "RAG returned no results")

            # ── 5. Executor ─────────────────────────────────────────────────────
            self._emit(trace, "agent_executor_start", "INFO", "Executor phase started")
            executor_outputs = self._run_with_retry(
                lambda: self._executor.execute_steps(
                    planner_output.plan,
                    retrieval_context,
                    memory_state,
                ),
                trace,
                "executor",
            )

            if executor_outputs is None:
                return self._fail(trace, "Executor failed after all retries", start)

            trace.executor_outputs = executor_outputs
            self._emit(
                trace, "agent_executor_end", "INFO",
                f"Executor completed: {len(executor_outputs)} output(s)"
            )

            # Record each step in memory
            for output in executor_outputs:
                self._memory.record_step(
                    step_id=output.step_id,
                    action=str(planner_output.plan[output.step_id].action.value) if output.step_id < len(planner_output.plan) else "unknown",
                    outcome=output.truncated_response(200),
                    key_findings=[],
                    errors=[],
                )

            # ── 6. Verifier ────────────────────────────────────────────────────
            verification_result: VerificationResult | None = None
            effective_verifier = (
                request.require_verification
                if request.require_verification is not None
                else planner_output.use_verifier
            )

            if effective_verifier and executor_outputs:
                self._emit(trace, "agent_verifier_start", "INFO", "Verifier phase started")
                # Verify the final (last) executor output
                final_output = executor_outputs[-1]
                plan_step = planner_output.plan[final_output.step_id] if final_output.step_id < len(planner_output.plan) else None

                verification_result = self._run_with_retry(
                    lambda: self._verifier.verify(
                        user_input=request.user_input,
                        action=plan_step.action.value if plan_step else "reason",
                        response=final_output.raw_response,
                        retrieval_context=retrieval_context,
                    ),
                    trace,
                    "verifier",
                )
                trace.verification_result = verification_result

                if verification_result:
                    self._emit(
                        trace, "agent_verifier_end", "INFO",
                        f"Verifier: passed={verification_result.passed}, score={verification_result.score:.2f}"
                    )
                    # Use corrected response if verifier found issues
                    if not verification_result.passed and verification_result.corrected_response:
                        trace.final_answer = verification_result.corrected_response
                    for issue in verification_result.issues:
                        self._memory.add_warning(f"[step {final_output.step_id}] {issue.description}")
                else:
                    self._emit(trace, "agent_verifier_fail", "WARNING", "Verifier failed — using raw output")
            else:
                self._emit(trace, "agent_verifier_skip", "INFO", "Verifier skipped by config or plan")

            # ── 7. Final answer ─────────────────────────────────────────────────
            if not trace.final_answer:
                trace.final_answer = executor_outputs[-1].raw_response if executor_outputs else ""

            trace.memory_state = self._memory.get_current()
            trace.status = "completed"
            trace.total_latency_ms = (time.perf_counter() - start) * 1000

            self._emit(trace, "pipeline_completed", "INFO", f"Pipeline completed in {trace.total_latency_ms:.0f}ms")

        except Exception as exc:
            trace = self._fail(trace, f"Unhandled pipeline error: {exc}", start)
            self._memory.add_warning(str(exc))

        return trace

    # ── RAG integration ─────────────────────────────────────────────────────────

    def _run_rag(
        self,
        plan_steps: Sequence[PlanStep],
        trace: PipelineTrace,
        request: TaskRequest,
    ) -> RetrievalContext | None:
        """
        Extract RETRIEVE steps from the plan, run the retriever, accumulate results.
        Falls back gracefully if RAG is unavailable.
        """
        from rag.retriever import Retriever
        from rag.vector_store import VectorStore
        from rag.embedder import Embedder

        try:
            index_dir = Path(__file__).parent.parent / "data" / "index" \
                if not hasattr(self._cfg.rag, "get") \
                else self._cfg.rag.get("index_dir", str(Path(__file__).parent.parent / "data" / "index"))

            # Try loading the index; if not built yet, return None
            try:
                store = VectorStore.load(index_dir)
            except FileNotFoundError:
                logger.info(
                    "No RAG index found at data/index — skipping RAG",
                    extra={"event": "rag_index_missing"},
                )
                return None

            embedder = Embedder()
            retriever = Retriever(store, embedder)

            all_chunks: list[RetrievedChunk] = []
            seen_queries: set[str] = set()

            for step in plan_steps:
                if step.action == PlanAction.RETRIEVE and step.rag_query:
                    query = step.rag_query
                    if query in seen_queries:
                        continue
                    seen_queries.add(query)

                    bundle = retriever.retrieve(query, k=self._cfg.rag.top_k)
                    all_chunks.extend(
                        RetrievedChunk(
                            text=c.text,
                            source=c.source,
                            score=c.score,
                            chunk_index=c.chunk_index,
                            total_chunks=c.total_chunks,
                            doc_type=c.doc_type,
                        )
                        for c in bundle.results
                    )

            if not all_chunks:
                return None

            total_latency = sum(
                c.score for _ in all_chunks for c in all_chunks
            )  # placeholder; real latency tracked in bundle

            return RetrievalContext(
                query=request.user_input,
                chunks=all_chunks,
                total_count=len(all_chunks),
                latency_ms=0.0,
            )

        except Exception as exc:
            logger.warning(
                f"RAG retrieval failed — continuing without context: {exc}",
                extra={"event": "rag_retrieval_failed", "error": str(exc)},
            )
            return None

    # ── retry ──────────────────────────────────────────────────────────────────

    def _run_with_retry(
        self,
        fn,
        trace: PipelineTrace,
        label: str,
    ):
        limit = self._agent_cfg.retry_limit if hasattr(self._agent_cfg, "retry_limit") else 2
        last_error: Exception | None = None

        for attempt in range(limit + 1):
            try:
                return fn()
            except Exception as exc:
                last_error = exc
                logger.warning(
                    f"{label} attempt {attempt + 1} failed: {exc}",
                    extra={
                        "event": f"agent_{label}_retry",
                        "attempt": attempt + 1,
                        "error": str(exc),
                    },
                )
                if attempt < limit:
                    time.sleep(0.5 * (attempt + 1))  # backoff

        self._emit(
            trace,
            f"agent_{label}_failed",
            "ERROR",
            f"{label} exhausted all retries: {last_error}",
        )
        return None

    # ── helpers ───────────────────────────────────────────────────────────────

    def _init_trace(self, request: TaskRequest) -> PipelineTrace:
        cfg = get_config()
        return PipelineTrace(
            session_id=request.session_id,
            experiment_name=cfg.experiment.name,
            task_request=request,
            planner_output=None,
            retrieval_context=None,
            executor_outputs=[],
            verification_result=None,
            final_answer="",
            memory_state=None,
            events=[],
            status="running",
            total_latency_ms=0.0,
        )

    def _fail(self, trace: PipelineTrace, reason: str, start: float) -> PipelineTrace:
        trace.status = "failed"
        trace.total_latency_ms = (time.perf_counter() - start) * 1000
        self._emit(trace, "pipeline_failed", "ERROR", reason)
        logger.error(reason, extra={"event": "pipeline_failed", "session_id": trace.session_id})
        return trace

    def _emit(
        self,
        trace: PipelineTrace,
        event: str,
        level: str,
        message: str,
        step_id: int | None = None,
        latency_ms: float | None = None,
        **extra,
    ) -> None:
        cfg = get_config()
        pe = PipelineEvent(
            timestamp=datetime.now(timezone.utc).isoformat(),
            level=level,
            event=event,
            module="orchestrator",
            message=message,
            experiment_name=cfg.experiment.name,
            step_id=step_id,
            latency_ms=latency_ms,
            session_id=trace.session_id,
            extra=extra,
        )
        trace.events.append(pe)
        # Also emit to the app logger (extra dict must not contain LogRecord reserved fields)
        _RESERVED = frozenset([
            "message", "level", "module", "funcName", "filename", "lineno",
            "pathname", "process", "thread", "threadName", "name", "asctime",
            "created", "msecs", "relativeCreated", "exc_info", "exc_text",
            "stack_info", "msg", "args",
        ])
        d = pe.to_log_dict()
        safe_dict = {k: v for k, v in d.items() if k not in _RESERVED and k not in ("event", "timestamp", "extra")}
        log_fn = logger.info
        if level == "WARNING":
            log_fn = logger.warning
        elif level == "ERROR":
            log_fn = logger.error
        log_fn(message, extra=safe_dict)
