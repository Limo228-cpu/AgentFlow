"""
Executor agent — follows plan steps and produces responses using available context.
"""
from __future__ import annotations

import logging
import time
from typing import Sequence

from models.model_adapter import ModelAdapter, get_adapter
from agents.schemas import (
    ExecutorOutput,
    PlanStep,
    PlanAction,
    RetrievalContext,
    MemoryState,
)
from agents.prompts import (
    EXECUTOR_SYSTEM_PROMPT,
    EXECUTOR_STEP_PROMPT,
    SAFE_REFUSAL,
)

logger = logging.getLogger("app")


class Executor:
    """
    Executes plan steps one at a time, using RAG context and memory state.

    Each step maps to one LLM call (unless the step is RETRIEVE, which is a no-op
    since the Retriever handles that separately). Results are accumulated and
    returned as a list of ExecutorOutput objects.
    """

    def __init__(self, model_adapter: ModelAdapter | None = None) -> None:
        self._model = model_adapter or get_adapter()

    def execute_steps(
        self,
        steps: Sequence[PlanStep],
        retrieval_context: RetrievalContext | None,
        memory_state: MemoryState,
    ) -> list[ExecutorOutput]:
        """
        Execute all plan steps in order.

        RETRIEVE steps are skipped (the Retriever already produced context).
        REFUSE steps return the safe refusal text.
        All other steps trigger an LLM call.

        Returns:
            List of ExecutorOutput, one per non-RETRIEVE step.
        """
        outputs: list[ExecutorOutput] = []
        context_str = self._render_context(retrieval_context)
        memory_ctx = memory_state.to_prompt_context()

        for step in steps:
            if step.action == PlanAction.RETRIEVE:
                # Retriever already provided context — nothing to execute here
                logger.debug(
                    f"Skipping RETRIEVE step {step.step_id} (handled by Retriever)",
                    extra={"event": "executor_skip_retrieve", "step_id": step.step_id},
                )
                continue

            if step.action == PlanAction.REFUSE:
                outputs.append(
                    ExecutorOutput(
                        step_id=step.step_id,
                        raw_response=SAFE_REFUSAL,
                        context_used=self._sources_from_context(retrieval_context),
                        steps_taken=0,
                        latency_ms=0.0,
                    )
                )
                continue

            output = self._execute_step(step, context_str, memory_ctx, retrieval_context)
            outputs.append(output)

        return outputs

    def execute_single(
        self,
        step: PlanStep,
        retrieval_context: RetrievalContext | None,
        memory_state: MemoryState,
    ) -> ExecutorOutput:
        """Execute one plan step — useful for streaming or step-by-step UI."""
        context_str = self._render_context(retrieval_context)
        memory_ctx = memory_state.to_prompt_context()
        return self._execute_step(step, context_str, memory_ctx, retrieval_context)

    # ── internals ──────────────────────────────────────────────────────────────

    def _execute_step(
        self,
        step: PlanStep,
        context_str: str,
        memory_ctx: str,
        retrieval_context: RetrievalContext | None,
    ) -> ExecutorOutput:
        """Make one LLM call for a plan step."""
        start = time.perf_counter()

        system = EXECUTOR_SYSTEM_PROMPT.format(memory_context=memory_ctx)
        user = EXECUTOR_STEP_PROMPT.format(
            step_id=step.step_id,
            action=step.action.value,
            description=step.description,
            expected_output=step.expected_output,
            context=context_str or "(no context available — answer from general knowledge)",
        )

        raw = self._model.generate(system=system, user=user)
        latency_ms = (time.perf_counter() - start) * 1000

        output = ExecutorOutput(
            step_id=step.step_id,
            raw_response=raw,
            context_used=self._sources_from_context(retrieval_context),
            steps_taken=1,
            latency_ms=latency_ms,
        )

        logger.info(
            "Executor step completed",
            extra={
                "event": "agent_executor_step",
                "step_id": step.step_id,
                "action": step.action.value,
                "latency_ms": round(latency_ms, 2),
                "response_length": len(raw),
            },
        )

        return output

    @staticmethod
    def _render_context(ctx: RetrievalContext | None) -> str:
        """Build a readable context string from retrieval results."""
        if ctx is None or not ctx.chunks:
            return ""

        parts = []
        for i, chunk in enumerate(ctx.chunks, 1):
            parts.append(
                f"[Source {i}] ({chunk.source}, chunk {chunk.chunk_index + 1}/{chunk.total_chunks}, score={chunk.score:.3f})\n{chunk.text}"
            )
        header = "=== Retrieved Context ===\n"
        return header + "\n\n".join(parts)

    @staticmethod
    def _sources_from_context(ctx: RetrievalContext | None) -> list[str]:
        if ctx is None:
            return []
        return list({c.source for c in ctx.chunks})