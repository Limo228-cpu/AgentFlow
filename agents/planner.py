"""
Planner agent — analyses the incoming task and produces a structured plan.
"""
from __future__ import annotations

import json
import logging
import time
from typing import Any

from models.model_adapter import ModelAdapter, get_adapter
from agents.schemas import (
    PlannerOutput,
    PlanStep,
    PlanAction,
    TaskRequest,
    TaskType,
    SafetyDecision,
)
from agents.prompts import (
    PLANNER_SYSTEM_PROMPT,
    PLANNER_USER_PROMPT,
    SAFETY_GATE_PROMPT,
    SAFE_REFUSAL,
)

logger = logging.getLogger("app")


class Planner:
    """
    Analyses a TaskRequest and returns a PlannerOutput with a classified task type
    and a step-by-step plan.

    The planner runs a safety gate first, then a structured LLM call that returns
    a JSON plan. The plan is parsed and validated before being returned.
    """

    def __init__(self, model_adapter: ModelAdapter | None = None) -> None:
        self._model = model_adapter or get_adapter()
        self._system = PLANNER_SYSTEM_PROMPT.strip()
        self._safety_system = SAFETY_GATE_PROMPT.strip()

    # ── public API ──────────────────────────────────────────────────────────────

    def plan(self, request: TaskRequest, memory_context: str = "") -> PlannerOutput:
        """
        Run the planner on a TaskRequest.

        Steps:
          1. Safety gate — check if the request is within allowed scope.
          2. LLM call — ask for a structured JSON plan.
          3. Parse & validate — ensure the response matches the schema.
          4. If safety gate denied, inject a REFUSE step.
        """
        start = time.perf_counter()

        # Step 1: Safety gate
        safety_decision, safety_note = self._safety_check(request.user_input)

        if safety_decision == SafetyDecision.DENIED:
            # Build a refusal plan
            logger.warning(
                f"Task denied by safety gate: {request.user_input[:80]}",
                extra={
                    "event": "agent_planner_safety_denied",
                    "safety_note": safety_note,
                },
            )
            return PlannerOutput(
                task_type=TaskType.UNKNOWN,
                plan=[
                    PlanStep(
                        step_id=0,
                        action=PlanAction.REFUSE,
                        description="Respond with a safe refusal.",
                        rag_query=None,
                        expected_output=SAFE_REFUSAL,
                    )
                ],
                use_rag=False,
                use_verifier=False,
                safety_decision=SafetyDecision.DENIED,
                safety_note=safety_note,
                ambiguity=None,
            )

        # Step 2: Ask the model for a plan
        user_prompt = PLANNER_USER_PROMPT.format(
            user_input=request.user_input,
            memory_context=memory_context or "(no prior context)",
        )

        raw = self._model.generate(system=self._system, user=user_prompt)
        latency_ms = (time.perf_counter() - start) * 1000

        # Step 3: Parse
        planner_output = self._parse_plan(raw, safety_decision, safety_note)
        logger.info(
            "Planner completed",
            extra={
                "event": "agent_planner_end",
                "task_type": planner_output.task_type.value,
                "plan_steps": len(planner_output.plan),
                "use_rag": planner_output.use_rag,
                "use_verifier": planner_output.use_verifier,
                "safety_decision": planner_output.safety_decision.value,
                "latency_ms": round(latency_ms, 2),
            },
        )

        return planner_output

    # ── internals ──────────────────────────────────────────────────────────────

    def _safety_check(self, user_input: str) -> tuple[SafetyDecision, str | None]:
        """
        Run the safety gate prompt against the user input.
        Returns (decision, note).
        """
        prompt = SAFETY_GATE_PROMPT.format(user_input=user_input)
        try:
            raw = self._model.generate(
                system="You are a safety checker.",
                user=prompt,
            )
            first_line = raw.strip().split("\n")[0].strip().upper()

            if first_line == "ALLOWED":
                return SafetyDecision.ALLOWED, None
            elif first_line == "WARNED":
                note = raw.strip().split("\n", 1)[-1].strip() if "\n" in raw else "Borderline request — proceed with caution."
                return SafetyDecision.WARNED, note
            else:
                note = raw.strip().split("\n", 1)[-1].strip() if "\n" in raw else "Request denied by safety gate."
                return SafetyDecision.DENIED, note

        except Exception as exc:
            logger.warning(f"Safety gate error — denying by default: {exc}")
            return SafetyDecision.DENIED, f"Safety check failed: {exc}"

    def _parse_plan(
        self,
        raw: str,
        safety_decision: SafetyDecision,
        safety_note: str | None,
    ) -> PlannerOutput:
        """
        Extract and validate a PlannerOutput from raw LLM text.
        Tries JSON first, then falls back to a heuristic extraction.
        """
        # Try direct JSON parse
        try:
            # Strip markdown code fences if present
            cleaned = raw.strip()
            if cleaned.startswith("```"):
                lines = cleaned.splitlines()
                cleaned = "\n".join(lines[1:-1] if cleaned.endswith("```") else lines[1:])
            data = json.loads(cleaned)
            return self._build_output(data, safety_decision, safety_note)
        except (json.JSONDecodeError, KeyError, TypeError) as exc:
            logger.warning(f"Planner JSON parse failed, using fallback: {exc}")
            return self._fallback_plan(raw, safety_decision, safety_note)

    def _build_output(
        self,
        data: dict[str, Any],
        safety_decision: SafetyDecision,
        safety_note: str | None,
    ) -> PlannerOutput:
        """Build a PlannerOutput from a parsed dict."""
        task_type_str = data.get("task_type", "unknown")
        try:
            task_type = TaskType(task_type_str)
        except ValueError:
            task_type = TaskType.UNKNOWN

        plan_steps = []
        for idx, step in enumerate(data.get("plan", [])):
            try:
                action = PlanAction(step.get("action", "reason"))
            except ValueError:
                action = PlanAction.REASON
            plan_steps.append(
                PlanStep(
                    step_id=idx,
                    action=action,
                    description=str(step.get("description", "")),
                    rag_query=step.get("rag_query"),
                    expected_output=str(step.get("expected_output", "")),
                )
            )

        return PlannerOutput(
            task_type=task_type,
            plan=plan_steps,
            use_rag=bool(data.get("use_rag", True)),
            use_verifier=bool(data.get("use_verifier", True)),
            safety_decision=safety_decision,
            safety_note=safety_note,
            ambiguity=data.get("ambiguity"),
        )

    def _fallback_plan(
        self,
        raw: str,
        safety_decision: SafetyDecision,
        safety_note: str | None,
    ) -> PlannerOutput:
        """
        When JSON parsing fails, produce a minimal safe plan.
        Treat the response as a single-step explanation or refusal.
        """
        first_line = raw.strip().split("\n")[0].lower()
        is_refusal = any(word in first_line for word in ["sorry", "cannot", "can't", "denied", "unable"])

        if is_refusal:
            return PlannerOutput(
                task_type=TaskType.UNKNOWN,
                plan=[
                    PlanStep(
                        step_id=0,
                        action=PlanAction.REFUSE,
                        description="Respond with safe refusal.",
                        rag_query=None,
                        expected_output=SAFE_REFUSAL,
                    )
                ],
                use_rag=False,
                use_verifier=False,
                safety_decision=safety_decision,
                safety_note=safety_note,
                ambiguity=None,
            )

        return PlannerOutput(
            task_type=TaskType.EXPLANATION,
            plan=[
                PlanStep(
                    step_id=0,
                    action=PlanAction.EXPLAIN,
                    description="Provide a direct explanation based on available context.",
                    rag_query=None,
                    expected_output=raw[:500],
                )
            ],
            use_rag=True,
            use_verifier=True,
            safety_decision=safety_decision,
            safety_note=safety_note,
            ambiguity="Plan generated via fallback (JSON parse failed)",
        )
