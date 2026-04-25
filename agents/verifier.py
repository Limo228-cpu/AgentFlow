"""
Verifier agent — checks executor responses for correctness, completeness, and safety.
"""
from __future__ import annotations

import json
import logging
import time
from typing import Any

from models.model_adapter import ModelAdapter, get_adapter
from agents.schemas import (
    VerificationResult,
    Issue,
    IssueSeverity,
    RetrievalContext,
)
from agents.prompts import VERIFIER_SYSTEM_PROMPT, VERIFIER_USER_PROMPT

logger = logging.getLogger("app")


class Verifier:
    """
    Verifies an executor response against the original task, plan action, and context.

    Runs a structured LLM call that returns a JSON VerificationResult.
    Handles JSON parse failures gracefully with a fallback assessment.
    """

    def __init__(self, model_adapter: ModelAdapter | None = None) -> None:
        self._model = model_adapter or get_adapter()
        self._system = VERIFIER_SYSTEM_PROMPT.strip()

    def verify(
        self,
        user_input: str,
        action: str,
        response: str,
        retrieval_context: RetrievalContext | None,
    ) -> VerificationResult:
        """
        Run the verifier on a response.

        Args:
            user_input: Original user request.
            action: The plan action this response was supposed to fulfill.
            response: The executor's raw response text.
            retrieval_context: RAG context that was available (for factual grounding).

        Returns:
            VerificationResult with score, issues, and optionally a corrected version.
        """
        start = time.perf_counter()

        context_str = self._render_context(retrieval_context)
        user_prompt = VERIFIER_USER_PROMPT.format(
            user_input=user_input,
            action=action,
            response=response,
            context=context_str or "(no context)",
        )

        raw = self._model.generate(system=self._system, user=user_prompt)
        latency_ms = (time.perf_counter() - start) * 1000

        result = self._parse(raw, latency_ms)
        logger.info(
            "Verifier completed",
            extra={
                "event": "agent_verifier_end",
                "passed": result.passed,
                "score": result.score,
                "issues_count": len(result.issues),
                "latency_ms": round(latency_ms, 2),
            },
        )
        return result

    # ── internals ──────────────────────────────────────────────────────────────

    def _render_context(self, ctx: RetrievalContext | None) -> str:
        if ctx is None or not ctx.chunks:
            return ""
        parts = []
        for i, chunk in enumerate(ctx.chunks, 1):
            parts.append(f"[{i}] ({chunk.source}) {chunk.text[:300]}")
        return "\n".join(parts)

    def _parse(self, raw: str, latency_ms: float) -> VerificationResult:
        """Parse verifier JSON output, with fallback on failure."""
        try:
            cleaned = raw.strip()
            if cleaned.startswith("```"):
                lines = cleaned.splitlines()
                cleaned = "\n".join(lines[1:-1] if cleaned.endswith("```") else lines[1:])
            data = json.loads(cleaned)
            return self._build_result(data, latency_ms)
        except (json.JSONDecodeError, KeyError, TypeError) as exc:
            logger.warning(f"Verifier JSON parse failed, using fallback: {exc}")
            return self._fallback_result(raw, latency_ms)

    def _build_result(self, data: dict[str, Any], latency_ms: float) -> VerificationResult:
        issues = []
        for item in data.get("issues", []):
            try:
                severity = IssueSeverity(item.get("severity", "minor"))
            except ValueError:
                severity = IssueSeverity.MINOR
            issues.append(
                Issue(
                    description=str(item.get("description", "")),
                    severity=severity,
                    suggested_fix=item.get("suggested_fix"),
                    location=item.get("location"),
                )
            )

        return VerificationResult(
            passed=bool(data.get("passed", False)),
            score=float(data.get("score", 0.0)),
            issues=issues,
            corrected_response=data.get("corrected_response"),
            verifier_note=data.get("verifier_note"),
            latency_ms=latency_ms,
        )

    def _fallback_result(self, raw: str, latency_ms: float) -> VerificationResult:
        """When JSON fails, do a simple keyword-based heuristic assessment."""
        text_lower = raw.lower()
        warning_signals = [
            "critical", "error", "wrong", "incomplete", "unsafe",
            "harmful", "exploit", "unauthorized", "illegal",
        ]
        severity_hits = [w for w in warning_signals if w in text_lower]

        if severity_hits:
            return VerificationResult(
                passed=False,
                score=0.3,
                issues=[
                    Issue(
                        description=f"Fallback verifier flagged: {', '.join(severity_hits)}",
                        severity=IssueSeverity.MODERATE,
                        suggested_fix=None,
                        location=None,
                    )
                ],
                corrected_response=None,
                verifier_note=f"Full JSON parse failed. Heuristic flagged: {severity_hits}",
                latency_ms=latency_ms,
            )

        return VerificationResult(
            passed=True,
            score=0.7,
            issues=[],
            corrected_response=None,
            verifier_note="Fallback mode — full JSON parse failed, heuristic assessment applied.",
            latency_ms=latency_ms,
        )
