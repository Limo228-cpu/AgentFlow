"""
Data schemas for the agent layer (Stage 4).

All structures are Pydantic models with explicit validation.
These schemas define the contract between every stage of the agent pipeline.
"""
from __future__ import annotations

from datetime import datetime, timezone
from enum import Enum
from typing import Any

from pydantic import BaseModel, Field, field_validator


# ── Task & Input ───────────────────────────────────────────────────────────────

class TaskType(str, Enum):
    """High-level classification of the incoming task."""
    EXPLANATION = "explanation"
    ANALYSIS = "analysis"
    COMPARISON = "comparison"
    INSTRUCTION = "instruction"
    TROUBLESHOOTING = "troubleshooting"
    SUMMARIZATION = "summarization"
    GENERATION = "generation"
    UNKNOWN = "unknown"


class SafetyDecision(str, Enum):
    """Result of the safety gate check."""
    ALLOWED = "allowed"
    DENIED = "denied"
    WARNED = "warned"  # proceed with caution, educational framing only


class TaskRequest(BaseModel):
    """The outermost input to the agent pipeline."""
    user_input: str = Field(..., description="Raw user query or command")
    session_id: str = Field(default_factory=lambda: datetime.now(timezone.utc).strftime("%Y%m%d%H%M%S"))
    user_role: str = Field(default="student", description="Role context: student, researcher, analyst")
    require_verification: bool = Field(default=False, description="Whether to run the verifier")
    force_rag: bool | None = Field(default=None, description="Override rag.enabled from config")


# ── Plan ───────────────────────────────────────────────────────────────────────

class PlanAction(str, Enum):
    """The kind of action a plan step describes."""
    RETRIEVE = "retrieve"          # fetch context from the knowledge base
    EXPLAIN = "explain"            # give a plain explanation
    ANALYZE = "analyze"            # decompose and inspect
    COMPARE = "compare"            # contrast two or more items
    SUMMARIZE = "summarize"        # condense to key points
    VERIFY = "verify"              # run the verifier (explicit step)
    REASON = "reason"              # general reasoning with context
    OUTPUT = "output"              # final formatted response
    REFUSE = "refuse"              # safe denial of the request


class PlanStep(BaseModel):
    """A single atomic step within a plan."""
    step_id: int = Field(..., ge=0, description="Step index, 0-based")
    action: PlanAction = Field(..., description="Kind of action")
    description: str = Field(..., description="Plain-language description of what this step does")
    rag_query: str | None = Field(default=None, description="RAG search query if action==RETRIEVE")
    expected_output: str = Field(..., description="What this step should produce")


class PlannerOutput(BaseModel):
    """Planner's structured response."""
    task_type: TaskType = Field(..., description="Classified task type")
    plan: list[PlanStep] = Field(..., description="Ordered list of steps")
    use_rag: bool = Field(..., description="Whether to enable RAG for this task")
    use_verifier: bool = Field(..., description="Whether to invoke the verifier")
    safety_decision: SafetyDecision = Field(..., description="Safety gate outcome")
    safety_note: str | None = Field(default=None, description="Reason for denial or warning")
    ambiguity: str | None = Field(default=None, description="If task is ambiguous, note it here")


# ── Retrieval ───────────────────────────────────────────────────────────────────

class RetrievedChunk(BaseModel):
    """A single chunk returned by the retriever."""
    text: str = Field(..., description="Chunk content")
    source: str = Field(..., description="File path or source identifier")
    score: float = Field(..., ge=0.0, le=1.0, description="Relevance score from FAISS")
    chunk_index: int = Field(default=0, ge=0)
    total_chunks: int = Field(default=1, ge=1)
    doc_type: str = Field(default="unknown")


class RetrievalContext(BaseModel):
    """Full context bundle from the retriever."""
    query: str = Field(..., description="Original query sent to the retriever")
    chunks: list[RetrievedChunk] = Field(default_factory=list)
    total_count: int = Field(..., description="Total chunks retrieved")
    latency_ms: float = Field(default=0.0, ge=0.0)


# ── Execution ─────────────────────────────────────────────────────────────────

class ExecutorOutput(BaseModel):
    """Output produced by the executor given a plan step and context."""
    step_id: int = Field(..., ge=0, description="Which plan step this answers")
    raw_response: str = Field(..., description="Raw LLM response text")
    context_used: list[str] = Field(
        default_factory=list,
        description="Source files that contributed to this response"
    )
    steps_taken: int = Field(default=1, ge=0, description="Number of LLM calls made for this step (0 for REFUSE/RETRIEVE)")
    latency_ms: float = Field(default=0.0, ge=0.0)

    def truncated_response(self, max_chars: int = 2000) -> str:
        if len(self.raw_response) <= max_chars:
            return self.raw_response
        return self.raw_response[:max_chars] + f"\n\n[OUTPUT TRUNCATED after {max_chars} chars]"


# ── Verification ──────────────────────────────────────────────────────────────

class IssueSeverity(str, Enum):
    """How serious a found issue is."""
    CRITICAL = "critical"  # factually wrong or dangerous
    MODERATE = "moderate"  # incomplete or misleading
    MINOR = "minor"        # style / minor omission


class Issue(BaseModel):
    """A single issue found by the verifier."""
    description: str = Field(..., description="Plain description of the issue")
    severity: IssueSeverity = Field(...)
    suggested_fix: str | None = Field(default=None, description="How to address this issue")
    location: str | None = Field(default=None, description="Where in the response the issue was found")


class VerificationResult(BaseModel):
    """Verifier's structured assessment."""
    passed: bool = Field(..., description="True if the answer meets quality bar")
    score: float = Field(..., ge=0.0, le=1.0, description="Overall quality score")
    issues: list[Issue] = Field(default_factory=list)
    corrected_response: str | None = Field(
        default=None,
        description="Revised response if verifier produced a fix"
    )
    verifier_note: str | None = Field(default=None, description="General assessment note")
    latency_ms: float = Field(default=0.0, ge=0.0)


# ── Memory ────────────────────────────────────────────────────────────────────

class MemoryStep(BaseModel):
    """Record of a single pipeline step for memory."""
    step_id: int
    action: str
    outcome: str = Field(..., description="One-line summary of what happened")
    key_findings: list[str] = Field(default_factory=list)
    errors: list[str] = Field(default_factory=list)


class MemoryState(BaseModel):
    """
    Compact, serializable state for the current session.
    Designed to be small enough to fit in a prompt context window.
    """
    session_id: str = Field(...)
    task_goal: str = Field(default="", description="The original user task")
    completed_steps: list[MemoryStep] = Field(default_factory=list)
    key_conclusions: list[str] = Field(default_factory=list, description="Key findings so far")
    warnings: list[str] = Field(default_factory=list, description="Non-blocking issues noted")
    failed_steps: list[int] = Field(default_factory=list, description="step_ids that failed")
    step_count: int = Field(default=0, ge=0)

    def add_step(self, step: MemoryStep) -> None:
        self.completed_steps.append(step)
        self.step_count += 1

    def add_conclusion(self, text: str) -> None:
        if text and text not in self.key_conclusions:
            self.key_conclusions.append(text)

    def add_warning(self, text: str) -> None:
        if text and text not in self.warnings:
            self.warnings.append(text)

    def to_prompt_context(self) -> str:
        """Render as a compact single-paragraph string for prompt injection."""
        parts = [f"Session: {self.session_id} | Task: {self.task_goal}"]
        if self.key_conclusions:
            parts.append(f"Conclusions: {'; '.join(self.key_conclusions)}")
        if self.warnings:
            parts.append(f"Warnings: {'; '.join(self.warnings)}")
        if self.failed_steps:
            parts.append(f"Failed steps: {self.failed_steps}")
        return " | ".join(parts)


# ── Pipeline Trace ────────────────────────────────────────────────────────────

class PipelineEvent(BaseModel):
    """A single logged event during pipeline execution."""
    timestamp: str = Field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat()
    )
    level: str = Field(default="INFO")
    event: str = Field(...)
    module: str = Field(default="orchestrator")
    message: str = Field(...)
    experiment_name: str = Field(...)
    step_id: int | None = Field(default=None)
    latency_ms: float | None = Field(default=None)
    session_id: str | None = Field(default=None)
    extra: dict[str, Any] = Field(default_factory=dict)

    def to_log_dict(self) -> dict[str, Any]:
        return {
            "timestamp": self.timestamp,
            "level": self.level,
            "event": self.event,
            "module": self.module,
            "message": self.message,
            "experiment_name": self.experiment_name,
            "step_id": self.step_id,
            "latency_ms": round(self.latency_ms, 2) if self.latency_ms is not None else None,
            "session_id": self.session_id,
            **self.extra,
        }


class PipelineTrace(BaseModel):
    """Full execution trace for a single pipeline run."""
    session_id: str = Field(...)
    experiment_name: str = Field(...)
    task_request: TaskRequest = Field(...)
    planner_output: PlannerOutput | None = Field(default=None)
    retrieval_context: RetrievalContext | None = Field(default=None)
    executor_outputs: list[ExecutorOutput] = Field(default_factory=list)
    verification_result: VerificationResult | None = Field(default=None)
    final_answer: str = Field(default="")
    memory_state: MemoryState | None = Field(default=None)
    events: list[PipelineEvent] = Field(default_factory=list)
    status: str = Field(default="running")  # running | completed | failed
    total_latency_ms: float = Field(default=0.0, ge=0.0)
