"""API request/response schemas for FastAPI."""
from __future__ import annotations

from datetime import datetime, timezone
from typing import Any

from pydantic import BaseModel, Field

from agents.schemas import TaskRequest as _TaskRequest


class TaskRequestIn(BaseModel):
    """API input — mirrors TaskRequest but allows omitting defaults."""
    user_input: str = Field(..., min_length=1, description="User query or command")
    session_id: str | None = Field(default=None, description="Leave blank to auto-generate")
    user_role: str = Field(default="student")
    require_verification: bool = Field(default=False)
    force_rag: bool | None = Field(default=None)

    def to_task_request(self) -> _TaskRequest:
        sid = self.session_id
        if sid is None:
            sid = datetime.now(timezone.utc).strftime("%Y%m%d%H%M%S")
        return _TaskRequest(
            user_input=self.user_input,
            session_id=sid,
            user_role=self.user_role,
            require_verification=self.require_verification,
            force_rag=self.force_rag,
        )


class RunResponse(BaseModel):
    """HTTP response after a pipeline run."""
    session_id: str
    status: str
    final_answer: str
    mode: str
    total_latency_ms: float
    safety_decision: str | None = None
    task_type: str | None = None
    verification_score: float | None = None
    verification_passed: bool | None = None
    trace_id: str | None = None
    error: str | None = None


class SessionSummary(BaseModel):
    """Lightweight session overview."""
    session_id: str
    task_goal: str
    step_count: int
    key_conclusions: list[str] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)
    failed_steps: list[int] = Field(default_factory=list)


class HealthResponse(BaseModel):
    """System health check result."""
    status: str
    runtime_mode: str
    model_available: bool
    rag_index_exists: bool
    memory_dir_ok: bool
    experiment_name: str


class MetricsSnapshot(BaseModel):
    """Lightweight metrics for the most recent run."""
    run_id: str
    session_id: str
    mode: str
    status: str
    total_latency_ms: float
    task_type: str | None = None
    safety_decision: str | None = None
    verification_score: float | None = None
    verification_passed: bool | None = None
    retrieval_chunks: int = 0
    executor_steps: int = 0
    planner_steps: int = 0
    timestamp: str


class DemoPreset(BaseModel):
    """A ready-made demo scenario."""
    id: str = Field(..., description="Unique preset identifier")
    name: str = Field(..., description="Human-readable name")
    category: str = Field(..., description="safe_educational | rag_heavy | refusal | memory_heavy")
    description: str = Field(..., description="What this demo shows")
    user_input: str = Field(..., description="The query to run")
    expected_behavior: str = Field(..., description="What the system should do")
    runtime_mode: str = Field(default="mock", description="mock | replay | live")


class ErrorResponse(BaseModel):
    """Standard error format."""
    error: str
    detail: str | None = None
    session_id: str | None = None
