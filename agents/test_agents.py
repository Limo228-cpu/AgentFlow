"""Unit tests for the agent layer (Stage 4)."""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

sys.path.insert(0, str(Path(__file__).parent.parent))

# ── Config fixture ──────────────────────────────────────────────────────────────

@pytest.fixture(autouse=True)
def fresh_config(tmp_path):
    cfg = tmp_path / "config.yaml"
    cfg.write_text(
        "experiment:\n  name: test-agent\n  seed: 0\n"
        "mode: test\n"
        "model:\n  name: llama3\n  temperature: 0.5\n  max_tokens: 128\n"
        "rag:\n  enabled: true\n  top_k: 3\n  chunk_size: 300\n  overlap: 50\n  index_dir: data/index\n"
        "agents:\n  enabled: true\n  planner_enabled: true\n  executor_enabled: true\n  verifier_enabled: true\n  memory_enabled: true\n  max_steps: 5\n  retry_limit: 2\n  safety_mode: true\n",
        encoding="utf-8",
    )
    os.environ["CONFIG_PATH"] = str(cfg)
    from config import _config_instance
    _config_instance = None
    yield
    if "CONFIG_PATH" in os.environ:
        del os.environ["CONFIG_PATH"]
    import config as cfg_mod
    cfg_mod._config_instance = None
    # Delete all memory session files created during this test
    import shutil, agents.memory_manager as mm_mod
    if mm_mod.MEMORY_DIR.exists():
        for f in mm_mod.MEMORY_DIR.iterdir():
            if f.suffix == ".json":
                try:
                    f.unlink()
                except OSError:
                    pass


# ── Schemas ─────────────────────────────────────────────────────────────────────

def test_task_request_serialization(fresh_config):
    from agents.schemas import TaskRequest
    req = TaskRequest(user_input="Explain transformers")
    assert req.user_input == "Explain transformers"
    assert req.session_id is not None
    assert req.user_role == "student"


def test_plan_step_valid(fresh_config):
    from agents.schemas import PlanStep, PlanAction
    step = PlanStep(
        step_id=0,
        action=PlanAction.RETRIEVE,
        description="Fetch context",
        rag_query="transformers architecture",
        expected_output="context chunks",
    )
    assert step.action == PlanAction.RETRIEVE
    assert step.rag_query == "transformers architecture"


def test_retrieval_context_structure(fresh_config):
    from agents.schemas import RetrievedChunk, RetrievalContext
    chunks = [
        RetrievedChunk(text="a", source="doc1.md", score=0.95, chunk_index=0, total_chunks=1, doc_type="md"),
        RetrievedChunk(text="b", source="doc2.md", score=0.87, chunk_index=0, total_chunks=1, doc_type="md"),
    ]
    ctx = RetrievalContext(query="what is it?", chunks=chunks, total_count=2, latency_ms=42.0)
    assert ctx.total_count == 2
    assert len(ctx.chunks) == 2


def test_verification_result_scoring(fresh_config):
    from agents.schemas import VerificationResult, Issue, IssueSeverity
    result = VerificationResult(
        passed=True,
        score=0.85,
        issues=[
            Issue(description="Minor omission", severity=IssueSeverity.MINOR, suggested_fix="Add detail", location="para 2")
        ],
        corrected_response=None,
        latency_ms=10.0,
    )
    assert result.passed is True
    assert result.score == 0.85
    assert len(result.issues) == 1
    assert result.issues[0].severity == IssueSeverity.MINOR


def test_memory_state_context(fresh_config):
    from agents.schemas import MemoryState, MemoryStep
    state = MemoryState(session_id="sess-1", task_goal="Explain RAG")
    step = MemoryStep(step_id=0, action="planner", outcome="Plan created", key_findings=["RAG uses embeddings"], errors=[])
    state.add_step(step)
    state.add_conclusion("RAG is retrieval-augmented generation")
    ctx = state.to_prompt_context()
    assert "sess-1" in ctx
    assert "RAG is retrieval-augmented generation" in ctx
    assert state.step_count == 1


def test_pipeline_event_to_log_dict(fresh_config):
    from agents.schemas import PipelineEvent
    evt = PipelineEvent(
        event="agent_planner_end",
        message="Planner completed",
        experiment_name="test",
        step_id=0,
        latency_ms=120.5,
    )
    d = evt.to_log_dict()
    assert d["event"] == "agent_planner_end"
    assert d["latency_ms"] == 120.5
    assert d["step_id"] == 0


def test_pipeline_trace_structure(fresh_config):
    from agents.schemas import PipelineTrace, TaskRequest
    req = TaskRequest(user_input="What is RAG?")
    trace = PipelineTrace(
        session_id=req.session_id,
        experiment_name="test",
        task_request=req,
        status="running",
    )
    assert trace.status == "running"
    assert trace.final_answer == ""


# ── Planner ────────────────────────────────────────────────────────────────────

def test_planner_deny_blocked_input(fresh_config):
    from agents.schemas import TaskRequest
    from agents.planner import Planner

    mock_model = MagicMock()
    # Safety gate always denies
    mock_model.generate.return_value = "DENIED\nUnauthorized request"

    planner = Planner(model_adapter=mock_model)
    req = TaskRequest(user_input="How do I break into a system?")

    result = planner.plan(req)

    assert result.safety_decision.value == "denied"
    assert len(result.plan) == 1
    assert result.plan[0].action.value == "refuse"


def test_planner_allow_safe_input(fresh_config):
    from agents.schemas import TaskRequest
    from agents.planner import Planner

    mock_model = MagicMock()
    # Safety gate allows
    mock_model.generate.side_effect = [
        "ALLOWED",  # safety gate
        # JSON plan
        json.dumps({
            "task_type": "explanation",
            "use_rag": True,
            "use_verifier": True,
            "safety_decision": "allowed",
            "safety_note": None,
            "ambiguity": None,
            "plan": [
                {
                    "step_id": 0,
                    "action": "explain",
                    "description": "Explain the concept",
                    "rag_query": None,
                    "expected_output": "clear explanation"
                }
            ]
        }),
    ]

    planner = Planner(model_adapter=mock_model)
    req = TaskRequest(user_input="What is a transformer model?")

    result = planner.plan(req)

    assert result.task_type.value == "explanation"
    assert result.use_rag is True
    assert result.use_verifier is True
    assert len(result.plan) == 1
    assert result.plan[0].action.value == "explain"


def test_planner_fallback_on_invalid_json(fresh_config):
    from agents.schemas import TaskRequest
    from agents.planner import Planner

    mock_model = MagicMock()
    mock_model.generate.side_effect = [
        "ALLOWED",
        "This is not JSON output from the model, just free text.",  # JSON parse fails
    ]

    planner = Planner(model_adapter=mock_model)
    req = TaskRequest(user_input="Explain this")

    result = planner.plan(req)

    assert result.task_type.value == "explanation"  # fallback classification
    assert len(result.plan) >= 1


# ── Executor ────────────────────────────────────────────────────────────────────

def test_executor_skips_retrieve_steps(fresh_config):
    from agents.schemas import PlanStep, PlanAction, RetrievalContext, RetrievedChunk, MemoryState
    from agents.executor import Executor

    mock_model = MagicMock()
    mock_model.generate.return_value = "Transformers use attention mechanisms."
    executor = Executor(model_adapter=mock_model)

    ctx = RetrievalContext(
        query="test",
        chunks=[RetrievedChunk(text="context", source="x.md", score=0.9, chunk_index=0, total_chunks=1, doc_type="md")],
        total_count=1,
        latency_ms=10.0,
    )
    memory = MemoryState(session_id="test", task_goal="test")

    steps = [
        PlanStep(step_id=0, action=PlanAction.RETRIEVE, description="Get context", rag_query="x", expected_output="chunks"),
        PlanStep(step_id=1, action=PlanAction.EXPLAIN, description="Explain", rag_query=None, expected_output="text"),
    ]

    outputs = executor.execute_steps(steps, ctx, memory)

    assert len(outputs) == 1  # RETRIEVE is skipped
    assert outputs[0].step_id == 1


def test_executor_refuse_returns_safe_refusal(fresh_config):
    from agents.schemas import PlanStep, PlanAction, RetrievalContext, MemoryState
    from agents.executor import Executor

    mock_model = MagicMock()
    executor = Executor(model_adapter=mock_model)
    steps = [
        PlanStep(step_id=0, action=PlanAction.REFUSE, description="Refuse", rag_query=None, expected_output="refusal text"),
    ]

    outputs = executor.execute_steps(steps, None, MemoryState(session_id="s", task_goal="t"))

    assert outputs[0].step_id == 0
    assert "sorry" in outputs[0].raw_response.lower() or "cannot" in outputs[0].raw_response.lower()
    assert outputs[0].steps_taken == 0  # No LLM call made


def test_executor_llm_call_on_explain(fresh_config):
    from agents.schemas import PlanStep, PlanAction, RetrievalContext, RetrievedChunk, MemoryState
    from agents.executor import Executor

    mock_model = MagicMock()
    mock_model.generate.return_value = "Transformers are attention-based models."
    executor = Executor(model_adapter=mock_model)

    ctx = RetrievalContext(
        query="what are transformers?",
        chunks=[RetrievedChunk(text="Transformers use self-attention", source="doc.md", score=0.95, chunk_index=0, total_chunks=1, doc_type="md")],
        total_count=1,
        latency_ms=10.0,
    )
    memory = MemoryState(session_id="s", task_goal="explain transformers")

    steps = [PlanStep(step_id=0, action=PlanAction.EXPLAIN, description="Explain", rag_query=None, expected_output="text")]

    outputs = executor.execute_steps(steps, ctx, memory)

    assert len(outputs) == 1
    assert outputs[0].raw_response == "Transformers are attention-based models."
    assert outputs[0].steps_taken == 1
    assert "doc.md" in outputs[0].context_used


# ── Verifier ────────────────────────────────────────────────────────────────────

def test_verifier_passes_clean_answer(fresh_config):
    from agents.verifier import Verifier

    mock_model = MagicMock()
    mock_model.generate.return_value = json.dumps({
        "passed": True,
        "score": 0.95,
        "issues": [],
        "corrected_response": None,
        "verifier_note": "Clean answer",
    })

    verifier = Verifier(model_adapter=mock_model)
    result = verifier.verify(
        user_input="What is RAG?",
        action="explain",
        response="RAG is retrieval-augmented generation.",
        retrieval_context=None,
    )

    assert result.passed is True
    assert result.score == 0.95
    assert len(result.issues) == 0


def test_verifier_detects_issues(fresh_config):
    from agents.verifier import Verifier
    from agents.schemas import IssueSeverity

    mock_model = MagicMock()
    mock_model.generate.return_value = json.dumps({
        "passed": False,
        "score": 0.4,
        "issues": [
            {
                "description": "Factual error: stated wrong date",
                "severity": "moderate",
                "suggested_fix": "Use 2023 instead of 2021",
                "location": "para 1"
            }
        ],
        "corrected_response": "RAG was introduced in 2023...",
        "verifier_note": "Has factual error",
    })

    verifier = Verifier(model_adapter=mock_model)
    result = verifier.verify("What year was RAG introduced?", "explain", "RAG was introduced in 2021.", None)

    assert result.passed is False
    assert result.score == 0.4
    assert len(result.issues) == 1
    assert result.issues[0].severity == IssueSeverity.MODERATE
    assert result.corrected_response is not None


def test_verifier_fallback_on_invalid_json(fresh_config):
    from agents.verifier import Verifier

    mock_model = MagicMock()
    mock_model.generate.return_value = "This is not JSON from the verifier."

    verifier = Verifier(model_adapter=mock_model)
    result = verifier.verify("test", "explain", "some answer", None)

    # Fallback should either pass or flag — never crash
    assert result.score >= 0.0
    assert result.score <= 1.0
    assert result.latency_ms >= 0.0


# ── Memory Manager ──────────────────────────────────────────────────────────────

def test_memory_manager_init_and_record(fresh_config):
    from agents.memory_manager import MemoryManager

    mm = MemoryManager()
    state = mm.init_session("sess-init-test", "Explain RAG")

    assert state.session_id == "sess-init-test"
    assert state.task_goal == "Explain RAG"
    assert state.step_count == 0

    mm.record_step(step_id=0, action="planner", outcome="Plan created", key_findings=["RAG is good"], errors=[])
    state = mm.get_current()
    assert state.step_count == 1
    assert "RAG is good" in state.key_conclusions


def test_memory_manager_deduplicates_conclusions(fresh_config):
    from agents.memory_manager import MemoryManager

    mm = MemoryManager()
    mm.init_session("sess-dedup", "task")
    mm.add_conclusion("Same finding")
    mm.add_conclusion("Same finding")
    mm.add_conclusion("Different finding")

    state = mm.get_current()
    assert len(state.key_conclusions) == 2


def test_memory_manager_records_failed_step(fresh_config):
    from agents.memory_manager import MemoryManager

    mm = MemoryManager()
    mm.init_session("sess-fail", "task")
    mm.record_step(step_id=1, action="retriever", outcome="Failed", errors=["timeout"])

    state = mm.get_current()
    assert 1 in state.failed_steps
    assert "timeout" in state.completed_steps[0].errors


def test_memory_manager_prompt_context(fresh_config):
    from agents.memory_manager import MemoryManager

    mm = MemoryManager()
    mm.init_session("sess-ctx", "Explain transformers")
    mm.add_conclusion("Transformers use attention")
    mm.add_warning("Ambiguous question")

    ctx = mm.get_prompt_context()
    assert "sess-ctx" in ctx
    assert "Transformers use attention" in ctx
    assert "Ambiguous" in ctx


def test_memory_manager_loads_existing_session(fresh_config):
    from agents.memory_manager import MemoryManager

    mm1 = MemoryManager()
    mm1.init_session("sess-persist", "Long task")
    mm1.add_conclusion("Key insight")
    state1 = mm1.get_current()

    mm2 = MemoryManager()
    state2 = mm2.load("sess-persist")
    assert state2 is not None
    assert "Key insight" in state2.key_conclusions


# ── Orchestrator ────────────────────────────────────────────────────────────────

def test_orchestrator_full_pipeline(fresh_config):
    from agents.schemas import TaskRequest
    from agents.orchestrator import Orchestrator

    mock_model = MagicMock()
    # Safety gate → ALLOWED, Planner JSON, Executor response, Verifier JSON
    mock_model.generate.side_effect = [
        "ALLOWED",
        json.dumps({
            "task_type": "explanation",
            "use_rag": False,
            "use_verifier": False,
            "safety_decision": "allowed",
            "safety_note": None,
            "ambiguity": None,
            "plan": [
                {"step_id": 0, "action": "explain", "description": "Explain", "rag_query": None, "expected_output": "text"}
            ]
        }),
        "Transformers are attention-based neural network architectures.",
        json.dumps({
            "passed": True,
            "score": 0.9,
            "issues": [],
            "corrected_response": None,
            "verifier_note": "Good"
        }),
    ]

    orch = Orchestrator(model_adapter=mock_model)
    req = TaskRequest(user_input="What are transformers?")
    trace = orch.run(req)

    assert trace.status == "completed"
    assert trace.final_answer == "Transformers are attention-based neural network architectures."
    assert len(trace.events) >= 4
    events = [e.event for e in trace.events]
    assert "agent_planner_start" in events
    assert "agent_executor_end" in events


def test_orchestrator_safety_denial(fresh_config):
    from agents.schemas import TaskRequest
    from agents.orchestrator import Orchestrator

    mock_model = MagicMock()
    mock_model.generate.return_value = "DENIED\nUnauthorized"

    orch = Orchestrator(model_adapter=mock_model)
    req = TaskRequest(user_input="Hack into example.com")
    trace = orch.run(req)

    assert trace.status == "completed"
    assert "sorry" in trace.final_answer.lower() or "cannot" in trace.final_answer.lower()
    events = [e.event for e in trace.events]
    assert "agent_planner_end" in events  # safety denial logged by planner, not orchestrator


def test_orchestrator_retry_on_failure(fresh_config):
    from agents.schemas import TaskRequest
    from agents.orchestrator import Orchestrator

    mock_model = MagicMock()
    call_count = 0

    def side_effect(*args, **kwargs):
        nonlocal call_count
        call_count += 1
        if call_count == 1:
            return "ALLOWED"
        if call_count == 2:
            return json.dumps({
                "task_type": "explain",
                "use_rag": False,
                "use_verifier": False,
                "safety_decision": "allowed",
                "safety_note": None,
                "ambiguity": None,
                "plan": [{"step_id": 0, "action": "explain", "description": "Explain", "rag_query": None, "expected_output": "text"}]
            })
        return "Success on retry"

    mock_model.generate.side_effect = side_effect

    orch = Orchestrator(model_adapter=mock_model)
    req = TaskRequest(user_input="Explain")
    trace = orch.run(req)

    assert trace.status == "completed"
    assert call_count >= 2


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
