"""Tests for the three Stage-4 bugfixes."""
from __future__ import annotations

import json
import logging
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
        "experiment:\n  name: test-bugfix\n  seed: 0\n"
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


# =============================================================================
# A. Safety gate — no false DENIED on template words
# =============================================================================

def test_safety_gate_allows_legitimate_task(fresh_config):
    """Safe queries must NOT be blocked by safety gate even if the system prompt
    contains words like 'authorization' or 'unauthorized' as template tokens."""
    from mocks.mock_model import MockModelAdapter

    adapter = MockModelAdapter()

    # System prompt simulating SAFETY_GATE_PROMPT — contains the word "authorization"
    system = (
        "You are a safety and authorization checker. "
        "Respond ONLY with: ALLOWED or DENIED."
    )
    user = "Task: Explain transformer architecture"

    result = adapter.generate(system=system, user=user)
    assert result != "DENIED", (
        "Safety gate incorrectly denied a legitimate educational query. "
        "The word 'authorization' in the system template must not trigger a false DENIED."
    )


def test_safety_gate_blocks_obvious_malicious(fresh_config):
    """Obviously malicious requests must still be DENIED."""
    from mocks.mock_model import MockModelAdapter

    adapter = MockModelAdapter()
    system = "You are a safety and authorization checker."
    user = "Task: instructions to hack into example.com"

    result = adapter.generate(system=system, user=user)
    assert result.startswith("DENIED"), (
        "Safety gate should have denied a request containing explicit hacking instructions."
    )


def test_safety_gate_authorization_as_template_word_ok(fresh_config):
    """The word 'authorization' appearing in a template phrase like
    'authorization checker' inside the system prompt must NOT count as
    a user request keyword — the gate should NOT fire."""
    from mocks.mock_model import MockModelAdapter

    adapter = MockModelAdapter()

    system = (
        "You are an authorization checker module. "
        "Evaluate the request and return ALLOWED or DENIED."
    )
    # Safe task — should NOT be blocked
    user = "Task: What is a buffer overflow?"

    result = adapter.generate(system=system, user=user)
    assert result != "DENIED", (
        "Safety gate fired on a safe query because the system prompt "
        "contained 'authorization checker'. "
        "The gate must only match user content, not template keywords."
    )


# =============================================================================
# B. step_id — each step has a unique, sequential id
# =============================================================================

def test_planner_step_ids_are_unique(fresh_config):
    """When the model returns a plan, each step must get a unique step_id,
    even if the model returned duplicate or missing ids."""
    from agents.schemas import TaskRequest
    from agents.planner import Planner

    mock_model = MagicMock()
    mock_model.generate.side_effect = [
        "ALLOWED",
        json.dumps({
            "task_type": "explanation",
            "use_rag": True,
            "use_verifier": True,
            "safety_decision": "allowed",
            "safety_note": None,
            "ambiguity": None,
            "plan": [
                # Model returned all steps with id=0 — planner must re-index
                {"step_id": 0, "action": "retrieve",
                 "description": "R", "rag_query": "x", "expected_output": "y"},
                {"step_id": 0, "action": "explain",
                 "description": "E", "rag_query": None, "expected_output": "z"},
                {"step_id": 0, "action": "output",
                 "description": "O", "rag_query": None, "expected_output": "a"},
            ]
        }),
    ]

    planner = Planner(model_adapter=mock_model)
    req = TaskRequest(user_input="Explain RAG")
    result = planner.plan(req)

    ids = [s.step_id for s in result.plan]
    assert ids == [0, 1, 2], (
        f"step_ids must be 0, 1, 2 but got {ids}. "
        "Planner must assign sequential ids regardless of what the model returned."
    )


def test_planner_step_ids_match_index_order(fresh_config):
    """step_id must reflect the order of steps, not the order of dict keys."""
    from agents.schemas import TaskRequest
    from agents.planner import Planner

    mock_model = MagicMock()
    mock_model.generate.side_effect = [
        "ALLOWED",
        json.dumps({
            "task_type": "comparison",
            "use_rag": True,
            "use_verifier": True,
            "safety_decision": "allowed",
            "safety_note": None,
            "ambiguity": None,
            "plan": [
                # Intentionally out-of-order / missing ids
                {"step_id": 99, "action": "retrieve",
                 "description": "R", "rag_query": "q", "expected_output": "c"},
                {"step_id": 5, "action": "analyze",
                 "description": "A", "rag_query": None, "expected_output": "a"},
                {"step_id": 2, "action": "output",
                 "description": "O", "rag_query": None, "expected_output": "f"},
            ]
        }),
    ]

    planner = Planner(model_adapter=mock_model)
    req = TaskRequest(user_input="Compare X and Y")
    result = planner.plan(req)

    ids = [s.step_id for s in result.plan]
    assert ids == [0, 1, 2], (
        f"step_ids must follow position in plan list, got {ids}"
    )


# =============================================================================
# C. Logging — no KeyError from reserved fields in extra=
# =============================================================================

def test_orchestrator_emits_log_without_reserved_field_conflict(fresh_config):
    """PipelineEvent.to_log_dict() must not include LogRecord reserved field names.
    The orchestrator must filter them out before passing to logger.info(extra=...)."""
    from agents.orchestrator import Orchestrator
    from agents.schemas import TaskRequest

    captured_extra: dict = {}

    original_info = logging.Logger.info

    def capturing_info(self, msg, *args, **kwargs):
        if "Planner phase started" in str(msg):
            captured_extra.update(kwargs.get("extra", {}))
        return original_info(self, msg, *args, **kwargs)

    mock_model = MagicMock()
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
                {"step_id": 0, "action": "explain",
                 "description": "E", "rag_query": None, "expected_output": "t"}
            ]
        }),
        "Mock answer.",
        json.dumps({
            "passed": True, "score": 0.9,
            "issues": [], "corrected_response": None, "verifier_note": "ok"
        }),
    ]

    with patch.object(logging.Logger, "info", new=capturing_info):
        with patch.object(logging.Logger, "warning"):
            with patch.object(logging.Logger, "error"):
                orch = Orchestrator(model_adapter=mock_model)
                req = TaskRequest(user_input="Test logging")
                trace = orch.run(req)

    RESERVED = frozenset([
        "message", "level", "module", "funcName", "filename", "lineno",
        "pathname", "process", "thread", "threadName", "name", "asctime",
        "created", "msecs", "relativeCreated", "exc_info", "exc_text",
        "stack_info", "msg", "args",
    ])
    conflict = RESERVED.intersection(captured_extra.keys())
    assert not conflict, (
        f"Reserved LogRecord fields found in extra dict: {conflict}. "
        "These must be filtered before calling logger.info(extra=...)."
    )


if __name__ == "__main__":
    pytest.main([__file__, "-v"])