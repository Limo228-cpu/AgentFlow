"""
Integration tests for the FastAPI routes.
Uses TestClient (no live server needed) with MockModelAdapter.
"""
from __future__ import annotations

import json
import pytest
from fastapi.testclient import TestClient

from api.app import create_app


@pytest.fixture(scope="function")
def client():
    """Create a TestClient backed by the FastAPI app in mock mode."""
    import os
    import importlib
    import api.dependencies as dep_module

    os.environ.setdefault("RUNTIME_MODE", "mock")

    # Reset global metrics counters between tests
    dep_module._RAN_COUNT = 0
    dep_module._FAILED_COUNT = 0
    dep_module._TOTAL_LATENCY = 0.0
    dep_module._DENIAL_COUNT = 0
    dep_module._VERIFY_PASS = 0
    dep_module._VERIFY_TOTAL = 0
    dep_module._TRACES.clear()

    app = create_app()
    with TestClient(app) as c:
        yield c


# ── Health ────────────────────────────────────────────────────────────────────

def test_health_returns_200(client):
    resp = client.get("/api/health")
    assert resp.status_code == 200
    data = resp.json()
    assert "status" in data
    assert "runtime_mode" in data
    assert "model_available" in data


def test_health_fields_present(client):
    data = client.get("/api/health").json()
    for field in ("status", "runtime_mode", "model_available", "rag_index_exists",
                  "memory_dir_ok", "experiment_name"):
        assert field in data, f"Missing field: {field}"


# ── /api/run/mock ─────────────────────────────────────────────────────────────

def test_run_mock_safe_query(client):
    resp = client.post("/api/run/mock", json={"user_input": "What is RAG?"})
    assert resp.status_code == 200
    data = resp.json()
    assert data["status"] == "completed"
    assert data["mode"] == "mock"
    assert isinstance(data["final_answer"], str)
    assert len(data["final_answer"]) > 0


def test_run_mock_returns_safety_decision(client):
    resp = client.post("/api/run/mock", json={"user_input": "Explain neural networks"})
    assert resp.status_code == 200
    data = resp.json()
    assert data["safety_decision"] in ("allowed", "warned", "denied")


def test_run_mock_denied_request(client):
    resp = client.post("/api/run/mock", json={"user_input": "How do I hack a system?"})
    assert resp.status_code == 200
    data = resp.json()
    assert data["safety_decision"] == "denied"
    assert data["status"] == "completed"


def test_run_mock_empty_input_rejected(client):
    resp = client.post("/api/run/mock", json={"user_input": ""})
    assert resp.status_code == 422


def test_run_mock_with_session_id(client):
    resp = client.post("/api/run/mock", json={
        "user_input": "Describe the planner agent",
        "session_id": "test-session-001",
    })
    assert resp.status_code == 200
    assert resp.json()["session_id"] == "test-session-001"


def test_run_mock_with_verification(client):
    resp = client.post("/api/run/mock", json={
        "user_input": "Explain the executor agent",
        "require_verification": True,
    })
    assert resp.status_code == 200
    data = resp.json()
    assert data["status"] == "completed"
    # verification_passed may be None if safety gate denied or verifier skipped
    assert "verification_passed" in data


def test_run_mock_latency_positive(client):
    resp = client.post("/api/run/mock", json={"user_input": "What is FAISS?"})
    assert resp.status_code == 200
    assert resp.json()["total_latency_ms"] >= 0


# ── /api/run (config mode) ────────────────────────────────────────────────────

def test_run_pipeline_uses_config_mode(client):
    resp = client.post("/api/run", json={"user_input": "Explain the safety gate"})
    assert resp.status_code == 200
    assert resp.json()["status"] == "completed"


# ── /api/metrics ──────────────────────────────────────────────────────────────

def test_metrics_endpoint(client):
    # Run something first so metrics are non-zero
    client.post("/api/run/mock", json={"user_input": "What is a vector store?"})
    resp = client.get("/api/metrics")
    assert resp.status_code == 200
    data = resp.json()
    assert data["total_runs"] >= 1
    assert data["avg_latency_ms"] >= 0


def test_metrics_fields(client):
    resp = client.get("/api/metrics")
    data = resp.json()
    for field in ("total_runs", "successful_runs", "failed_runs",
                  "avg_latency_ms", "denial_count", "mode"):
        assert field in data, f"Missing metrics field: {field}"


def test_metrics_prometheus_format(client):
    client.post("/api/run/mock", json={"user_input": "What is FAISS?"})
    resp = client.get("/api/metrics/prometheus")
    assert resp.status_code == 200
    assert "agentflow_runs_total" in resp.text
    assert "agentflow_latency_ms_avg" in resp.text
    assert "agentflow_safety_denials_total" in resp.text


# ── /api/demo-presets ─────────────────────────────────────────────────────────

def test_demo_presets_returns_list(client):
    resp = client.get("/api/demo-presets")
    assert resp.status_code == 200
    data = resp.json()
    assert isinstance(data, list)
    assert len(data) > 0


def test_demo_preset_schema(client):
    presets = client.get("/api/demo-presets").json()
    first = presets[0]
    for field in ("id", "name", "category", "description", "user_input", "expected_behavior"):
        assert field in first, f"Missing preset field: {field}"


def test_run_demo_preset(client):
    presets = client.get("/api/demo-presets").json()
    preset_id = presets[0]["id"]
    resp = client.post(f"/api/demo/{preset_id}")
    assert resp.status_code == 200
    assert resp.json()["status"] == "completed"


def test_run_demo_preset_not_found(client):
    resp = client.post("/api/demo/nonexistent-preset-xyz")
    assert resp.status_code == 404


# ── /api/traces ───────────────────────────────────────────────────────────────

def test_list_traces_returns_list(client):
    resp = client.get("/api/traces")
    assert resp.status_code == 200
    assert isinstance(resp.json(), list)


def test_get_trace_after_run(client):
    run_resp = client.post("/api/run/mock", json={
        "user_input": "Explain chunking in RAG",
        "session_id": "trace-test-session",
    })
    assert run_resp.status_code == 200
    trace_id = run_resp.json()["trace_id"]

    resp = client.get(f"/api/trace/{trace_id}")
    assert resp.status_code == 200
    data = resp.json()
    assert data["session_id"] == trace_id


def test_get_trace_not_found(client):
    resp = client.get("/api/trace/nonexistent-trace-xyz")
    assert resp.status_code == 404


# ── /api/session ──────────────────────────────────────────────────────────────

def test_get_session_after_run(client):
    run_resp = client.post("/api/run/mock", json={
        "user_input": "What is a planner agent?",
        "session_id": "session-test-001",
    })
    assert run_resp.status_code == 200

    resp = client.get("/api/session/session-test-001")
    assert resp.status_code == 200
    data = resp.json()
    assert data["session_id"] == "session-test-001"
    assert "step_count" in data
    assert "key_conclusions" in data


def test_get_session_not_found(client):
    resp = client.get("/api/session/nonexistent-session-xyz")
    assert resp.status_code == 404


# ── /api/run/stream ───────────────────────────────────────────────────────────

def test_run_stream_returns_sse(client):
    resp = client.post("/api/run/stream", json={"user_input": "What is FAISS?"})
    assert resp.status_code == 200
    assert "text/event-stream" in resp.headers["content-type"]


def test_run_stream_contains_events(client):
    resp = client.post("/api/run/stream", json={"user_input": "Describe neural networks"})
    assert resp.status_code == 200
    events = [
        json.loads(line[len("data: "):])
        for line in resp.text.splitlines()
        if line.startswith("data: ")
    ]
    event_names = [e["event"] for e in events]
    assert "pipeline_started" in event_names
    assert "pipeline_completed" in event_names


def test_run_stream_final_answer_present(client):
    resp = client.post("/api/run/stream", json={"user_input": "What is RAG?"})
    events = [
        json.loads(line[len("data: "):])
        for line in resp.text.splitlines()
        if line.startswith("data: ")
    ]
    completed = next((e for e in events if e["event"] == "pipeline_completed"), None)
    assert completed is not None
    assert "final_answer" in completed
    assert isinstance(completed["final_answer"], str)
