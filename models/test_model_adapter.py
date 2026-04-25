"""Smoke tests for ModelAdapter."""
from __future__ import annotations

import json
import logging
import os
import sys
import tempfile
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

sys.path.insert(0, str(Path(__file__).parent.parent))
from models.model_adapter import (
    InvalidResponseError,
    ModelAdapter,
    ModelNotAvailableError,
    ModelTimeoutError,
    get_adapter,
)


# ── Fixtures ─────────────────────────────────────────────────────────────────

@pytest.fixture(autouse=True)
def reset_singleton():
    """Reset the singleton between tests so state doesn't leak."""
    ModelAdapter._instance = None
    yield
    ModelAdapter._instance = None


@pytest.fixture
def mock_config(tmp_path):
    """Write a minimal valid config and load it."""
    cfg = tmp_path / "config.yaml"
    cfg.write_text(
        "experiment:\n  name: test-exp\n  seed: 0\n"
        "mode: test\n"
        "model:\n  name: llama3\n  temperature: 0.5\n  max_tokens: 128\n",
        encoding="utf-8",
    )
    os.environ["CONFIG_PATH"] = str(cfg)
    from config import _config_instance
    _config_instance = None  # force reload
    yield cfg
    if "CONFIG_PATH" in os.environ:
        del os.environ["CONFIG_PATH"]
    from config import _config_instance as ci
    ci = None


# ── Test 1: Singleton enforcement ────────────────────────────────────────────

def test_singleton_returns_same_instance(mock_config):
    """Calling ModelAdapter() twice returns the exact same object."""
    a = ModelAdapter()
    b = ModelAdapter()
    assert a is b


# ── Test 2: Config binding ────────────────────────────────────────────────────

def test_adapter_reads_config_temperature(mock_config):
    adapter = ModelAdapter()
    assert adapter.temperature == 0.5


def test_adapter_reads_config_max_tokens(mock_config):
    adapter = ModelAdapter()
    assert adapter.max_tokens == 128


# ── Test 3: ModelNotAvailableError on bad status ─────────────────────────────

def test_not_available_on_http_error(mock_config):
    with patch("models.model_adapter.requests.post") as mock_post:
        mock_response = MagicMock()
        mock_response.ok = False
        mock_response.status_code = 503
        mock_response.text = "Service Unavailable"
        mock_post.return_value = mock_response

        adapter = ModelAdapter()
        with pytest.raises(ModelNotAvailableError) as exc_info:
            adapter.chat([{"role": "user", "content": "hello"}])
        assert "503" in str(exc_info.value)


# ── Test 4: ModelTimeoutError ────────────────────────────────────────────────

def test_timeout_error(mock_config):
    from requests.exceptions import Timeout
    with patch("models.model_adapter.requests.post") as mock_post:
        mock_post.side_effect = Timeout("timed out")

        adapter = ModelAdapter()
        with pytest.raises(ModelTimeoutError) as exc_info:
            adapter.chat([{"role": "user", "content": "hello"}])
        assert "timed out" in str(exc_info.value)


# ── Test 5: InvalidResponseError on malformed JSON ───────────────────────────

def test_invalid_response_on_non_json(mock_config):
    with patch("models.model_adapter.requests.post") as mock_post:
        mock_response = MagicMock()
        mock_response.ok = True
        mock_response.json.side_effect = json.JSONDecodeError("bad", "", 0)
        mock_post.return_value = mock_response

        adapter = ModelAdapter()
        with pytest.raises(InvalidResponseError):
            adapter.chat([{"role": "user", "content": "hello"}])


# ── Test 6: InvalidResponseError on missing choices ─────────────────────────

def test_invalid_response_on_missing_choices(mock_config):
    with patch("models.model_adapter.requests.post") as mock_post:
        mock_response = MagicMock()
        mock_response.ok = True
        mock_response.json.return_value = {"id": "chatcmpl-1"}  # no choices
        mock_post.return_value = mock_response

        adapter = ModelAdapter()
        with pytest.raises(InvalidResponseError):
            adapter.chat([{"role": "user", "content": "hello"}])


# ── Test 7: generate() maps to chat() ───────────────────────────────────────

def test_generate_maps_to_chat(mock_config):
    with patch("models.model_adapter.requests.post") as mock_post:
        mock_response = MagicMock()
        mock_response.ok = True
        mock_response.json.return_value = {
            "choices": [{"message": {"content": "Hi!"}}]
        }
        mock_post.return_value = mock_response

        adapter = ModelAdapter()
        result = adapter.generate(system="You are helpful.", user="Say hi")
        assert result == "Hi!"
        call_body = mock_post.call_args.kwargs["json"]
        assert len(call_body["messages"]) == 2
        assert call_body["messages"][0]["role"] == "system"
        assert call_body["messages"][1]["role"] == "user"


# ── Test 8: generate() without system message ────────────────────────────────

def test_generate_without_system(mock_config):
    with patch("models.model_adapter.requests.post") as mock_post:
        mock_response = MagicMock()
        mock_response.ok = True
        mock_response.json.return_value = {
            "choices": [{"message": {"content": "42"}}]
        }
        mock_post.return_value = mock_response

        adapter = ModelAdapter()
        result = adapter.generate(system="", user="What is 6 * 7?")
        assert result == "42"
        call_body = mock_post.call_args.kwargs["json"]
        assert len(call_body["messages"]) == 1
        assert call_body["messages"][0]["role"] == "user"


# ── Test 9: get_adapter() returns singleton ─────────────────────────────────

def test_get_adapter_returns_singleton(mock_config):
    a = get_adapter()
    b = get_adapter()
    assert a is b


# ── Live test (run manually when Ollama is running) ──────────────────────────

def _live_test():
    """
    Manual live test — run this only when Ollama is running:
        python -m pytest models/test_model_adapter.py -k live

    Requires Ollama with a model pulled, e.g.:
        ollama pull llama3
    """
    import logging
    logging.basicConfig(level=logging.INFO)

    adapter = ModelAdapter(base_url="http://localhost:11434/v1")
    response = adapter.generate(
        system="You are a helpful assistant.",
        user="What is the capital of France?",
    )
    print("\n[LIVE] Model response:", response)
    assert len(response) > 0, "Empty response from model"


if __name__ == "__main__":
    pytest.main([__file__, "-v", "-k", "not live"])
