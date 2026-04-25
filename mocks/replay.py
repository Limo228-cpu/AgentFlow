"""Replay module — loads and serves previously saved PipelineTraces."""
from __future__ import annotations

import json
import logging
from pathlib import Path

from agents.schemas import PipelineTrace

logger = logging.getLogger("app")

DEFAULT_TRACES_DIR = Path(__file__).parent.parent / "traces"


def list_available_traces(traces_dir: Path | str = DEFAULT_TRACES_DIR) -> list[str]:
    """Return sorted list of available trace IDs (filenames without .json)."""
    dir_path = Path(traces_dir)
    if not dir_path.exists():
        return []
    return sorted(
        f.stem for f in dir_path.iterdir()
        if f.suffix == ".json"
    )


def load_trace(trace_id: str, traces_dir: Path | str = DEFAULT_TRACES_DIR) -> PipelineTrace:
    """
    Load a PipelineTrace from disk.

    Args:
        trace_id: The trace ID (filename without .json)
        traces_dir: Directory containing trace JSON files

    Returns:
        PipelineTrace object

    Raises:
        FileNotFoundError: if the trace doesn't exist
        ValueError: if the JSON can't be parsed
    """
    dir_path = Path(traces_dir)
    path = dir_path / f"{trace_id}.json"

    if not path.exists():
        raise FileNotFoundError(f"Trace '{trace_id}' not found in {dir_path}")

    with open(path, encoding="utf-8") as f:
        data = json.load(f)

    try:
        # Use model_validate to re-construct Pydantic models
        return PipelineTrace.model_validate(data)
    except Exception as exc:
        raise ValueError(f"Failed to parse trace '{trace_id}': {exc}") from exc


def save_trace(trace: PipelineTrace, traces_dir: Path | str = DEFAULT_TRACES_DIR) -> Path:
    """
    Save a PipelineTrace to disk.

    Returns the path where it was saved.
    """
    dir_path = Path(traces_dir)
    dir_path.mkdir(parents=True, exist_ok=True)
    path = dir_path / f"{trace.session_id}.json"

    with open(path, "w", encoding="utf-8") as f:
        json.dump(trace.model_dump(mode="json"), f, ensure_ascii=False, indent=2)

    logger.info(
        f"Trace saved: {path}",
        extra={
            "event": "replay_trace_saved",
            "trace_id": trace.session_id,
            "status": trace.status,
            "latency_ms": trace.total_latency_ms,
        },
    )
    return path


class ReplayOrchestrator:
    """
    A drop-in Orchestrator replacement that serves pre-saved traces.

    Instead of running the pipeline, it loads a saved trace and returns it.
    Useful for:
      - Demoing the UI without a live model
      - Evaluation in replay mode
      - Reproducing past runs for debugging
    """

    def __init__(self, traces_dir: Path | str = DEFAULT_TRACES_DIR) -> None:
        self._traces_dir = Path(traces_dir)

    def run(self, task_request) -> PipelineTrace:
        """
        Load and return a saved trace by session ID.

        The task_request's session_id is used as the trace ID.
        """
        trace = load_trace(task_request.session_id, self._traces_dir)

        # Optionally override the user_input (trace.task_request is a dict after loading)
        from agents.schemas import TaskRequest
        if task_request.user_input:
            tip = trace.task_request
            if isinstance(tip, dict):
                tip["user_input"] = task_request.user_input
            elif hasattr(tip, "user_input"):
                object.__setattr__(tip, "user_input", task_request.user_input)

        logger.info(
            "Replay trace loaded",
            extra={
                "event": "replay_trace_loaded",
                "trace_id": trace.session_id,
                "status": trace.status,
            },
        )
        return trace
