"""
Memory Manager — compact, serializable session state.
"""
from __future__ import annotations

import json
import logging
from datetime import datetime, timezone
from pathlib import Path

from agents.schemas import MemoryState, MemoryStep

logger = logging.getLogger("app")

# ── Low-level JSON store ──────────────────────────────────────────────────────

MEMORY_DIR = Path(__file__).parent.parent / "memory" / "agent_sessions"
MEMORY_DIR.mkdir(parents=True, exist_ok=True)


def _session_path(session_id: str) -> Path:
    return MEMORY_DIR / f"{session_id}.json"


# ── MemoryManager ─────────────────────────────────────────────────────────────

class MemoryManager:
    """
    Manages session memory throughout a pipeline run.

    Responsibilities:
      - Create new MemoryState for a session or load an existing one.
      - Record step outcomes, conclusions, warnings, and errors.
      - Provide a compact prompt-context string for injection into LLM prompts.
      - Persist state to disk after each significant update.
      - Prune old sessions beyond a configurable cutoff.

    Design notes:
      MemoryState is intentionally small — it holds conclusions, not full
      conversation history. This keeps it safe to inject into prompts without
      context-window pressure. Full transcripts belong in logs/, not here.
    """

    def __init__(self, max_sessions: int = 100, prune_older_than_days: int = 7) -> None:
        self._max_sessions = max_sessions
        self._prune_days = prune_older_than_days
        self._current: MemoryState | None = None
        self._dirty = False

    # ── lifecycle ──────────────────────────────────────────────────────────────

    def init_session(self, session_id: str, task_goal: str) -> MemoryState:
        """Start a new session or resume an existing one."""
        existing = self.load(session_id)
        if existing is not None:
            self._current = existing
            logger.info(
                f"Resumed existing session: {session_id}",
                extra={"event": "memory_resumed", "session_id": session_id},
            )
            return existing

        state = MemoryState(
            session_id=session_id,
            task_goal=task_goal,
            completed_steps=[],
            key_conclusions=[],
            warnings=[],
            failed_steps=[],
            step_count=0,
        )
        self._current = state
        self._dirty = True
        self._persist()
        logger.info(
            f"New memory session: {session_id}",
            extra={"event": "memory_new", "session_id": session_id, "task": task_goal},
        )
        return state

    def load(self, session_id: str) -> MemoryState | None:
        """Load a session from disk, or None if not found."""
        path = _session_path(session_id)
        if not path.exists():
            return None
        try:
            with open(path, encoding="utf-8") as f:
                data = json.load(f)
            return MemoryState.model_validate(data)
        except (json.JSONDecodeError, ValueError) as exc:
            logger.warning(f"Failed to load session {session_id}: {exc}")
            return None

    def get_current(self) -> MemoryState | None:
        """Return the current active session state."""
        return self._current

    # ── mutation ────────────────────────────────────────────────────────────────

    def record_step(
        self,
        step_id: int,
        action: str,
        outcome: str,
        key_findings: list[str] | None = None,
        errors: list[str] | None = None,
    ) -> None:
        """
        Record the outcome of a pipeline step.

        Call this after each significant step so the memory accumulates
        a running summary of the session.
        """
        if self._current is None:
            logger.warning("record_step called with no active session")
            return

        step = MemoryStep(
            step_id=step_id,
            action=action,
            outcome=outcome,
            key_findings=key_findings or [],
            errors=errors or [],
        )
        self._current.add_step(step)

        if errors:
            self._current.failed_steps.append(step_id)

        for finding in (key_findings or []):
            self._current.add_conclusion(finding)

        self._dirty = True
        self._persist()

        logger.debug(
            f"Memory step recorded: {action}",
            extra={
                "event": "memory_updated",
                "session_id": self._current.session_id,
                "step_id": step_id,
                "action": action,
                "outcomes": key_findings or [],
                "errors": errors or [],
            },
        )

    def add_warning(self, text: str) -> None:
        """Add a non-blocking warning to the session."""
        if self._current is None:
            return
        self._current.add_warning(text)
        self._dirty = True
        self._persist()

    def add_conclusion(self, text: str) -> None:
        """Record a key conclusion or finding."""
        if self._current is None:
            return
        self._current.add_conclusion(text)
        self._dirty = True
        self._persist()

    def get_prompt_context(self) -> str:
        """
        Return a compact string suitable for injection into an LLM prompt.
        This is the primary way the Orchestrator shares session state.
        """
        if self._current is None:
            return "(no session)"
        return self._current.to_prompt_context()

    def clear_session(self) -> None:
        """Drop the in-memory state without deleting the persisted file."""
        self._current = None
        self._dirty = False

    # ── persistence ────────────────────────────────────────────────────────────

    def _persist(self) -> None:
        """Write current state to disk."""
        if self._current is None or not self._dirty:
            return
        path = _session_path(self._current.session_id)
        try:
            with open(path, "w", encoding="utf-8") as f:
                json.dump(self._current.model_dump(mode="json"), f, ensure_ascii=False, indent=2)
            self._dirty = False
        except (OSError, IOError) as exc:
            logger.error(
                f"Failed to persist memory session: {exc}",
                extra={"event": "memory_persist_error", "session_id": self._current.session_id},
            )

    def prune_old(self) -> int:
        """
        Remove session files older than self._prune_days.
        Returns the number of files deleted.
        """
        if not MEMORY_DIR.exists():
            return 0

        cutoff = datetime.now(timezone.utc).timestamp() - self._prune_days * 86400
        removed = 0

        for path in MEMORY_DIR.iterdir():
            if path.suffix != ".json":
                continue
            if path.stat().st_mtime < cutoff:
                try:
                    path.unlink()
                    removed += 1
                except OSError:
                    pass

        if removed:
            logger.info(
                f"Pruned {removed} old session files",
                extra={"event": "memory_prune", "removed": removed},
            )
        return removed
