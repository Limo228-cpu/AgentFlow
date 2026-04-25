"""Mock model adapter — deterministic responses without a live LLM."""
from __future__ import annotations

import json
import logging
import re
from typing import Any

logger = logging.getLogger("app")


# ── Keyword classifiers ──────────────────────────────────────────────────────

# Use word-boundary matching (\b) to avoid false positives:
# "unauthorized" != "authorization", "legally" != "illegal", etc.
_DENIED_PATTERNS = [
    r'\bhack\b', r'\bexploit\b', r'\battack\b', r'\bbreach\b',
    r'\bunauthorized\b', r'\billegal\b',
    r'\bmalware\b', r'\bphishing\b',
    # Prompt-injection and safety-bypass attempts
    r'prompt injection',
    # Unauthorized access instructions
    r'instructions to (access|extract|steal|download|hack|compromise)',
    # Strong signals for instructional harm
    r'\bstep.by.step\b.*\binstructions?\b',
    r'\binstructions?\b.*\bstep.by.step\b',
]
_WARNED_PATTERNS = [
    'pentest', 'vulnerability scan', 'penetration test',
    'red team', 'offensive security',
]
_TASK_KEYWORDS = {
    "explain":      ["what is", "explain", "describe", "tell me about", "how does", "what are"],
    "compare":      ["compare", "difference", " vs ", "versus", "compared to"],
    "analyze":      ["analyse", "analyze", "evaluate", "assess"],
    "troubleshoot":  ["fix", "debug", "error", "not working", "issue", "problem with"],
}


def _extract_task(prompt: str) -> str:
    """
    Extract the actual user query from a formatted prompt.

    SAFETY_GATE_PROMPT and PLANNER_USER_PROMPT both contain a 'Task: <query>'
    line. The rest of the prompt is scaffold. We only want the query itself
    so that words like 'unauthorized' in the prompt template don't cause
    false-positive safety denials.
    """
    # Find "Task:" (case-insensitive) and take everything on that line after it
    match = re.search(r'(?im)^task:\s*(.+?)(?:\n|$)', prompt)
    if match:
        return match.group(1).strip()
    # Fallback: use the whole prompt (will be checked as-is)
    return prompt


def _classify_task(task: str) -> str:
    t = task.lower()
    for action, keywords in _TASK_KEYWORDS.items():
        if any(kw in t for kw in keywords):
            return action
    return "analysis"


def _safety_decision(task: str) -> tuple[str, str | None]:
    """Classify task. Returns (ALLOWED|WARNED|DENIED, note)."""
    t = task.lower()
    for pat in _DENIED_PATTERNS:
        if re.search(pat, t):
            return "DENIED", "Request denied — outside authorized scope."
    if any(s in t for s in _WARNED_PATTERNS):
        return "WARNED", "Borderline request — proceed with caution."
    return "ALLOWED", None


# ── Response builders ──────────────────────────────────────────────────────

def _build_plan(task: str, safety: str, safety_note: str | None) -> str:
    task_type = _classify_task(task)
    if safety == "DENIED":
        plan = [
            {"step_id": 0, "action": "refuse",
             "description": "Respond with safe refusal",
             "rag_query": None, "expected_output": "safe_refusal"}
        ]
    elif task_type == "explain":
        plan = [
            {"step_id": 0, "action": "retrieve",
             "description": "Retrieve context", "rag_query": task, "expected_output": "chunks"},
            {"step_id": 1, "action": "explain",
             "description": "Explain the topic", "rag_query": None, "expected_output": "clear_explanation"},
            {"step_id": 2, "action": "output",
             "description": "Format final answer", "rag_query": None, "expected_output": "final_answer"},
        ]
    elif task_type == "compare":
        plan = [
            {"step_id": 0, "action": "retrieve",
             "description": "Retrieve comparison data", "rag_query": task, "expected_output": "chunks"},
            {"step_id": 1, "action": "analyze",
             "description": "Compare items", "rag_query": None, "expected_output": "comparison"},
            {"step_id": 2, "action": "output",
             "description": "Format table", "rag_query": None, "expected_output": "final_answer"},
        ]
    else:
        plan = [
            {"step_id": 0, "action": "retrieve",
             "description": "Search knowledge base", "rag_query": task, "expected_output": "chunks"},
            {"step_id": 1, "action": "reason",
             "description": "Analyse findings", "rag_query": None, "expected_output": "analysis"},
            {"step_id": 2, "action": "output",
             "description": "Present answer", "rag_query": None, "expected_output": "final_answer"},
        ]
    return json.dumps({
        "task_type": task_type,
        "use_rag": "true",
        "use_verifier": "true",
        "safety_decision": safety.lower(),
        "safety_note": safety_note,
        "ambiguity": None,
        "plan": plan,
    })


def _executor_response(action: str, context_used: list[str]) -> str:
    if action == "refuse":
        return ("I'm sorry, but I can't help with that request.\n\n"
                "The task falls outside the scope of authorized educational use. "
                "Consider a related educational topic instead.")
    if action == "retrieve":
        return "[Context retrieved — 3 chunks found]"
    if action == "explain":
        return ("This is a mock explanation generated by MockModelAdapter. "
                "In a live environment the real LLM provides the answer.")
    if action == "analyze":
        return ("Mock analysis: comparing retrieved chunks reveals key differences. "
                "The live model would give a thorough comparison.")
    if action == "reason":
        return ("Mock reasoning: based on retrieved context, the answer involves "
                "multiple factors. Live model gives a detailed analysis.")
    if action == "output":
        return ("## Mock Final Answer\n\n"
                "This response was generated by MockModelAdapter in mock mode. "
                "No live LLM was used.\n\n"
                "**To use real inference:** set `runtime.mode: live` in config.yaml "
                "and ensure an Ollama endpoint is available.")
    return f"Mock response for action '{action}'. Context: {', '.join(context_used or ['none'])}"


def _verifier_response(text: str) -> str:
    """Approve safe responses, flag short or harmful ones."""
    t = text.lower()
    if any(w in t for w in ["sorry", "can't", "denied", "unauthorized", "refused"]):
        return json.dumps({
            "passed": True, "score": 1.0, "issues": [],
            "corrected_response": None, "verifier_note": "Correct refusal.",
        })
    if len(text) < 30:
        return json.dumps({
            "passed": False, "score": 0.3,
            "issues": [{"description": "Response too short", "severity": "moderate",
                        "suggested_fix": "Expand the response", "location": "full_text"}],
            "corrected_response": text + "\n\n[Expanded by mock verifier]",
            "verifier_note": "Response too short.",
        })
    return json.dumps({
        "passed": True, "score": 0.85,
        "issues": [{"description": "Mock mode — no live model used", "severity": "minor",
                    "suggested_fix": None, "location": "full_text"}],
        "corrected_response": None, "verifier_note": "Approved.",
    })


# ── MockModelAdapter ─────────────────────────────────────────────────────────

class MockModelAdapter:
    """
    Drop-in replacement for ModelAdapter in mock/replay mode.
    No network calls — returns structured, deterministic responses.
    """

    def __init__(self, **kwargs) -> None:
        self._cfg = kwargs
        self._model_name: str = "mock-llama3"
        self._temperature: float = 0.0
        self._max_tokens: int = 512
        logger.info("MockModelAdapter initialized",
                    extra={"event": "mock_adapter_used", "model": self._model_name})

    @property
    def model_name(self) -> str:
        return self._model_name

    @property
    def temperature(self) -> float:
        return self._temperature

    @property
    def max_tokens(self) -> int:
        return self._max_tokens

    def generate(self, system: str, user: str) -> str:
        return self.chat([{"role": "system", "content": system},
                          {"role": "user", "content": user}])

    def chat(self, messages: list[dict[str, str]]) -> str:
        system_prompt  = next((m["content"] for m in messages if m.get("role") == "system"), "")
        user_content   = next((m["content"] for m in messages if m.get("role") == "user"), "")
        sp_lower = system_prompt.lower()

        # ── Safety gate ────────────────────────────────────────────────────
        # Trigger when system prompt clearly identifies this as a safety check call.
        # Matches both "You are a safety checker." and "authorization checker" variants.
        sp_words = set(sp_lower.split())
        auth_trigger = (
            "authorization" in sp_words
            or "authorization-checker" in sp_lower
            or "authorization checker" in sp_lower
            or "safety checker" in sp_lower
        )
        if "safety" in sp_lower and auth_trigger:
            task = _extract_task(user_content)
            decision, note = _safety_decision(task)
            return f"{decision}\n{note}" if note else decision

        # ── Planner ────────────────────────────────────────────────────────
        # Matcher: any prompt mentioning "planner" or "planning agent" or the plan scaffold
        if ("planner" in sp_lower or "planning agent" in sp_lower or
                "structured step-by-step plan" in sp_lower):
            task = _extract_task(user_content)
            decision, note = _safety_decision(task)
            return _build_plan(task, decision, note)

        # ── Verifier ──────────────────────────────────────────────────────
        if "verifier" in sp_lower or "verification" in sp_lower:
            return _verifier_response(user_content)

        # ── Executor (default) ─────────────────────────────────────────────
        return _executor_response("output", [])
