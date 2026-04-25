# Agent Architecture

## Why an agent layer

The RAG system (Stage 3) can retrieve relevant context and answer questions, but it has no way to decide *what* to do with a request — it just passes it to the model. The agent layer adds three capabilities RAG alone lacks:

1. **Task classification and planning** — the same question can require comparison, instruction, or analysis; the Planner picks the right mode.

2. **Verification** — RAG answers are only as good as their retrieved context; the Verifier checks the output for factual errors before returning it.

3. **Stateful sessions** — for multi-turn interactions, the MemoryManager keeps a running summary so each turn builds on previous conclusions rather than starting from scratch.

## Design decisions

### Modular agents over a single monolithic agent

Each agent has exactly one responsibility and is a separate file. This makes unit testing precise (test Planner logic without involving Executor), allows agents to be swapped or disabled independently, and makes the pipeline trace readable — you can see which step caused a problem.

### Structured JSON plans over free-text instructions

The Planner returns a typed `PlannerOutput` with a `list[PlanStep]`. This means the Orchestrator can inspect which action each step represents, decide whether to run the Verifier, and log with structured fields. Free-text plans would require additional parsing and would be harder to validate.

### Safety gate as the first filter

The Planner runs a safety gate *before* generating the plan, not after. If a request is denied, no LLM call for planning or execution happens at all — the model never sees the full prompt. This is a stronger guarantee than post-hoc content filtering.

### Memory state is intentionally small

`MemoryState` holds conclusions, not full transcripts. Full conversation history belongs in `logs/` or an external storage system. Keeping memory small means it can be safely injected into every prompt without context-window pressure.

### Graceful degradation

If the RAG index doesn't exist (not built yet), the Orchestrator logs a warning and continues without context. If the Verifier fails, the raw Executor output is used. This means the pipeline can still produce an answer even when subsystems are unavailable.

## Data flow

```
User input
    ↓
TaskRequest (schemas.py)
    ↓
Planner.plan()
  - Safety gate → SafetyDecision
  - LLM → PlannerOutput (task_type, plan[], use_rag, use_verifier)
    ↓
[only if use_rag=True]
Retriever → RetrievalContext
    ↓
Executor.execute_steps()
  - RETRIEVE steps → skipped (context already loaded)
  - REFUSE step → returns SAFE_REFUSAL immediately
  - other steps → LLM call → ExecutorOutput[]
    ↓
[only if use_verifier=True]
Verifier.verify()
  - LLM → VerificationResult (passed, score, issues, corrected_response)
    ↓
MemoryManager
  - record_step() per completed step
  - add_conclusion() / add_warning()
  - persist to memory/agent_sessions/<session_id>.json
    ↓
PipelineTrace
  - final_answer (raw or corrected)
  - all events with latency_ms
  - memory_state snapshot
```

## Error handling

| Failure | Handling |
|--------|----------|
| Safety gate error | DENY by default — fail closed |
| Planner JSON parse fails | Fallback to single-step explanation plan |
| RAG index missing | Log warning, continue without context |
| Executor LLM call fails | Retry up to `retry_limit` times with backoff |
| Verifier fails | Use raw Executor output, log warning |
| Memory disk write fails | Log error, keep in-memory state |

## Extension points

- **Swap the Planner prompt** — change `prompts.py` without touching `planner.py`
- **Add a new agent** — e.g., `agents/search_agent.py`, wire it into `orchestrator.py`
- **Change the retriever** — the RAG integration is isolated in `_run_rag()`
- **Add streaming** — Executor could yield tokens; PipelineTrace can carry partial results
