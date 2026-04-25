# Stage 4 — Agent Layer

## What was built

Six files in `agents/`:

| File | Role |
|------|------|
| `schemas.py` | All data structures (TaskRequest, PlannerOutput, ExecutorOutput, VerificationResult, MemoryState, PipelineTrace) |
| `prompts.py` | Typed prompt templates for Planner, Executor, Verifier, and the safety gate |
| `planner.py` | Safety gate → task classification → structured JSON plan |
| `executor.py` | Executes plan steps one-by-one using RAG context |
| `verifier.py` | JSON-based response verification with score and corrected version |
| `memory_manager.py` | Compact session state with disk persistence |
| `orchestrator.py` | Pipeline glue: all agents + retry + trace |

## Pipeline flow

```
TaskRequest
     ↓
Planner (safety gate + plan)
     ↓
[RAG] → RetrievalContext
     ↓
Executor (steps → LLM calls)
     ↓
Verifier (if enabled)
     ↓
MemoryManager (update state)
     ↓
PipelineTrace (final_answer + events)
```

## Configuration

`config.yaml` now has a full `agents` section:
```yaml
agents:
  enabled: true
  planner_enabled: true
  executor_enabled: true
  verifier_enabled: true
  memory_enabled: true
  max_steps: 5
  retry_limit: 2
  safety_mode: true
```

## Safety

The planner runs a **safety gate** before any planning:
- Prompts the model with a one-word classification: ALLOWED / WARNED / DENIED
- DENIED requests get a REFUSE step injected — the pipeline stops before Executor
- WARNED requests proceed with a note in the plan
- The safety gate also runs inside the Verifier: it never approves unsafe instructions

## Logging events

| Event | When |
|-------|------|
| `agent_planner_start` | Planner begins |
| `agent_planner_safety_denied` | Safety gate denies |
| `agent_planner_end` | Planner completes |
| `rag_context_loaded` | RAG returns chunks |
| `rag_context_empty` | RAG found nothing |
| `agent_executor_start` | Executor begins |
| `agent_executor_step` | Each step completes |
| `agent_executor_end` | Executor finishes all steps |
| `agent_verifier_start` | Verifier begins |
| `agent_verifier_end` | Verifier completes |
| `agent_verifier_fail` | Verifier crashed |
| `memory_updated` | Memory written |
| `memory_persist_error` | Disk write failed |
| `pipeline_completed` | Full pipeline succeeded |
| `pipeline_failed` | Unhandled exception |

## Tests

24 tests in `agents/test_agents.py`:

- **Schemas** (7 tests): serialization, validation, context rendering, scoring
- **Planner** (3 tests): safety denial, structured plan, JSON parse fallback
- **Executor** (3 tests): skips RETRIEVE steps, REFUSE returns safe text, LLM call
- **Verifier** (3 tests): clean pass, issue detection, fallback on bad JSON
- **Memory Manager** (5 tests): init, record, deduplication, failed steps, prompt context, disk reload
- **Orchestrator** (3 tests): full pipeline, safety denial, retry on failure

## Connection to Stages 1–3

- **Config** (`config.py` + `config.yaml`) provides all parameters — nothing hardcoded
- **Logger** (`logger.py`) receives all pipeline events as structured JSON
- **ModelAdapter** (`models/model_adapter.py`) is the single LLM interface used by all agents
- **RAG** (`rag/`) is invoked by the Orchestrator only when `use_rag=True` in the plan

## Bugfixes v0.2 (2026-04-23)

Three correctness bugs were found during review and fixed before demonstration:

### A. Safety gate — false DENIED on template words
**Problem:** `"authorization" in sp_lower` fired on system prompts containing the template phrase `"authorization checker"`, blocking legitimate educational queries.
**Fix:** `MockModelAdapter` now splits the system prompt on whitespace and checks for `"authorization"` as a standalone token OR in the exact two-word phrase `"authorization checker"`. Word-boundary regex (`\b`) is used in `_safety_decision()` for all deny-patterns.
**Test coverage:** `test_safety_gate_allows_legitimate_task`, `test_safety_gate_authorization_as_template_word_ok`, `test_safety_gate_blocks_obvious_malicious` in `test_bugfixes.py`.

### B. step_id — duplicate or wrong ids from model
**Problem:** `Planner._build_output()` read `step_id` directly from the JSON dict returned by the model. A model that assigned `id=0` to every step broke pipeline trace ordering.
**Fix:** `_build_output()` now uses `idx` (position in the plan list) as `step_id`, ignoring the model-supplied value. Sequential 0-based numbering is guaranteed.
**Test coverage:** `test_planner_step_ids_are_unique`, `test_planner_step_ids_match_index_order` in `test_bugfixes.py`.

### C. Logging — TypeError from LogRecord reserved fields in extra=
**Problem:** `PipelineEvent.to_log_dict()` included fields like `message`, `level`, `module` — all of which are reserved `LogRecord` attributes. Passing them via `logger.info(..., extra=d)` raised `TypeError: 'message' is an invalid keyword argument for LogRecord`.
**Fix:** `Orchestrator._emit()` defines `_RESERVED = frozenset([...])` with all LogRecord field names and filters them out before calling the logger. The extra dict now contains only safe custom keys.
**Test coverage:** `test_orchestrator_emits_log_without_reserved_field_conflict` in `test_bugfixes.py`.

## Next steps (Stages 5+)

- **API layer** (`api/`) — FastAPI endpoints wrapping `Orchestrator.run()`
- **UI layer** (`ui/`) — web interface or CLI for interactive sessions
- **Evaluation layer** (`evaluation/`) — automated BLEU/ROUGE/Faithfulness scoring
- **Memory summarization** — compress old session state to stay within context windows
- **Streaming** — return tokens as they arrive instead of waiting for full generation
