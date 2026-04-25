# Pipeline Trace

## What is a PipelineTrace

`PipelineTrace` is the complete execution record for one pipeline run. It captures every input, output, decision, and timing — making the pipeline auditable, debuggable, and comparable.

## Schema

```python
PipelineTrace(
    session_id: str,                  # Unique per user session
    experiment_name: str,             # From config.experiment.name
    task_request: TaskRequest,        # Original user input + metadata
    planner_output: PlannerOutput,    # Plan + safety decision
    retrieval_context: RetrievalContext,  # RAG results (or None)
    executor_outputs: [ExecutorOutput],   # One per non-RETRIEVE step
    verification_result: VerificationResult,  # (or None)
    final_answer: str,                # What the user received
    memory_state: MemoryState,         # Session memory snapshot
    events: [PipelineEvent],          # All logged events
    status: str,                      # "running" | "completed" | "failed"
    total_latency_ms: float,
)
```

## Example trace (simplified)

```json
{
  "session_id": "20260423-001234",
  "experiment_name": "ml-agent-default",
  "task_request": {
    "user_input": "What is the difference between FAISS and BM25?",
    "session_id": "20260423-001234",
    "user_role": "student",
    "require_verification": false
  },
  "planner_output": {
    "task_type": "comparison",
    "use_rag": true,
    "use_verifier": true,
    "safety_decision": "allowed",
    "plan": [
      {"step_id": 0, "action": "retrieve", "rag_query": "FAISS vs BM25 comparison"},
      {"step_id": 1, "action": "analyze", "description": "Compare retrieved texts"},
      {"step_id": 2, "action": "output", "description": "Formatted answer"}
    ]
  },
  "retrieval_context": {
    "query": "What is the difference between FAISS and BM25?",
    "total_count": 3,
    "latency_ms": 1842.3,
    "chunks": [
      {"source": "docs/rag_design.md", "score": 0.97, "text": "..."},
      {"source": "docs/rag_design.md", "score": 0.91, "text": "..."}
    ]
  },
  "executor_outputs": [
    {
      "step_id": 1,
      "raw_response": "FAISS uses dense vector search...",
      "context_used": ["docs/rag_design.md"],
      "steps_taken": 1,
      "latency_ms": 2103.5
    },
    {
      "step_id": 2,
      "raw_response": "## FAISS vs BM25\n\n**FAISS**...\n\n**BM25**...",
      "context_used": ["docs/rag_design.md"],
      "steps_taken": 1,
      "latency_ms": 1876.0
    }
  ],
  "verification_result": {
    "passed": true,
    "score": 0.88,
    "issues": [
      {"description": "Could mention hybrid approach", "severity": "minor"}
    ],
    "corrected_response": null
  },
  "final_answer": "## FAISS vs BM25\n\n**FAISS**...",
  "memory_state": {
    "session_id": "20260423-001234",
    "task_goal": "What is the difference between FAISS and BM25?",
    "key_conclusions": ["FAISS is dense vector search, BM25 is sparse keyword search"],
    "warnings": []
  },
  "events": [
    {"event": "agent_planner_end", "latency_ms": 320.1, "step_id": null},
    {"event": "rag_context_loaded", "latency_ms": 1842.3, "step_id": null},
    {"event": "agent_executor_end", "latency_ms": 3979.5, "step_id": null},
    {"event": "agent_verifier_end", "latency_ms": 1204.8, "step_id": null},
    {"event": "pipeline_completed", "latency_ms": 7346.7, "step_id": null}
  ],
  "status": "completed",
  "total_latency_ms": 7346.7
}
```

## How traces are used

**Debugging** — when a response is wrong, the trace shows exactly which step produced it and what context was available.

**Evaluation** — traces with verification results let you compute aggregate quality scores across sessions. A failed verification (`passed=false`) or low score flags the response for review.

**Experiment comparison** — Stage 3's `run_comparison_experiment()` produces one trace per mode (baseline / k=3 / k=5). Comparing `retrieval_context.total_count`, `verification_result.score`, and `total_latency_ms` across modes quantifies the RAG improvement.

**Audit log** — every pipeline run produces a complete, signed record of what was asked and what was answered. This is essential for compliance in any system handling sensitive content.

**Persistence** — traces can be serialized to JSON and stored in `logs/` or a database for later analysis. The Orchestrator appends events during execution, so a trace can be read before the pipeline is complete (streaming-friendly).

## Logging each event

During execution, the Orchestrator calls `_emit()` for every significant event:

```python
self._emit(trace, "agent_planner_end", "INFO",
           f"Planner completed: {task_type}, {len(plan)} steps",
           latency_ms=320.1)
```

Each `PipelineEvent` is added to `trace.events` and also forwarded to the app logger, so events appear both in `logs/<experiment_name>.log` and in the trace itself.

## Metrics for evaluation

From a `PipelineTrace`, you can derive:

| Metric | How to compute |
|--------|---------------|
| End-to-end latency | `trace.total_latency_ms` |
| RAG contribution | `trace.retrieval_context.latency_ms / total_latency_ms` |
| Verification pass rate | `sum(1 for t in traces if t.verification_result.passed) / len(traces)` |
| Average quality score | `mean(t.verification_result.score for t in traces if t.verification_result)` |
| Memory persistence errors | `sum(1 for e in trace.events if e.event == "memory_persist_error")` |
| Safety denial rate | `sum(1 for t in traces if t.planner_output.safety_decision.value == "denied") / len(traces)` |
