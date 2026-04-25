# AgentFlow

[![Tests](https://github.com/Limo228-cpu/AgentFlow/workflows/Tests/badge.svg)](https://github.com/Limo228-cpu/AgentFlow/actions)
[![Python 3.12+](https://img.shields.io/badge/python-3.12+-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

**Multi-agent RAG system with autonomous planning, safety controls, and reproducible evaluation.**

AgentFlow is a production-grade AI agent framework built as a university admission project. It demonstrates how to design, test, and evaluate a complete multi-agent pipeline from scratch.

---

## What it does

A user sends a natural language request. AgentFlow:

1. **Checks safety** — classifies the request as ALLOWED / WARNED / DENIED before any processing
2. **Plans** — breaks the task into typed steps (REASON, RETRIEVE, SUMMARIZE, REFUSE)
3. **Retrieves context** — semantic search over a FAISS vector store (RAG)
4. **Executes** — runs each step with LLM calls and accumulated context
5. **Verifies** — scores the output and optionally corrects it
6. **Remembers** — persists session state across runs

All of this works in **mock mode** — no LLM or internet required.

---

## Architecture

```
User Request
    ↓
┌─────────────┐
│ Safety Gate │ → ALLOWED / WARNED / DENIED
└──────┬──────┘
       ↓
┌─────────┐
│ Planner │ → step-by-step JSON plan
└────┬────┘
     ↓
┌───────────┐
│ Retriever │ → FAISS semantic search (optional)
└─────┬─────┘
      ↓
┌──────────┐
│ Executor │ → executes each plan step
└────┬─────┘
     ↓
┌──────────┐
│ Verifier │ → scores output, corrects if needed
└────┬─────┘
     ↓
┌──────────────┐
│ Memory Store │ → persists session state to disk
└──────────────┘
```

---

## Quick Start

### Requirements

- Python 3.12+
- (Optional) [Ollama](https://ollama.ai/) for live LLM mode

### Install

```bash
git clone https://github.com/Limo228-cpu/AgentFlow.git
cd AgentFlow
pip install -r requirements.txt
```

### Run tests (no LLM needed)

```bash
python3 -m pytest test_bugfixes.py agents/test_agents.py -v
# 30 passed in ~0.3s
```

### Run in mock mode

```bash
python main.py        # bootstrap
python main.py eval   # run evaluation suite
```

### Run with Ollama

```bash
ollama serve
ollama pull llama3

# In config.yaml:
# runtime.mode: "live"

python main.py start-api   # REST API on :8082
python main.py start-ui    # Gradio UI on :7860
```

---

## Project Structure

```
AgentFlow/
├── agents/          — Planner, Executor, Verifier, MemoryManager, Orchestrator
├── api/             — FastAPI REST endpoints
├── evaluation/      — Metrics, benchmarks, reproducible experiments
├── models/          — LLM adapter (Ollama + mock)
├── mocks/           — Mock implementations for CI/CD
├── rag/             — Chunking, embedding, FAISS retrieval
├── ui/              — Gradio web interface
├── docs/            — Architecture and design docs
├── config.yaml      — Single source of configuration
├── main.py          — Entry point
└── requirements.txt
```

---

## Key Design Decisions

### Safety-first
The safety gate runs **before** any planning or LLM calls. DENIED requests never reach the Executor. The Verifier also refuses to approve unsafe outputs.

### Mock mode for testability
Every agent has a mock implementation. All 30 tests run without any external dependencies — no Ollama, no internet, no API keys. This enables proper CI/CD.

### Reproducibility
Experiments use a fixed seed (`config.yaml`). Evaluation artifacts (metrics, reports, CSV) are saved to `evaluation/artifacts/` for comparison across runs.

### Graceful degradation
If RAG retrieval fails, the pipeline continues without context. If the Verifier crashes, the raw Executor output is used. No single component failure kills the pipeline.

---

## Testing

```bash
# All tests
python3 -m pytest -v

# With coverage
python3 -m pytest --cov=. --cov-report=html
```

30 tests across schemas, planner, executor, verifier, memory, and orchestrator. Includes regression tests for 3 specific bugs found and fixed during development (see `test_bugfixes.py`).

---

## Evaluation

```bash
python main.py eval
```

Outputs to `evaluation/artifacts/`:
- Markdown summary
- JSON metrics
- CSV data

Tracked metrics: success rate, latency (p50/p95), RAG usage rate, safety gate decisions.

---

## Configuration

```yaml
experiment:
  name: "agentflow-v1"
  seed: 42

model:
  name: "llama3"
  temperature: 0.7
  max_tokens: 512

rag:
  enabled: true
  top_k: 3
  chunk_size: 300

agents:
  safety_mode: true
  max_steps: 5
  retry_limit: 2

runtime:
  mode: "mock"   # mock | live | replay
```

---

## Documentation

- [Architecture Overview](docs/architecture.md)
- [Agent Design](docs/agent_architecture.md)
- [RAG Pipeline](docs/rag_design.md)
- [Safety Policy](docs/safety_policy.md)
- [Pipeline Tracing](docs/pipeline_trace.md)

---

## License

MIT — see [LICENSE](LICENSE).
