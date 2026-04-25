# AgentFlow

[![Tests](https://github.com/YOUR_USERNAME/AgentFlow/workflows/Tests/badge.svg)](https://github.com/YOUR_USERNAME/AgentFlow/actions)
[![Python 3.12+](https://img.shields.io/badge/python-3.12+-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![Code style: ruff](https://img.shields.io/badge/code%20style-ruff-000000.svg)](https://github.com/astral-sh/ruff)

**Multi-agent RAG system with autonomous planning, safety controls, and reproducible evaluation.**

AgentFlow is an educational framework demonstrating how to build production-grade AI agents with:
- 🤖 **Multi-agent architecture** — Planner, Executor, Verifier working in concert
- 🔍 **RAG pipeline** — FAISS-backed retrieval with semantic search
- 🛡️ **Safety gate** — Three-tier filtering (ALLOWED/WARNED/DENIED)
- 💾 **Persistent memory** — Session state survives across runs
- 📊 **Evaluation framework** — Metrics, benchmarks, reproducible experiments
- 🎭 **Mock mode** — Full functionality without LLM dependency

Perfect for university projects, research, and learning how to build robust AI systems.

---

## 🚀 Quick Start

### Prerequisites

- Python 3.12+
- (Optional) Ollama for live LLM mode

### Installation

```bash
# Clone the repository
git clone https://github.com/YOUR_USERNAME/AgentFlow.git
cd AgentFlow

# Install dependencies
pip install -r requirements.txt

# Run tests (no Ollama needed)
python3 -m pytest test_bugfixes.py agents/test_agents.py -v
```

### Run in Mock Mode (No LLM Required)

```bash
# Start the application
python main.py

# Or run evaluation
python main.py eval
```

### Run with Ollama (Live Mode)

```bash
# Start Ollama
ollama serve
ollama pull llama3

# Update config.yaml
# Change: runtime.mode: "live"

# Start API server
python main.py start-api

# Or start web UI
python main.py start-ui
```

---

## 📖 Documentation

- [Architecture Overview](docs/architecture.md) — System design and principles
- [Agent Architecture](docs/agent_architecture.md) — Multi-agent design patterns
- [RAG Design](docs/rag_design.md) — Retrieval pipeline details
- [Safety Policy](docs/safety_policy.md) — Threat model and security
- [Pipeline Trace](docs/pipeline_trace.md) — Observability and debugging

---

## 🏗️ Architecture

```
User Request
    ↓
┌─────────────┐
│ Safety Gate │ → ALLOWED / WARNED / DENIED
└──────┬──────┘
       ↓
┌─────────┐
│ Planner │ → Generates step-by-step plan
└────┬────┘
     ↓
┌───────────┐
│ Retriever │ → Fetches relevant context (if RAG enabled)
└─────┬─────┘
      ↓
┌──────────┐
│ Executor │ → Executes plan steps
└────┬─────┘
     ↓
┌──────────┐
│ Verifier │ → Validates output (if enabled)
└────┬─────┘
     ↓
┌──────────────┐
│ Memory Store │ → Persists session state
└──────────────┘
```

---

## ✨ Features

### Multi-Agent Pipeline

- **Planner** — Analyzes requests, classifies intent, generates execution plans
- **Executor** — Follows plans step-by-step with context awareness
- **Verifier** — Validates outputs for correctness and safety
- **Memory Manager** — Maintains session continuity

### RAG (Retrieval-Augmented Generation)

- FAISS vector store for semantic search
- Configurable chunking with overlap
- Embedding cache for performance
- Top-k retrieval with relevance scoring

### Safety & Security

- Pre-execution safety gate
- Input validation with Pydantic
- No `eval()`, `exec()`, or `pickle`
- YAML safe loading
- Comprehensive error handling

### Observability

- Structured JSON logging
- Full pipeline traces
- Event tracking
- Latency metrics

### Testing & Evaluation

- 30 unit tests (100% pass rate)
- Mock mode for CI/CD
- Evaluation framework with metrics
- Reproducible experiments

---

## 📊 Project Structure

```
AgentFlow/
├── agents/          — Agent implementations (Planner, Executor, Verifier)
├── api/             — FastAPI REST endpoints
├── evaluation/      — Metrics, benchmarks, evaluation pipelines
├── models/          — LLM adapter (Ollama-compatible)
├── mocks/           — Mock implementations for testing
├── rag/             — RAG pipeline (chunking, embedding, retrieval)
├── ui/              — Gradio web interface
├── config.yaml      — Single source of configuration
├── main.py          — Application entry point
└── requirements.txt — Python dependencies
```

---

## 🧪 Testing

```bash
# Run all tests
python3 -m pytest -v

# Run specific test suite
python3 -m pytest test_bugfixes.py -v

# Run with coverage
python3 -m pytest --cov=. --cov-report=html
```

All tests run in mock mode — no external dependencies required.

---

## 🔧 Configuration

Edit `config.yaml` to customize:

```yaml
experiment:
  name: "my-experiment"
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
  mode: "mock"  # live | mock | replay
```

---

## 📈 Evaluation

Run the evaluation suite:

```bash
python main.py eval
```

Generates reports in `evaluation/artifacts/`:
- Markdown summary
- JSON metrics
- CSV data

Metrics include:
- Success rate
- Latency statistics
- RAG usage
- Safety gate decisions

---

## 🎓 Educational Use

This project is designed for:

- **University projects** — Demonstrates production-grade AI engineering
- **Research** — Reproducible experiments with full traceability
- **Learning** — Clean architecture, comprehensive documentation
- **Portfolio** — Shows understanding of AI safety, testing, and design

### What Makes This Project Stand Out

1. **Complete pipeline** — Not just a demo, but a working system
2. **Safety-first** — Security considerations built in from the start
3. **Testable** — Mock mode enables CI/CD without LLM dependency
4. **Documented** — Every design decision explained
5. **Reproducible** — Deterministic behavior with seed control

---

## 🤝 Contributing

Contributions welcome! See [CONTRIBUTING.md](CONTRIBUTING.md) for guidelines.

---

## 🔒 Security

See [SECURITY.md](SECURITY.md) for security policy and vulnerability reporting.

---

## 📝 License

MIT License - see [LICENSE](LICENSE) for details.

---

## 🙏 Acknowledgments

Built with:
- [Ollama](https://ollama.ai/) — Local LLM runtime
- [FAISS](https://github.com/facebookresearch/faiss) — Vector similarity search
- [FastAPI](https://fastapi.tiangolo.com/) — Modern web framework
- [Gradio](https://gradio.app/) — ML web interfaces
- [Pydantic](https://pydantic.dev/) — Data validation

---

## 📬 Contact

- GitHub Issues: [Report bugs or request features](https://github.com/YOUR_USERNAME/AgentFlow/issues)
- Discussions: [Ask questions or share ideas](https://github.com/YOUR_USERNAME/AgentFlow/discussions)

---

**Made with ❤️ for the AI community**
