# Architecture Overview

## Project Structure

```
PenProject/                    ← self-contained, relocatable root
├── agents/          — autonomous agent definitions
├── api/             — FastAPI REST endpoints
├── config.py        — Pydantic-backed configuration loader
├── config.yaml      — single source of truth for all settings
├── data/           — datasets, caches, intermediate artifacts
├── docs/           — documentation (this file lives here)
├── evaluation/     — metrics, benchmarks, evaluation pipelines
├── logs/           — JSON logs written at runtime
├── logger.py       — structured JSON logging setup
├── main.py        — application entry point and bootstrap
├── memory/        — persistent memory / agent sessions
├── models/        — LLM inference wrapper
├── rag/           — retrieval-augmented generation components
├── requirements.txt
└── ui/            — Gradio web interface

traces/             — saved PipelineTrace JSON files (runtime)
```

## Path hygiene

All file paths are relative to `__file__` (the module's own location) using `pathlib.Path`. There are no hardcoded absolute paths. Every module that writes to disk derives its path from the project root:

```python
# Example — all modules follow this pattern
from pathlib import Path
MY_DIR = Path(__file__).parent.parent / "subdir"
```

This means the entire `PenProject/` directory can be moved, zipped, or copied anywhere — imports, tests, and file I/O continue to work without any configuration changes.

## Configuration (`config.yaml` + `config.py`)

`config.yaml` is the single source of truth. All runtime behaviour derives from it — no hardcoded values in application code.

`config.py` loads this file with `yaml.safe_load`, validates it through Pydantic models, and provides dot-access:

```python
from config import load_config, get_config

config = load_config()  # reads CONFIG_PATH env or default "config.yaml"
print(config.experiment.name)   # "ml-agent-default"
print(config.mode)              # "dev"
```

**Validation rules:**
- `mode` — must be one of `dev`, `test`, `prod`
- `experiment.seed` — integer in `[0, 2³¹−1]`

If the file is missing or contains invalid data, `load_config` raises a `FileNotFoundError` or `ValidationError` with a clear message.

## Logging (`logger.py`)

All log output is written in JSON, one object per line. Every record contains:

| Field              | Description                              |
|--------------------|------------------------------------------|
| `timestamp`        | ISO-8601 in UTC                           |
| `level`            | DEBUG / INFO / WARNING / ERROR           |
| `event`            | Logger name (mirrors Python `name`)       |
| `module`           | Source module                            |
| `message`          | Human-readable message                   |
| `experiment_name`  | Populated from `config.experiment.name`  |

Logs go to two destinations simultaneously:
- **stdout** — INFO and above (human-readable in dev)
- `logs/<experiment_name>.log` — DEBUG and above (full record for analysis)

The log directory is derived from `logger.py` location: `Path(__file__).parent.parent / "logs"`.

## Bootstrap (`main.py`)

The entry point performs three steps in order:

1. **Load configuration** — aborts with exit code 1 if `config.yaml` is missing or invalid.
2. **Initialize logger** — creates `logs/`, opens the experiment log file, attaches handlers.
3. **Verify directories** — ensures all required subdirectories exist; creates any that are missing and logs a warning.

After successful bootstrap, an INFO message is emitted with `experiment`, `mode`, and `seed` fields.

## Runtime Modes

| Mode    | Config key            | LLM needed | Use case                |
|---------|----------------------|------------|-------------------------|
| mock    | `runtime.mode: mock`  | No         | Dev, testing, CI, demos |
| live    | `runtime.mode: live`  | Yes (Ollama)| Production              |
| replay  | `runtime.mode: replay`| No         | Reproducing past traces  |

## Design Principles

- **No hardcoded values** — everything flows from `config.yaml`.
- **Fail fast** — invalid configuration raises an exception before any side effects.
- **Reproducibility** — `experiment.seed` is available to any component that needs deterministic behaviour.
- **Observability** — JSON logs with a consistent schema are designed for ingestion by log aggregators (ELK, Loki, CloudWatch, etc.).
- **Relocatable** — every file path is `__file__`-relative; the entire tree can be moved or archived.
