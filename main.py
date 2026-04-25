"""Application bootstrap: load config, init logger, verify directories, start services."""
from __future__ import annotations

import sys
import threading
from pathlib import Path

from config import load_config
from logger import init_logger

REQUIRED_DIRS = [
    "agents", "api", "data", "docs", "evaluation",
    "logs", "memory", "models", "mocks", "rag", "traces", "ui",
]


def check_directories(base: Path | None = None) -> list[Path]:
    """Ensure required directories exist, return any that were created."""
    base = base or Path.cwd()
    missing: list[Path] = []
    for name in REQUIRED_DIRS:
        dir_path = base / name
        if not dir_path.exists():
            dir_path.mkdir(parents=True, exist_ok=True)
            missing.append(dir_path)
    return missing


def start_api() -> int:
    """Launch the FastAPI server via uvicorn."""
    import uvicorn
    cfg = load_config()
    print(f"Starting API server at {cfg.api.host}:{cfg.api.port}")
    uvicorn.run(
        "api.app:app",
        host=cfg.api.host,
        port=cfg.api.port,
        reload=False,
        log_level="info",
    )
    return 0


def start_ui() -> int:
    """Launch the Gradio UI (API runs on port 7860, UI on 7861)."""
    import time
    import uvicorn

    # Start API in background thread on a different port
    def _run_api():
        uvicorn.run("api.app:app", host="127.0.0.1", port=8001, log_level="warning")

    api_thread = threading.Thread(target=_run_api, daemon=True)
    api_thread.start()
    time.sleep(2)  # let API start

    from ui.app import build_ui
    demo = build_ui()
    print("Starting UI at http://localhost:7860")
    demo.launch(server_name="0.0.0.0", server_port=7860, share=False)
    return 0


def run_evaluation() -> int:
    """Run the evaluation suite in mock mode and save reports."""
    from config import get_config
    from evaluation.experiments import run_experiment

    cfg = get_config()
    print(f"Running evaluation: {cfg.experiment.name}")
    result = run_experiment(
        modes=["mock"],
        experiment_name=cfg.experiment.name,
        output_dir=cfg.evaluation.output_dir,
    )
    for mode, run in result.runs.items():
        first_metric = run.metrics.metrics[0].value if (run.metrics and run.metrics.metrics) else "N/A"
        print(f"  {mode}: {run.success_count}/{run.total_cases} successful — {first_metric}")
    return 0


COMMANDS = {
    "start-api": start_api,
    "start-ui": start_ui,
    "eval": run_evaluation,
    "bootstrap": None,  # default
}


def main() -> int:
    """Bootstrap the application, optionally run a named command."""
    cmd = sys.argv[1] if len(sys.argv) > 1 else None

    try:
        config = load_config()
        logger = init_logger()
        logger.info("Configuration loaded", extra={"step": "bootstrap"})

        missing = check_directories()
        if missing:
            logger.warning(f"Created missing directories: {[p.name for p in missing]}")

        logger.info("Application bootstrap complete", extra={"step": "startup"})

        if cmd and cmd in COMMANDS:
            fn = COMMANDS[cmd]
            if fn is None:
                return 0
            return fn()

        return 0

    except Exception as exc:
        print(f"FATAL during bootstrap: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
