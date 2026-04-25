"""Structured JSON logging with experiment-aware fields."""
from __future__ import annotations

import json
import logging
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from config import get_config


class JSONFormatter(logging.Formatter):
    """Formats log records as JSON with consistent fields."""

    def __init__(self, experiment_name: str = "unknown") -> None:
        super().__init__()
        self.experiment_name = experiment_name

    def format(self, record: logging.LogRecord) -> str:
        payload: dict[str, Any] = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "level": record.levelname,
            "event": record.name,
            "module": record.module,
            "message": record.getMessage(),
            "experiment_name": self.experiment_name,
        }
        if record.exc_info:
            payload["exception"] = self.formatException(record.exc_info)
        return json.dumps(payload, ensure_ascii=False)


def init_logger(log_dir: str | Path = None) -> logging.Logger:
    """Create and configure the application logger."""
    log_dir_path = Path(__file__).parent / "logs" if log_dir is None else Path(log_dir)
    log_dir_path.mkdir(parents=True, exist_ok=True)
    log_dir_path.mkdir(parents=True, exist_ok=True)

    config = get_config()
    experiment_name = config.experiment.name

    logger = logging.getLogger("app")
    logger.setLevel(logging.DEBUG)
    logger.handlers.clear()

    # Console handler
    console = logging.StreamHandler(sys.stdout)
    console.setLevel(logging.INFO)
    console.setFormatter(JSONFormatter(experiment_name))
    logger.addHandler(console)

    # File handler
    log_file = log_dir_path / f"{experiment_name}.log"
    file_handler = logging.FileHandler(log_file, encoding="utf-8")
    file_handler.setLevel(logging.DEBUG)
    file_handler.setFormatter(JSONFormatter(experiment_name))
    logger.addHandler(file_handler)

    return logger
