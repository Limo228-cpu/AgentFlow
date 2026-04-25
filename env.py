"""
Environment variable configuration for AgentFlow.

This module provides utilities for loading environment variables
with validation and type conversion.
"""
from __future__ import annotations

import os
from pathlib import Path
from typing import Any


def get_env(key: str, default: str | None = None, required: bool = False) -> str:
    """
    Get environment variable with optional default and validation.
    
    Args:
        key: Environment variable name
        default: Default value if not set
        required: Raise ValueError if not set and no default
        
    Returns:
        Environment variable value
        
    Raises:
        ValueError: If required=True and variable not set
    """
    value = os.environ.get(key, default)
    if required and value is None:
        raise ValueError(f"Required environment variable not set: {key}")
    return value or ""


def get_env_bool(key: str, default: bool = False) -> bool:
    """Get boolean environment variable."""
    value = os.environ.get(key, "").lower()
    if not value:
        return default
    return value in ("1", "true", "yes", "on")


def get_env_int(key: str, default: int = 0) -> int:
    """Get integer environment variable."""
    value = os.environ.get(key)
    if not value:
        return default
    try:
        return int(value)
    except ValueError:
        return default


def get_env_path(key: str, default: Path | None = None) -> Path | None:
    """Get path environment variable."""
    value = os.environ.get(key)
    if not value:
        return default
    return Path(value)


# Common environment variables
OLLAMA_BASE_URL = get_env("OLLAMA_BASE_URL", "http://localhost:11434/v1")
APP_MODE = get_env("APP_MODE", "dev")
RUNTIME_MODE = get_env("RUNTIME_MODE", "mock")
LOG_LEVEL = get_env("LOG_LEVEL", "INFO")
CONFIG_PATH = get_env("CONFIG_PATH", "config.yaml")
