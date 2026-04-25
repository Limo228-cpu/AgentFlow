"""Configuration management with Pydantic validation and dot-access."""
from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import yaml
from pydantic import BaseModel, Field, field_validator
from pydantic_settings import BaseSettings


class ExperimentConfig(BaseModel):
    """Experiment-level configuration."""
    name: str = Field(default="ml-agent-default", description="Experiment name")
    seed: int = Field(default=42, ge=0, le=2**31 - 1, description="Random seed")


class ModelConfig(BaseModel):
    """LLM model configuration."""
    name: str = Field(default="llama3", description="Model name or endpoint identifier")
    temperature: float = Field(default=0.7, ge=0.0, le=2.0, description="Sampling temperature")
    max_tokens: int = Field(default=512, ge=1, le=8192, description="Maximum tokens to generate")


class RAGConfig(BaseModel):
    """RAG pipeline configuration."""
    enabled: bool = Field(default=True, description="Enable RAG retrieval")
    top_k: int = Field(default=3, ge=1, le=20, description="Number of chunks to retrieve")
    chunk_size: int = Field(default=300, ge=50, le=1000, description="Target chunk size in words")
    overlap: int = Field(default=50, ge=0, le=200, description="Overlap between chunks in words")
    index_dir: str = Field(default="data/index", description="Path to persisted FAISS index")


class AgentsConfig(BaseModel):
    """Agent layer configuration."""
    enabled: bool = Field(default=True)
    planner_enabled: bool = Field(default=True)
    executor_enabled: bool = Field(default=True)
    verifier_enabled: bool = Field(default=True)
    memory_enabled: bool = Field(default=True)
    max_steps: int = Field(default=5, ge=1, le=20)
    retry_limit: int = Field(default=2, ge=0, le=5)
    safety_mode: bool = Field(default=True)


class ApiConfig(BaseModel):
    """API server configuration."""
    enabled: bool = Field(default=True)
    host: str = Field(default="127.0.0.1")
    port: int = Field(default=8000, ge=1024, le=65535)


class UIConfig(BaseModel):
    """UI configuration."""
    enabled: bool = Field(default=True)
    theme: str = Field(default="default")


class EvaluationConfig(BaseModel):
    """Evaluation pipeline configuration."""
    enabled: bool = Field(default=True)
    output_dir: str = Field(default="evaluation/artifacts")
    modes: list[str] = Field(default_factory=lambda: ["baseline", "rag", "agentic", "mock", "replay"])


class RuntimeConfig(BaseModel):
    """Runtime mode configuration."""
    mode: str = Field(default="mock", description="live | mock | replay")
    allow_mock: bool = Field(default=True)
    allow_replay: bool = Field(default=True)


class Config(BaseModel):
    """Root configuration with dot-access support."""
    experiment: ExperimentConfig = Field(default_factory=ExperimentConfig)
    model: ModelConfig = Field(default_factory=ModelConfig)
    rag: RAGConfig = Field(default_factory=RAGConfig)
    agents: AgentsConfig = Field(default_factory=AgentsConfig)
    api: ApiConfig = Field(default_factory=ApiConfig)
    ui: UIConfig = Field(default_factory=UIConfig)
    evaluation: EvaluationConfig = Field(default_factory=EvaluationConfig)
    runtime: RuntimeConfig = Field(default_factory=RuntimeConfig)
    mode: str = Field(default="dev")

    @field_validator("mode")
    @classmethod
    def validate_mode(cls, v: str) -> str:
        allowed = {"dev", "test", "prod"}
        if v not in allowed:
            raise ValueError(f"mode must be one of {allowed}, got '{v}'")
        return v

    # dot-access delegation
    def __getattr__(self, name: str) -> Any:
        try:
            return super().__getattr__(name)
        except AttributeError:
            return getattr(self.experiment, name)


_config_instance: Config | None = None


def load_config(config_path: str | Path | None = None) -> Config:
    """Load and validate configuration from YAML file."""
    if config_path is None:
        config_path = os.environ.get("CONFIG_PATH", "config.yaml")
    
    # Override from environment variables if set
    env_overrides = {}
    if os.environ.get("APP_MODE"):
        env_overrides["mode"] = os.environ["APP_MODE"]
    if os.environ.get("RUNTIME_MODE"):
        if "runtime" not in env_overrides:
            env_overrides["runtime"] = {}
        env_overrides["runtime"]["mode"] = os.environ["RUNTIME_MODE"]

    path = Path(config_path)
    if not path.exists():
        raise FileNotFoundError(f"Configuration file not found: {path.resolve()}")

    with open(path, encoding="utf-8") as f:
        raw = yaml.safe_load(f) or {}
    
    # Apply environment overrides
    raw.update(env_overrides)

    global _config_instance
    _config_instance = Config.model_validate(raw)
    return _config_instance


def get_config() -> Config:
    """Return the cached config instance, loading from default path if needed."""
    global _config_instance
    if _config_instance is None:
        return load_config()
    return _config_instance
