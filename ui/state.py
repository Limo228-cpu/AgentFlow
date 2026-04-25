"""UI state module — shared state between Gradio components."""
from dataclasses import dataclass, field
from typing import Any


@dataclass
class UIConfig:
    """Static UI configuration derived from app config."""
    theme: str = "default"
    available_modes: list[str] = field(default_factory=lambda: ["live", "mock", "replay"])
    demo_enabled: bool = True
    replay_enabled: bool = True


def get_ui_config() -> UIConfig:
    """Load UI config from the app config."""
    try:
        from config import get_config
        cfg = get_config()
        return UIConfig(
            theme=cfg.ui.theme,
            available_modes=["live", "mock", "replay"],
            demo_enabled=True,
            replay_enabled=cfg.runtime.allow_replay,
        )
    except Exception:
        return UIConfig()
