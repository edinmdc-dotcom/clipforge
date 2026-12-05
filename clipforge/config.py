"""Runtime configuration, read from the environment / .env file."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

from dotenv import load_dotenv

REPO_ROOT = Path(__file__).resolve().parent.parent

# Clip-length rules for highlight selection.
MIN_CLIP_S = 30.0
MAX_CLIP_S = 90.0

# Output format.
OUT_W, OUT_H, FPS = 1080, 1920, 30


@dataclass
class Config:
    anthropic_model: str = "claude-opus-5-5"
    whisper_model: str = "small"
    whisper_device: str = "auto"
    browser_executable: str | None = None
    sfx_dir: Path = field(default_factory=lambda: REPO_ROOT / "assets" / "sfx")
    models_dir: Path = field(default_factory=lambda: REPO_ROOT / "assets" / "models")
    remotion_dir: Path = field(default_factory=lambda: REPO_ROOT / "remotion")

    @classmethod
    def load(cls) -> "Config":
        load_dotenv(REPO_ROOT / ".env")
        load_dotenv()  # also a .env in the current directory, if any
        return cls(
            anthropic_model=os.getenv("CLIPFORGE_MODEL", cls.anthropic_model),
            whisper_model=os.getenv("CLIPFORGE_WHISPER_MODEL", cls.whisper_model),
            whisper_device=os.getenv("CLIPFORGE_WHISPER_DEVICE", cls.whisper_device),
            browser_executable=os.getenv("CLIPFORGE_BROWSER") or None,
        )
