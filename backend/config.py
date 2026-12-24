"""Backend settings, read once from the environment and the project's .env file."""
from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

try:
    from dotenv import load_dotenv
    load_dotenv(ROOT / ".env")
except ImportError:
    pass


def _path(value: str) -> Path:
    p = Path(value)
    return p if p.is_absolute() else ROOT / p


@dataclass(frozen=True)
class Settings:
    classifier_dir: Path
    max_upload_bytes: int
    max_pixels: int
    frontend_origins: tuple[str, ...]
    assistant_mode: str
    chat_embed_pause: str
    session_ttl_seconds: int
    max_sessions: int

    @classmethod
    def from_env(cls) -> "Settings":
        mode = os.getenv("ASSISTANT_MODE", "agent").strip().lower()
        if mode not in {"agent", "stub"}:
            raise ValueError(f"ASSISTANT_MODE must be agent or stub, not {mode!r}")
        origins = os.getenv("FRONTEND_ORIGINS", "http://localhost:5173")
        return cls(
            classifier_dir=_path(os.getenv("CLASSIFIER_DIR", "models")),
            max_upload_bytes=int(float(os.getenv("MAX_UPLOAD_MB", "5")) * 1024 * 1024),
            max_pixels=int(os.getenv("MAX_IMAGE_PIXELS", "40000000")),
            frontend_origins=tuple(o.strip() for o in origins.split(",") if o.strip()),
            assistant_mode=mode,
            chat_embed_pause=os.getenv("CHAT_EMBED_PAUSE", "0"),
            session_ttl_seconds=int(os.getenv("SESSION_TTL_MINUTES", "120")) * 60,
            max_sessions=int(os.getenv("MAX_SESSIONS", "500")),
        )


def shown_path(path: Path) -> str:
    """A path for messages the browser may see: relative to the repository, never the user's home folder."""
    try:
        return Path(path).resolve().relative_to(ROOT).as_posix()
    except ValueError:
        return Path(path).name
