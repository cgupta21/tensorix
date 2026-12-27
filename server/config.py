"""Configuration for the TENSORIX Phase 09 loopback-only FastAPI backend."""

from __future__ import annotations

import os
import secrets
from dataclasses import dataclass, field
from pathlib import Path

__all__ = ["ServerConfig"]


def _default_token() -> str:
    return os.environ.get("TENSORIX_API_TOKEN") or secrets.token_urlsafe(32)


def _default_frontend_dir() -> Path | None:
    raw = os.environ.get("TENSORIX_FRONTEND_DIR")
    return Path(raw) if raw else None


@dataclass(slots=True)
class ServerConfig:
    """Bounded local server configuration with safe loopback defaults."""

    host: str = "127.0.0.1"
    port: int = 8000
    storage_dir: Path = field(default_factory=lambda: Path("artifacts"))
    frontend_dir: Path | None = field(default_factory=_default_frontend_dir)
    api_token: str = field(default_factory=_default_token)
    allowed_hosts: tuple[str, ...] = ("127.0.0.1", "localhost", "testserver")
    allowed_origins: tuple[str, ...] = (
        "http://127.0.0.1:8000",
        "http://localhost:8000",
        "http://127.0.0.1:5173",
        "http://localhost:5173",
    )
    max_concurrent_jobs: int = 1
    max_queued_jobs: int = 8
    max_event_history: int = 500
    max_request_bytes: int = 5 * 1024 * 1024  # 5 MiB
    max_dataset_rows: int = 10_000
    max_dataset_features: int = 1024
    max_epochs: int = 500
    max_batch_size: int = 1024
    max_parameters: int = 5_000_000
    max_artifact_bytes: int = 128 * 1024 * 1024  # 128 MiB
    cancel_grace_seconds: float = 5.0

    @property
    def db_path(self) -> Path:
        return self.storage_dir / "tensorix.db"

    @property
    def datasets_dir(self) -> Path:
        return self.storage_dir / "datasets"

    @property
    def models_dir(self) -> Path:
        return self.storage_dir / "models"

    @property
    def checkpoints_dir(self) -> Path:
        return self.storage_dir / "checkpoints"

    @property
    def jobs_dir(self) -> Path:
        return self.storage_dir / "jobs"

    def ensure_dirs(self) -> None:
        for path in (
            self.storage_dir,
            self.datasets_dir,
            self.models_dir,
            self.checkpoints_dir,
            self.jobs_dir,
        ):
            path.mkdir(parents=True, exist_ok=True)
