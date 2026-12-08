"""Runtime configuration, read from environment variables (12-factor style).

Every setting has a sensible default so the CLI works with zero configuration.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path


def _env(name: str, default: str | None = None) -> str | None:
    value = os.environ.get(name)
    return value if value not in (None, "") else default


def _env_float(name: str, default: float | None) -> float | None:
    value = _env(name)
    return float(value) if value is not None else default


def _env_int(name: str, default: int) -> int:
    value = _env(name)
    return int(value) if value is not None else default


@dataclass
class Settings:
    # Which speech-to-text engine to use: "whisper" (default), "sphinx" or "mock".
    engine: str = field(default_factory=lambda: _env("TRANSCRIBER_ENGINE", "whisper"))

    # faster-whisper options. "base" is a good CPU default; "small"/"medium"/"large-v3"
    # trade speed for accuracy. int8 quantisation keeps CPU memory and latency low.
    whisper_model: str = field(default_factory=lambda: _env("WHISPER_MODEL", "base"))
    whisper_device: str = field(default_factory=lambda: _env("WHISPER_DEVICE", "auto"))
    whisper_compute_type: str = field(default_factory=lambda: _env("WHISPER_COMPUTE_TYPE", "int8"))

    # Input limits: reject early instead of failing an hour into a job.
    max_upload_mb: float = field(default_factory=lambda: _env_float("MAX_UPLOAD_MB", 500.0))
    max_duration_seconds: float = field(
        default_factory=lambda: _env_float("MAX_DURATION_SECONDS", 4 * 3600.0)
    )

    # Long-audio chunking. None means "use the engine's preferred chunk length".
    chunk_seconds: float | None = field(default_factory=lambda: _env_float("CHUNK_SECONDS", None))
    chunk_overlap_seconds: float = field(
        default_factory=lambda: _env_float("CHUNK_OVERLAP_SECONDS", 2.0)
    )

    # Post-processing.
    low_confidence_threshold: float = field(
        default_factory=lambda: _env_float("LOW_CONFIDENCE_THRESHOLD", 0.5)
    )

    # Service / job queue.
    data_dir: Path = field(default_factory=lambda: Path(_env("DATA_DIR", "./data")))
    # Worker threads inside the API process (0 = API only; run `transcriber worker` separately).
    workers: int = field(default_factory=lambda: _env_int("WORKERS", 2))
    queue_size: int = field(default_factory=lambda: _env_int("QUEUE_SIZE", 100))
    max_attempts: int = field(default_factory=lambda: _env_int("MAX_ATTEMPTS", 3))
    retry_base_delay: float = field(default_factory=lambda: _env_float("RETRY_BASE_DELAY", 2.0))
    # A worker must heartbeat within this window or its job is handed to another worker.
    lease_seconds: float = field(default_factory=lambda: _env_float("LEASE_SECONDS", 120.0))
