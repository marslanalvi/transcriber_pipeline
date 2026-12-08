"""Engine registry. Imports are lazy so optional dependencies stay optional."""

from __future__ import annotations

from ..config import Settings
from .base import Engine, EngineOutput

ENGINES = ("whisper", "sphinx", "mock")


def create_engine(settings: Settings) -> Engine:
    name = settings.engine.lower()
    if name == "whisper":
        from .whisper import WhisperEngine
        return WhisperEngine(
            model=settings.whisper_model,
            device=settings.whisper_device,
            compute_type=settings.whisper_compute_type,
            num_workers=max(1, settings.workers),
        )
    if name == "sphinx":
        from .sphinx import SphinxEngine
        return SphinxEngine()
    if name == "mock":
        from .mock import MockEngine
        return MockEngine()
    raise ValueError(f"Unknown engine '{settings.engine}'. Choose one of: {', '.join(ENGINES)}")


__all__ = ["Engine", "EngineOutput", "ENGINES", "create_engine"]
