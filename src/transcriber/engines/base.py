"""The engine interface: the only thing the rest of the system knows about speech-to-text.

An engine receives ONE short, normalised WAV (16 kHz mono PCM) and returns
segments with timestamps relative to the start of that WAV. Format handling,
chunking, merging, post-processing, retries and storage all live outside the
engine, so swapping Whisper for a cloud API or a newer model is a single new
class.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from pathlib import Path

from ..models import Segment


@dataclass
class EngineOutput:
    segments: list[Segment]
    language: str | None = None
    language_probability: float | None = None


class Engine(ABC):
    name: str = "engine"
    model_name: str = "unknown"
    # How long a chunk this engine handles comfortably. The pipeline uses it
    # unless CHUNK_SECONDS overrides it.
    preferred_chunk_seconds: float = 600.0

    @abstractmethod
    def transcribe(self, wav_path: Path, language: str | None = None) -> EngineOutput:
        """Transcribe a 16 kHz mono WAV. Timestamps are relative to the file start."""
