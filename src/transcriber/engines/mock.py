"""Deterministic fake engine for tests and for exercising the service without a model.

It emits one "word" per second of audio, grouped into segments, so tests can
check chunk stitching precisely (no duplicated or missing seconds). It can also
fail on purpose to exercise retries and resume-from-checkpoint.
"""

from __future__ import annotations

import threading
from pathlib import Path

from ..audio import wav_duration
from ..models import Segment, Word
from .base import Engine, EngineOutput


class MockEngine(Engine):
    name = "mock"
    model_name = "mock"

    def __init__(
        self,
        words_per_segment: int = 5,
        fail_on_calls: set[int] | None = None,
        chunk_seconds: float = 600.0,
    ) -> None:
        self.words_per_segment = words_per_segment
        self.fail_on_calls = fail_on_calls or set()  # 1-based call numbers that raise
        self.preferred_chunk_seconds = chunk_seconds
        self.calls = 0
        self._lock = threading.Lock()

    def transcribe(self, wav_path: Path, language: str | None = None) -> EngineOutput:
        with self._lock:
            self.calls += 1
            call = self.calls
        if call in self.fail_on_calls:
            raise RuntimeError(f"simulated transient engine failure on call {call}")

        duration = wav_duration(wav_path)
        words = [
            Word(start=float(t), end=t + 0.8, text=f"word{t}", confidence=0.9)
            for t in range(int(duration))
            if t + 0.8 <= duration
        ]
        segments = [
            Segment(
                start=group[0].start,
                end=group[-1].end,
                text=" ".join(w.text for w in group),
                confidence=0.9,
                words=group,
            )
            for group in (
                words[i:i + self.words_per_segment]
                for i in range(0, len(words), self.words_per_segment)
            )
        ]
        return EngineOutput(segments, language=language or "en", language_probability=1.0)
