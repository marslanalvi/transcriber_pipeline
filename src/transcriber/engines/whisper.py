"""faster-whisper engine (default).

Why faster-whisper rather than the reference `openai-whisper` package?
Same Whisper weights and accuracy, but it runs on CTranslate2: roughly 4x faster
and much less memory, int8 quantisation on CPU, no PyTorch dependency, and it can
serve concurrent requests from one loaded model (`num_workers`).

Whisper also gives us, out of the box: ~99 languages with automatic language
detection, punctuation and casing, and word-level timestamps.
"""

from __future__ import annotations

import math
from pathlib import Path

from ..errors import EngineUnavailableError
from ..models import Segment, Word
from .base import Engine, EngineOutput


class WhisperEngine(Engine):
    name = "faster-whisper"
    preferred_chunk_seconds = 600.0

    def __init__(
        self,
        model: str = "base",
        device: str = "auto",
        compute_type: str = "int8",
        num_workers: int = 1,
    ) -> None:
        try:
            from faster_whisper import WhisperModel
        except ImportError as exc:  # pragma: no cover - depends on install
            raise EngineUnavailableError(
                "faster-whisper is not installed: pip install 'transcriber[whisper]'"
            ) from exc

        self.model_name = model
        # Loaded once per process and shared by all worker threads. Weights are
        # downloaded from Hugging Face on first use and cached afterwards.
        try:
            self._model = WhisperModel(
                model, device=device, compute_type=compute_type, num_workers=num_workers
            )
        except Exception as exc:
            raise EngineUnavailableError(
                f"could not load Whisper model '{model}': {type(exc).__name__}: {exc}. "
                "The first run downloads the weights from huggingface.co, so it needs "
                "internet access; WHISPER_MODEL can also point to a local model directory."
            ) from exc

    def transcribe(self, wav_path: Path, language: str | None = None) -> EngineOutput:
        segments, info = self._model.transcribe(
            str(wav_path),
            language=language,
            beam_size=5,
            vad_filter=True,             # Silero VAD skips silence: faster, fewer hallucinations
            word_timestamps=True,        # needed to stitch chunks cleanly and for downstream use
            condition_on_previous_text=False,  # stops one bad segment snowballing into a loop
        )

        out: list[Segment] = []
        for seg in segments:  # a generator: decoding actually happens in this loop
            # Whisper's own "this was probably silence" signal. Such segments are
            # where it invents text ("Thanks for watching!"), so drop them.
            if seg.no_speech_prob > 0.6 and seg.avg_logprob < -1.0:
                continue
            words = [
                Word(start=round(w.start, 3), end=round(w.end, 3),
                     text=w.word.strip(), confidence=round(w.probability, 3))
                for w in (seg.words or []) if w.word.strip()
            ]
            out.append(Segment(
                start=round(seg.start, 3),
                end=round(seg.end, 3),
                text=seg.text.strip(),
                confidence=round(min(1.0, math.exp(seg.avg_logprob)), 3),
                words=words or None,
            ))
        return EngineOutput(out, info.language, info.language_probability)
