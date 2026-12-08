"""PocketSphinx engine: small, fully offline, English only.

Accuracy is far below Whisper (no punctuation, weaker on accents and noise),
but its acoustic and language model ship *inside the pip wheel*. That makes it
useful where model downloads are impossible: air-gapped machines, CI, quick
demos. It also proves the engine abstraction: the rest of the pipeline is identical.

PocketSphinx returns words with timestamps; we group them into segments at pauses.
"""

from __future__ import annotations

import re
import threading
import wave
from pathlib import Path

from ..errors import EngineUnavailableError, UnsupportedLanguageError
from ..models import Segment, Word
from .base import Engine, EngineOutput

_FRAMES_PER_SECOND = 100  # PocketSphinx uses 10 ms frames
_ALT_PRONUNCIATION = re.compile(r"\(\d+\)$")  # "hello(2)" -> "hello"


class SphinxEngine(Engine):
    name = "pocketsphinx"
    model_name = "en-us (bundled)"
    # Decoding one very long utterance gets slow; 2-minute chunks keep it snappy.
    preferred_chunk_seconds = 120.0

    def __init__(self, pause_seconds: float = 0.35, max_segment_seconds: float = 12.0) -> None:
        try:
            import pocketsphinx  # noqa: F401
        except ImportError as exc:  # pragma: no cover - depends on install
            raise EngineUnavailableError(
                "pocketsphinx is not installed: pip install 'transcriber[sphinx]'"
            ) from exc
        self.pause_seconds = pause_seconds
        self.max_segment_seconds = max_segment_seconds
        self._local = threading.local()  # a Decoder is not thread-safe: one per worker thread

    def _decoder(self):
        if not hasattr(self._local, "decoder"):
            from pocketsphinx import Decoder
            self._local.decoder = Decoder(samprate=16000)
        return self._local.decoder

    def transcribe(self, wav_path: Path, language: str | None = None) -> EngineOutput:
        if language not in (None, "en"):
            raise UnsupportedLanguageError(
                f"PocketSphinx only supports English (got '{language}'); use the whisper engine"
            )
        with wave.open(str(wav_path), "rb") as w:
            pcm = w.readframes(w.getnframes())

        decoder = self._decoder()
        decoder.start_utt()
        # Feed 1-second blocks (streaming style). PocketSphinx holds Python's GIL
        # while it decodes; small blocks let other threads (heartbeats, the API)
        # run in between instead of freezing for the whole chunk.
        block = 16000 * 2  # 1 s of 16-bit mono audio
        for offset in range(0, len(pcm), block):
            decoder.process_raw(pcm[offset:offset + block], full_utt=False)
        decoder.end_utt()

        words: list[Word] = []
        for item in decoder.seg():
            token = _ALT_PRONUNCIATION.sub("", item.word)
            if token.startswith(("<", "[")):  # <s>, </s>, <sil>, [NOISE] ...
                continue
            words.append(Word(
                start=round(item.start_frame / _FRAMES_PER_SECOND, 3),
                end=round((item.end_frame + 1) / _FRAMES_PER_SECOND, 3),
                text=token,
                confidence=round(max(0.0, min(1.0, item.prob)), 3),
            ))
        return EngineOutput(self._group(words), language="en", language_probability=None)

    def _group(self, words: list[Word]) -> list[Segment]:
        """Turn a flat word list into sentence-like segments, splitting at pauses."""
        groups: list[list[Word]] = []
        for word in words:
            current = groups[-1] if groups else None
            if (
                current is None
                or word.start - current[-1].end >= self.pause_seconds
                or word.end - current[0].start > self.max_segment_seconds
            ):
                groups.append([word])
            else:
                current.append(word)

        return [
            Segment(
                start=g[0].start,
                end=g[-1].end,
                text=" ".join(w.text for w in g),
                confidence=round(sum(w.confidence or 0 for w in g) / len(g), 3),
                words=g,
            )
            for g in groups
        ]
