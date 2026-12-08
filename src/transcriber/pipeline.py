"""The pipeline: one audio file in, one TranscriptionResult out.

    probe/validate -> normalise -> plan chunks -> transcribe each chunk
        -> stitch -> post-process -> result

Every step writes its output into a working directory, and every step checks
for that output first. So running the pipeline again on the same working
directory *resumes*: it skips normalisation if the WAV exists and skips every
chunk that already has a checkpoint. That property is what makes retries after
a crash cheap (see jobs.py).
"""

from __future__ import annotations

import json
import tempfile
import time
from collections.abc import Callable
from contextlib import ExitStack
from dataclasses import asdict
from pathlib import Path

from . import audio
from .chunking import Chunk, detect_silences, extract_chunk, plan_chunks, to_absolute
from .config import Settings
from .engines.base import Engine
from .models import Segment, TranscriptionResult
from .postprocess import full_text, postprocess

ProgressCallback = Callable[[int, int], None]


class Pipeline:
    def __init__(self, engine: Engine, settings: Settings | None = None) -> None:
        self.engine = engine
        self.settings = settings or Settings()

    def run(
        self,
        src: Path,
        workdir: Path | None = None,
        language: str | None = None,
        redact_pii: bool = False,
        on_progress: ProgressCallback | None = None,
    ) -> TranscriptionResult:
        started = time.monotonic()
        audio.require_ffmpeg()
        src = Path(src)

        # 1. Inspect and validate: fail fast on bad input, before any heavy work.
        info = audio.probe(src)
        audio.validate(info, self.settings.max_duration_seconds, self.settings.max_upload_mb)

        with ExitStack() as stack:
            if workdir is None:  # one-off CLI run: throw-away working directory
                workdir = Path(stack.enter_context(tempfile.TemporaryDirectory(prefix="transcribe-")))
            workdir = Path(workdir)
            workdir.mkdir(parents=True, exist_ok=True)

            # 2. Normalise to 16 kHz mono PCM WAV (skipped when resuming).
            wav = workdir / "normalized.wav"
            if not wav.exists():
                audio.normalize(src, wav)
            duration = audio.wav_duration(wav)

            # 3. Plan chunks (saved, so a resumed run uses exactly the same cut points).
            chunks = self._plan(wav, duration, workdir / "plan.json")

            # 4. Transcribe chunk by chunk, checkpointing each one.
            segments, detected_language = self._transcribe_chunks(
                wav, chunks, workdir / "chunks", language, on_progress
            )

        # 5. Post-process for downstream consumers.
        final = postprocess(segments, self.settings.low_confidence_threshold, redact_pii)
        text = full_text(final)
        return TranscriptionResult(
            text=text,
            language=detected_language,
            duration=round(duration, 3),
            segments=final,
            audio=info,
            engine=self.engine.name,
            model=self.engine.model_name,
            chunks=len(chunks),
            word_count=len(text.split()),
            processing_seconds=round(time.monotonic() - started, 3),
            redacted=redact_pii,
        )

    def _plan(self, wav: Path, duration: float, plan_file: Path) -> list[Chunk]:
        if plan_file.exists():
            return [Chunk(**c) for c in json.loads(plan_file.read_text())]
        target = self.settings.chunk_seconds or self.engine.preferred_chunk_seconds
        # Only scan for pauses when the file is long enough to need cutting.
        silences = detect_silences(wav) if duration > target * 1.2 else []
        chunks = plan_chunks(duration, silences, target, overlap=self.settings.chunk_overlap_seconds)
        _atomic_write(plan_file, json.dumps([asdict(c) for c in chunks]))
        return chunks

    def _transcribe_chunks(
        self,
        wav: Path,
        chunks: list[Chunk],
        checkpoint_dir: Path,
        language: str | None,
        on_progress: ProgressCallback | None,
    ) -> tuple[list[Segment], str | None]:
        checkpoint_dir.mkdir(exist_ok=True)
        segments: list[Segment] = []

        for chunk in chunks:
            checkpoint = checkpoint_dir / f"{chunk.index:05d}.json"
            if checkpoint.exists():
                saved = json.loads(checkpoint.read_text())
                kept = [Segment.model_validate(s) for s in saved["segments"]]
                chunk_language = saved["language"]
            else:
                piece = checkpoint_dir / f"{chunk.index:05d}.wav"
                extract_chunk(wav, chunk, piece)
                try:
                    output = self.engine.transcribe(piece, language=language)
                finally:
                    piece.unlink(missing_ok=True)
                kept = to_absolute(chunk, output.segments)
                chunk_language = output.language
                _atomic_write(checkpoint, json.dumps({
                    "language": chunk_language,
                    "segments": [s.model_dump() for s in kept],
                }))

            # Detect the language once (on the first chunk), then pin it for the
            # rest of the file. Stops chunks flip-flopping between languages and
            # saves re-detection. Trade-off: mixed-language audio is pinned to the first.
            if language is None and chunk_language:
                language = chunk_language

            segments.extend(kept)
            if on_progress:
                on_progress(chunk.index + 1, len(chunks))

        return segments, language


def _atomic_write(path: Path, content: str) -> None:
    """Write-then-rename: readers (and resumed runs) never see a half-written file."""
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(content)
    tmp.replace(path)
