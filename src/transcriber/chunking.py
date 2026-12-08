"""Splitting long audio into chunks, and stitching the results back together.

Why chunk at all, when Whisper already walks through audio in 30 s windows?

* Bounded memory: an engine only ever sees one chunk (a few minutes), not a
  3-hour file decoded into RAM.
* Checkpointing: each finished chunk is saved, so a crash or retry resumes from
  the last chunk instead of starting a 2-hour job again.
* Progress reporting and, later, parallelism: chunks are independent units of work.

Where to cut matters. Cutting mid-word damages the word on both sides, so we:

1. Find pauses with ffmpeg's `silencedetect` (streams the file; no RAM cost).
2. Aim for `target` seconds per chunk, and cut in the middle of the *longest*
   pause found in the last `window` seconds before that target.
3. If there is no pause (music, continuous speech), make a hard cut but give the
   neighbouring chunks `overlap` seconds of shared audio, so words at the edge
   are heard in full by at least one of them.

Stitching uses a simple, deterministic rule: every chunk owns the time range
[keep_from, keep_until). A segment is kept only by the chunk that owns its
midpoint. In the overlap zone both chunks transcribe the same words, but only
one of them keeps them, so there are no duplicates and no gaps.
"""

from __future__ import annotations

import math
import re
import subprocess
import wave
from dataclasses import dataclass
from pathlib import Path

from .models import Segment

_SILENCE_START = re.compile(r"silence_start:\s*(-?[\d.]+)")
_SILENCE_END = re.compile(r"silence_end:\s*(-?[\d.]+)")


@dataclass(frozen=True)
class Chunk:
    index: int
    start: float       # audio is extracted from `start` ...
    end: float         # ... to `end` (includes any overlap)
    keep_from: float   # the chunk is authoritative for segments whose
    keep_until: float  # midpoint falls in [keep_from, keep_until)

    @property
    def duration(self) -> float:
        return self.end - self.start


def detect_silences(
    wav_path: Path, noise_db: float = -35.0, min_silence: float = 0.4
) -> list[tuple[float, float]]:
    """Return (start, end) pairs of pauses, using ffmpeg's streaming silencedetect filter."""
    cmd = [
        "ffmpeg", "-nostdin", "-hide_banner", "-i", str(wav_path),
        "-af", f"silencedetect=noise={noise_db}dB:d={min_silence}",
        "-f", "null", "-",
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=3600)
    silences: list[tuple[float, float]] = []
    start: float | None = None
    for line in proc.stderr.splitlines():
        if (m := _SILENCE_START.search(line)) is not None:
            start = max(0.0, float(m.group(1)))
        elif (m := _SILENCE_END.search(line)) is not None and start is not None:
            silences.append((start, float(m.group(1))))
            start = None
    return silences


def plan_chunks(
    duration: float,
    silences: list[tuple[float, float]],
    target: float,
    overlap: float = 2.0,
    window: float | None = None,
    tolerance: float = 1.2,
) -> list[Chunk]:
    """Decide where to cut. Pure function, so it is easy to unit-test.

    `tolerance` lets the final chunk run up to 20% long instead of leaving a
    tiny tail chunk of a few seconds.
    """
    if target <= 0:
        raise ValueError("target must be positive")
    window = window if window is not None else max(5.0, 0.2 * target)

    chunks: list[Chunk] = []
    keep_from = 0.0     # ownership boundary
    audio_start = 0.0   # may sit `overlap` seconds before keep_from after a hard cut

    while duration - keep_from > target * tolerance:
        ideal = keep_from + target
        in_window = [(s, e) for s, e in silences if ideal - window <= (s + e) / 2 <= ideal]
        if in_window:
            # Longest pause = most likely a sentence boundary.
            s, e = max(in_window, key=lambda se: (se[1] - se[0], -abs(ideal - (se[0] + se[1]) / 2)))
            cut = (s + e) / 2
            chunk_end, next_audio_start = cut, cut
        else:
            cut = ideal
            chunk_end = min(duration, cut + overlap)
            next_audio_start = max(0.0, cut - overlap)

        chunks.append(Chunk(len(chunks), audio_start, chunk_end, keep_from, cut))
        keep_from, audio_start = cut, next_audio_start

    chunks.append(Chunk(len(chunks), audio_start, duration, keep_from, math.inf))
    return chunks


def extract_chunk(wav_path: Path, chunk: Chunk, out_path: Path) -> Path:
    """Copy [chunk.start, chunk.end) of a PCM WAV into its own file.

    The normalised WAV is uncompressed, so this is a sample-accurate seek +
    copy in small blocks: fast, and constant memory.
    """
    with wave.open(str(wav_path), "rb") as src:
        rate = src.getframerate()
        first = int(round(chunk.start * rate))
        last = min(src.getnframes(), int(round(chunk.end * rate)))
        src.setpos(first)
        with wave.open(str(out_path), "wb") as dst:
            dst.setnchannels(src.getnchannels())
            dst.setsampwidth(src.getsampwidth())
            dst.setframerate(rate)
            remaining = last - first
            while remaining > 0:
                block = src.readframes(min(remaining, rate * 10))
                if not block:
                    break
                dst.writeframes(block)
                remaining -= len(block) // (src.getsampwidth() * src.getnchannels())
    return out_path


def to_absolute(chunk: Chunk, segments: list[Segment]) -> list[Segment]:
    """Shift chunk-relative timestamps to file time, then keep only what this chunk owns.

    With word timestamps, ownership is decided per *word*, so a long segment that
    straddles a hard cut is trimmed to the words this chunk owns. Without them we
    fall back to the segment's midpoint.
    """
    def owns(start: float, end: float) -> bool:
        return chunk.keep_from <= (start + end) / 2 < chunk.keep_until

    kept: list[Segment] = []
    for seg in segments:
        start, end = round(seg.start + chunk.start, 3), round(seg.end + chunk.start, 3)
        if not seg.words:
            if owns(start, end):
                kept.append(seg.model_copy(update={"start": start, "end": end}))
            continue

        words = [
            w.model_copy(update={"start": round(w.start + chunk.start, 3),
                                 "end": round(w.end + chunk.start, 3)})
            for w in seg.words
        ]
        owned = [w for w in words if owns(w.start, w.end)]
        if not owned:
            continue
        if len(owned) == len(words):
            kept.append(seg.model_copy(update={"start": start, "end": end, "words": words}))
        else:  # segment crosses the cut: keep only our side of it
            kept.append(seg.model_copy(update={
                "start": owned[0].start,
                "end": owned[-1].end,
                "words": owned,
                "text": " ".join(w.text for w in owned),
            }))
    return kept
