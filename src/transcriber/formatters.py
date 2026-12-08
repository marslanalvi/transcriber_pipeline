"""Output formats for different consumers.

* json - everything (segments, words, confidence, flags, metadata): for programs.
* srt / vtt - subtitle files for video players and the browser <track> element.
* txt - plain text with paragraph breaks at long pauses: for search, LLMs, humans.
"""

from __future__ import annotations

from .models import TranscriptionResult

PARAGRAPH_PAUSE_SECONDS = 2.0


def timestamp(seconds: float, decimal: str = ",") -> str:
    millis = int(round(max(0.0, seconds) * 1000))
    hours, millis = divmod(millis, 3_600_000)
    minutes, millis = divmod(millis, 60_000)
    secs, millis = divmod(millis, 1000)
    return f"{hours:02d}:{minutes:02d}:{secs:02d}{decimal}{millis:03d}"


def to_json(result: TranscriptionResult) -> str:
    return result.model_dump_json(indent=2)


def to_srt(result: TranscriptionResult) -> str:
    blocks = [
        f"{n}\n{timestamp(s.start)} --> {timestamp(s.end)}\n{s.text}\n"
        for n, s in enumerate(result.segments, start=1)
    ]
    return "\n".join(blocks)


def to_vtt(result: TranscriptionResult) -> str:
    blocks = [
        f"{timestamp(s.start, '.')} --> {timestamp(s.end, '.')}\n{s.text}\n"
        for s in result.segments
    ]
    return "WEBVTT\n\n" + "\n".join(blocks)


def to_txt(result: TranscriptionResult) -> str:
    paragraphs: list[list[str]] = []
    previous_end = None
    for seg in result.segments:
        if previous_end is None or seg.start - previous_end >= PARAGRAPH_PAUSE_SECONDS:
            paragraphs.append([])
        paragraphs[-1].append(seg.text)
        previous_end = seg.end
    return "\n\n".join(" ".join(p) for p in paragraphs) + "\n"


FORMATS = {
    "json": (to_json, "application/json"),
    "srt": (to_srt, "application/x-subrip"),
    "vtt": (to_vtt, "text/vtt"),
    "txt": (to_txt, "text/plain"),
}


def render(result: TranscriptionResult, fmt: str) -> str:
    try:
        formatter, _ = FORMATS[fmt]
    except KeyError:
        raise ValueError(f"Unknown format '{fmt}'. Choose one of: {', '.join(FORMATS)}") from None
    return formatter(result)
