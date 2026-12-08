"""Data models shared by the pipeline, the CLI and the API.

Pydantic gives us validation plus a JSON schema for free, so the API's OpenAPI
docs describe exactly what the pipeline produces.
"""

from __future__ import annotations

from pydantic import BaseModel, Field


class Word(BaseModel):
    start: float = Field(description="Start time in seconds from the beginning of the file")
    end: float
    text: str
    confidence: float | None = None


class Segment(BaseModel):
    id: int = 0
    start: float = Field(description="Start time in seconds from the beginning of the file")
    end: float
    text: str
    confidence: float | None = Field(
        default=None, description="0..1, engine-specific (Whisper: exp(avg_logprob))"
    )
    words: list[Word] | None = None
    flags: list[str] = Field(
        default_factory=list,
        description="Quality markers for downstream consumers, e.g. low_confidence, redacted",
    )


class AudioInfo(BaseModel):
    filename: str
    container: str
    codec: str
    duration: float
    sample_rate: int
    channels: int
    size_bytes: int


class TranscriptionResult(BaseModel):
    text: str
    language: str | None
    duration: float
    segments: list[Segment]
    audio: AudioInfo
    engine: str
    model: str
    chunks: int = Field(description="How many pieces the audio was split into")
    word_count: int
    processing_seconds: float
    redacted: bool = False
