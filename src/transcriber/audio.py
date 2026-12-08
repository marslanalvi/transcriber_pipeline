"""Audio input handling: inspect, validate and normalise any audio format.

Design decision: we never trust the file extension. `ffprobe` reads the actual
container/codec, and `ffmpeg` converts *everything* into one canonical format:

    16 kHz, mono, 16-bit PCM WAV

That is what speech models expect (Whisper is trained on 16 kHz mono), and it
means every later stage (chunking, engines) only ever deals with one simple,
seekable format. Supporting a new input format = whatever ffmpeg can decode.
"""

from __future__ import annotations

import json
import shutil
import subprocess
import wave
from pathlib import Path

from .errors import PermanentError
from .models import AudioInfo

TARGET_SAMPLE_RATE = 16_000
TARGET_CHANNELS = 1
SAMPLE_WIDTH_BYTES = 2  # 16-bit PCM

# Container formats we accept, as reported by ffprobe's `format_name`.
# An allowlist (rather than "anything ffmpeg can open") keeps out playlist /
# concat style formats such as HLS that can make ffmpeg read other files or URLs.
ALLOWED_CONTAINERS = {
    "wav", "mp3", "flac", "ogg", "aac", "aiff", "caf", "amr", "asf", "w64",
    "matroska", "webm",                          # .mka / .webm
    "mov", "mp4", "m4a", "3gp", "3g2", "mj2",    # .m4a / .mp4 / phone recordings
}

# ffmpeg may only read local files: no http://, no tcp://, no pipes to other programs.
_SAFE_INPUT = ["-protocol_whitelist", "file"]


class AudioError(PermanentError):
    """Base class for input problems. These are *permanent*: retrying won't help."""


class UnsupportedAudioError(AudioError):
    pass


class AudioTooLargeError(AudioError):
    pass


def require_ffmpeg() -> None:
    missing = [tool for tool in ("ffmpeg", "ffprobe") if shutil.which(tool) is None]
    if missing:
        raise RuntimeError(f"Required tool(s) not found on PATH: {', '.join(missing)}")


def probe(path: Path) -> AudioInfo:
    """Inspect a file with ffprobe and describe its first audio stream."""
    path = Path(path)
    if not path.is_file() or path.stat().st_size == 0:
        raise UnsupportedAudioError(f"{path.name}: file is missing or empty")

    cmd = [
        "ffprobe", "-v", "error", *_SAFE_INPUT,
        "-print_format", "json", "-show_format", "-show_streams", str(path),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=60)
    if proc.returncode != 0:
        raise UnsupportedAudioError(f"{path.name}: not a readable media file")

    meta = json.loads(proc.stdout or "{}")
    fmt = meta.get("format", {})
    containers = set(fmt.get("format_name", "").split(","))
    if not containers & ALLOWED_CONTAINERS:
        raise UnsupportedAudioError(
            f"{path.name}: container '{fmt.get('format_name')}' is not supported"
        )

    audio_streams = [s for s in meta.get("streams", []) if s.get("codec_type") == "audio"]
    if not audio_streams:
        raise UnsupportedAudioError(f"{path.name}: file has no audio track")
    stream = audio_streams[0]

    duration = _first_float(stream.get("duration"), fmt.get("duration"))
    if not duration or duration <= 0:
        raise UnsupportedAudioError(f"{path.name}: could not determine audio duration")

    return AudioInfo(
        filename=path.name,
        container=fmt.get("format_name", "unknown"),
        codec=stream.get("codec_name", "unknown"),
        duration=round(duration, 3),
        sample_rate=int(stream.get("sample_rate") or 0),
        channels=int(stream.get("channels") or 0),
        size_bytes=path.stat().st_size,
    )


def validate(info: AudioInfo, max_duration_seconds: float, max_size_mb: float) -> None:
    if info.size_bytes > max_size_mb * 1024 * 1024:
        raise AudioTooLargeError(
            f"{info.filename}: {info.size_bytes / 1e6:.1f} MB exceeds the {max_size_mb:.0f} MB limit"
        )
    if info.duration > max_duration_seconds:
        raise AudioTooLargeError(
            f"{info.filename}: {info.duration:.0f}s exceeds the {max_duration_seconds:.0f}s limit"
        )


def normalize(src: Path, dst: Path) -> Path:
    """Decode any supported input into 16 kHz mono 16-bit PCM WAV.

    ffmpeg streams the conversion, so memory stays flat even for multi-hour files.
    Stereo/multi-channel audio is down-mixed (-ac 1); video tracks are dropped (-vn).
    Writes to a temp name and renames, so a crash never leaves a half-written file
    that a retry would mistake for a finished one.
    """
    dst = Path(dst)
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_name(dst.name + ".part")
    cmd = [
        "ffmpeg", "-nostdin", "-hide_banner", "-loglevel", "error", "-y",
        *_SAFE_INPUT, "-i", str(src),
        "-map", "0:a:0", "-vn",
        "-ac", str(TARGET_CHANNELS), "-ar", str(TARGET_SAMPLE_RATE),
        "-c:a", "pcm_s16le", "-f", "wav", str(tmp),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=3600)
    if proc.returncode != 0:
        tmp.unlink(missing_ok=True)
        raise UnsupportedAudioError(f"{Path(src).name}: decoding failed: {proc.stderr.strip()[:300]}")
    tmp.replace(dst)
    return dst


def wav_duration(path: Path) -> float:
    """Exact duration of a normalised WAV, read from its header (no decoding)."""
    with wave.open(str(path), "rb") as w:
        return w.getnframes() / float(w.getframerate())


def _first_float(*values) -> float | None:
    for value in values:
        try:
            if value is not None:
                return float(value)
        except (TypeError, ValueError):
            continue
    return None
