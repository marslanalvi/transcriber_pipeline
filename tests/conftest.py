import shutil
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent

if shutil.which("ffmpeg") is None or shutil.which("ffprobe") is None:  # pragma: no cover
    pytest.skip("ffmpeg/ffprobe not installed", allow_module_level=True)


def ffmpeg(*args: str) -> None:
    subprocess.run(["ffmpeg", "-nostdin", "-hide_banner", "-loglevel", "error", "-y", *args], check=True)


@pytest.fixture(scope="session")
def samples(tmp_path_factory) -> Path:
    """Generate the sample audio once per test run, using the repo's own script."""
    out = tmp_path_factory.mktemp("samples")
    subprocess.run(["bash", str(ROOT / "scripts" / "make_samples.sh"), str(out)],
                   check=True, capture_output=True)
    return out


@pytest.fixture(scope="session")
def tone_no_silence(tmp_path_factory) -> Path:
    """70 s of continuous sound: no pauses, so the chunker must hard-cut with overlap."""
    path = tmp_path_factory.mktemp("tone") / "tone.wav"
    ffmpeg("-f", "lavfi", "-i", "sine=frequency=440:duration=70", "-ar", "16000", "-ac", "1", str(path))
    return path


@pytest.fixture(scope="session")
def tone_with_gap(tmp_path_factory) -> Path:
    """2 s tone, 1.5 s silence, 2 s tone."""
    d = tmp_path_factory.mktemp("gap")
    ffmpeg("-f", "lavfi", "-i", "sine=frequency=440:duration=2", "-ar", "16000", "-ac", "1", str(d / "a.wav"))
    ffmpeg("-f", "lavfi", "-i", "anullsrc=r=16000:cl=mono", "-t", "1.5", str(d / "b.wav"))
    (d / "list.txt").write_text("file 'a.wav'\nfile 'b.wav'\nfile 'a.wav'\n")
    ffmpeg("-f", "concat", "-safe", "0", "-i", str(d / "list.txt"), "-c", "copy", str(d / "gap.wav"))
    return d / "gap.wav"


def has_pocketsphinx() -> bool:
    try:
        import pocketsphinx  # noqa: F401
        return True
    except ImportError:
        return False


requires_sphinx = pytest.mark.skipif(not has_pocketsphinx(), reason="pocketsphinx not installed")
