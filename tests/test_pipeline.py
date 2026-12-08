import pytest

from transcriber.config import Settings
from transcriber.engines.mock import MockEngine
from transcriber.errors import UnsupportedLanguageError
from transcriber.pipeline import Pipeline

from .conftest import requires_sphinx


def _words(result):
    return [w for s in result.segments for w in (s.words or [])]


def assert_clean_timeline(result):
    words = _words(result)
    starts = [w.start for w in words]
    assert starts == sorted(starts), "timestamps must be monotonic"
    gaps = [b - a for a, b in zip(starts, starts[1:])]
    assert min(gaps) >= 0.5, "no word may appear twice (overlap not de-duplicated)"
    assert words[-1].end <= result.duration + 0.01


def test_long_file_is_chunked_at_pauses_and_stitched(samples):
    engine = MockEngine(chunk_seconds=30)
    result = Pipeline(engine, Settings(engine="mock")).run(samples / "meeting_long.mp3")
    assert result.chunks >= 6 and engine.calls == result.chunks
    assert result.duration == pytest.approx(208.4, abs=0.5)
    assert_clean_timeline(result)


def test_hard_cuts_with_overlap_do_not_duplicate_words(tone_no_silence):
    result = Pipeline(MockEngine(chunk_seconds=20), Settings(engine="mock")).run(tone_no_silence)
    assert result.chunks == 4  # hard cuts at 20, 40 and 60 s
    assert_clean_timeline(result)
    # One word per second over 70 s, each kept exactly once.
    assert len(_words(result)) == 70


def test_resume_after_failure_skips_finished_chunks(samples, tmp_path):
    workdir = tmp_path / "job"
    settings = Settings(engine="mock", chunk_seconds=30)
    flaky = MockEngine(fail_on_calls={3})
    with pytest.raises(RuntimeError, match="simulated"):
        Pipeline(flaky, settings).run(samples / "meeting_long.mp3", workdir=workdir)
    assert len(list((workdir / "chunks").glob("*.json"))) == 2  # chunks 1 and 2 checkpointed

    retry = MockEngine()
    resumed = Pipeline(retry, settings).run(samples / "meeting_long.mp3", workdir=workdir)
    assert retry.calls == resumed.chunks - 2  # only the unfinished chunks were transcribed

    fresh = Pipeline(MockEngine(), settings).run(samples / "meeting_long.mp3")
    assert [s.model_dump() for s in resumed.segments] == [s.model_dump() for s in fresh.segments]


@requires_sphinx
@pytest.mark.parametrize("name", ["sample.wav", "sample.mp3", "sample.flac", "sample.ogg",
                                  "sample.m4a", "sample.webm"])
def test_real_transcription_is_format_independent(samples, name):
    from transcriber.engines.sphinx import SphinxEngine

    result = Pipeline(SphinxEngine(), Settings(engine="sphinx")).run(samples / name)
    assert result.language == "en"
    assert "hello and welcome" in result.text
    assert "transcription pipeline" in result.text
    for s in result.segments:
        assert 0 <= s.start < s.end <= result.duration + 0.01
        assert s.confidence is not None


@requires_sphinx
def test_sphinx_rejects_other_languages_as_permanent_error(samples):
    from transcriber.engines.sphinx import SphinxEngine

    with pytest.raises(UnsupportedLanguageError):
        Pipeline(SphinxEngine(), Settings(engine="sphinx")).run(samples / "sample.mp3", language="fr")
