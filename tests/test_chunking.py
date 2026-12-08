import math

import pytest

from transcriber import audio
from transcriber.chunking import Chunk, detect_silences, extract_chunk, plan_chunks, to_absolute
from transcriber.models import Segment, Word


def test_short_audio_is_a_single_chunk():
    chunks = plan_chunks(duration=35, silences=[], target=30)  # within the 20% tolerance
    assert chunks == [Chunk(0, 0.0, 35, 0.0, math.inf)]


def test_cuts_in_the_middle_of_pauses_without_overlap():
    silences = [(27.0, 28.0), (55.0, 57.0), (84.0, 85.0)]
    chunks = plan_chunks(duration=100, silences=silences, target=30)
    assert [c.keep_until for c in chunks[:-1]] == [27.5, 56.0, 84.5]
    for left, right in zip(chunks, chunks[1:]):
        assert left.end == right.start == left.keep_until == right.keep_from  # no overlap needed
    assert chunks[-1].end == 100


def test_prefers_the_longest_pause_in_the_window():
    # Both pauses are inside the search window before t=30; the longer one wins.
    chunks = plan_chunks(duration=60, silences=[(24.0, 26.0), (28.5, 29.0)], target=30)
    assert chunks[0].keep_until == 25.0


def test_hard_cut_with_overlap_when_there_is_no_pause():
    chunks = plan_chunks(duration=100, silences=[], target=30, overlap=2.0)
    assert [c.keep_until for c in chunks[:-1]] == [30, 60, 90]
    assert chunks[0].end == 32 and chunks[1].start == 28  # 2 s shared on each side
    assert chunks[-1].end == 100 and chunks[-1].keep_until == math.inf


def test_overlap_produces_no_duplicate_or_missing_words():
    """A sentence spanning a hard cut is heard by both chunks but kept exactly once."""
    a = Chunk(0, start=0.0, end=32.0, keep_from=0.0, keep_until=30.0)
    b = Chunk(1, start=28.0, end=60.0, keep_from=30.0, keep_until=math.inf)

    def segment(chunk_start, chunk_end, first, last):  # one word per second, chunk-relative times
        words = [Word(start=t - chunk_start, end=t - chunk_start + 0.8, text=f"w{t}")
                 for t in range(first, last)]
        return Segment(start=words[0].start, end=words[-1].end,
                       text=" ".join(w.text for w in words), words=words)

    # Chunk A hears seconds 0..31, chunk B hears 28..59; one segment straddles the cut in each.
    from_a = to_absolute(a, [segment(0, 32, 0, 20), segment(0, 32, 20, 32)])
    from_b = to_absolute(b, [segment(28, 60, 28, 40), segment(28, 60, 40, 60)])
    words = [w.text for s in from_a + from_b for w in s.words]
    assert words == [f"w{t}" for t in range(60)]
    straddler = from_a[1]
    assert straddler.text.endswith("w29") and straddler.end == pytest.approx(29.8)


def test_segment_without_words_is_kept_by_midpoint():
    a = Chunk(0, 0.0, 32.0, 0.0, 30.0)
    kept = to_absolute(a, [Segment(start=27, end=32, text="mostly mine"),
                           Segment(start=29, end=32, text="mostly theirs")])
    assert [s.text for s in kept] == ["mostly mine"]


def test_detect_silences_finds_the_gap(tone_with_gap):
    silences = detect_silences(tone_with_gap)
    assert len(silences) == 1
    start, end = silences[0]
    assert start == pytest.approx(2.0, abs=0.1) and end == pytest.approx(3.5, abs=0.1)


def test_extract_chunk_is_sample_accurate(tone_no_silence, tmp_path):
    piece = extract_chunk(tone_no_silence, Chunk(0, 10.0, 22.5, 10.0, 22.5), tmp_path / "piece.wav")
    assert audio.wav_duration(piece) == pytest.approx(12.5, abs=1 / 16000)
