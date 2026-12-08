from transcriber.formatters import render, timestamp
from transcriber.models import AudioInfo, Segment, TranscriptionResult
from transcriber.postprocess import clean_text, postprocess, redact


def seg(start, end, text, confidence=0.9):
    return Segment(start=start, end=end, text=text, confidence=confidence)


def test_clean_text():
    assert clean_text("  hello   world  ,  how are   you ? ") == "hello world, how are you?"


def test_drops_empty_segments_sorts_and_renumbers():
    out = postprocess([seg(5, 6, "second"), seg(0, 1, "   "), seg(1, 2, "first")])
    assert [(s.id, s.text) for s in out] == [(0, "first"), (1, "second")]


def test_flags_low_confidence_instead_of_dropping():
    out = postprocess([seg(0, 1, "clear", 0.9), seg(1, 2, "mumbled", 0.2)], low_confidence_threshold=0.5)
    assert out[0].flags == [] and out[1].flags == ["low_confidence"]


def test_collapses_repetition_loops_but_keeps_genuine_repeats():
    loop = [seg(i, i + 1, "Thank you.") for i in range(5)]
    out = postprocess(loop)
    assert len(out) == 1 and out[0].end == 5 and "repetition_collapsed" in out[0].flags

    twice = postprocess([seg(0, 1, "Yes."), seg(1, 2, "yes")])
    assert len(twice) == 2  # two in a row is normal speech


def test_pii_redaction():
    text, hits = redact("Mail jane.doe@example.com or call +1 415 555 0134, card 4111 1111 1111 1111.")
    assert hits == 3
    assert text == "Mail [EMAIL] or call [PHONE], card [CARD_NUMBER]."

    out = postprocess([seg(0, 3, "call 0300 1234567 now")], redact_pii=True)
    assert out[0].text == "call [PHONE] now"
    assert out[0].words is None and "redacted" in out[0].flags


def _result(segments):
    info = AudioInfo(filename="a.wav", container="wav", codec="pcm", duration=10, sample_rate=16000,
                     channels=1, size_bytes=1)
    return TranscriptionResult(text="", language="en", duration=10, segments=segments, audio=info,
                               engine="mock", model="mock", chunks=1, word_count=0,
                               processing_seconds=0)


def test_timestamp_format():
    assert timestamp(3661.5) == "01:01:01,500"
    assert timestamp(0.0004, ".") == "00:00:00.000"


def test_subtitle_and_text_formats():
    result = _result([seg(0, 1.5, "Hello there."), seg(1.6, 3, "General."), seg(6, 7, "New topic.")])
    assert render(result, "srt").startswith("1\n00:00:00,000 --> 00:00:01,500\nHello there.\n")
    assert render(result, "vtt").startswith("WEBVTT\n\n00:00:00.000 --> 00:00:01.500\n")
    # A pause of 2 s or more starts a new paragraph.
    assert render(result, "txt") == "Hello there. General.\n\nNew topic.\n"
