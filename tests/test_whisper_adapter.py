"""The Whisper adapter, tested without downloading model weights.

We build faster-whisper's *real* Segment/Word/TranscriptionInfo objects and feed
them through the adapter, so a renamed field in a new faster-whisper release
fails this test instead of failing in production.
"""

import math

import pytest

fw = pytest.importorskip("faster_whisper.transcribe")

from transcriber.engines.whisper import WhisperEngine  # noqa: E402


def fw_segment(start, end, text, avg_logprob=-0.2, no_speech_prob=0.01, words=None):
    return fw.Segment(id=0, seek=0, start=start, end=end, text=text, tokens=[], avg_logprob=avg_logprob,
                      compression_ratio=1.2, no_speech_prob=no_speech_prob, words=words, temperature=0.0)


class FakeModel:
    def __init__(self, segments):
        self.segments = segments
        self.kwargs = None

    def transcribe(self, path, **kwargs):
        self.kwargs = kwargs
        info = fw.TranscriptionInfo(language="en", language_probability=0.98, duration=5.0,
                                    duration_after_vad=4.0, all_language_probs=None,
                                    transcription_options=None, vad_options=None)
        return iter(self.segments), info


def make_engine(segments):
    engine = WhisperEngine.__new__(WhisperEngine)  # skip __init__: no model download
    engine.model_name = "fake"
    engine._model = FakeModel(segments)
    return engine


def test_maps_segments_words_and_confidence(tmp_path):
    words = [fw.Word(start=0.0, end=0.4, word=" Hello", probability=0.99),
             fw.Word(start=0.5, end=0.9, word=" world.", probability=0.95)]
    engine = make_engine([fw_segment(0.0, 0.9, " Hello world. ", words=words)])

    out = engine.transcribe(tmp_path / "x.wav", language=None)

    assert out.language == "en" and out.language_probability == 0.98
    [seg] = out.segments
    assert seg.text == "Hello world."
    assert seg.confidence == pytest.approx(math.exp(-0.2), abs=1e-3)
    assert [(w.text, w.start, w.confidence) for w in seg.words] == [("Hello", 0.0, 0.99),
                                                                     ("world.", 0.5, 0.95)]
    assert engine._model.kwargs["vad_filter"] is True and engine._model.kwargs["word_timestamps"] is True


def test_drops_probable_hallucinations_on_silence(tmp_path):
    engine = make_engine([
        fw_segment(0.0, 2.0, " Real speech."),
        fw_segment(2.0, 4.0, " Thanks for watching!", avg_logprob=-1.5, no_speech_prob=0.9),
    ])
    out = engine.transcribe(tmp_path / "x.wav")
    assert [s.text for s in out.segments] == ["Real speech."]
