import wave

import pytest

from transcriber import audio

FORMATS = ["sample.wav", "sample.mp3", "sample.flac", "sample.ogg", "sample.m4a",
           "sample.webm", "sample_telephony.wav"]


@pytest.mark.parametrize("name", FORMATS)
def test_every_format_normalises_to_16k_mono_pcm(samples, tmp_path, name):
    info = audio.probe(samples / name)
    assert info.duration == pytest.approx(10.95, abs=0.1)

    out = audio.normalize(samples / name, tmp_path / "out.wav")
    with wave.open(str(out), "rb") as w:
        assert w.getframerate() == 16_000
        assert w.getnchannels() == 1
        assert w.getsampwidth() == 2
    assert audio.wav_duration(out) == pytest.approx(info.duration, abs=0.1)


def test_probe_reports_original_properties(samples):
    info = audio.probe(samples / "sample.wav")
    assert (info.sample_rate, info.channels, info.codec) == (44100, 2, "pcm_s16le")
    phone = audio.probe(samples / "sample_telephony.wav")
    assert (phone.sample_rate, phone.channels, phone.codec) == (8000, 1, "pcm_mulaw")


def test_rejects_file_that_is_not_audio(samples):
    with pytest.raises(audio.UnsupportedAudioError, match="not a readable media file"):
        audio.probe(samples / "not_audio.mp3")


def test_rejects_video_without_audio_track(samples):
    with pytest.raises(audio.UnsupportedAudioError, match="no audio track"):
        audio.probe(samples / "video_no_audio.mp4")


def test_rejects_empty_file(tmp_path):
    empty = tmp_path / "empty.wav"
    empty.touch()
    with pytest.raises(audio.UnsupportedAudioError, match="empty"):
        audio.probe(empty)


def test_rejects_playlist_formats(samples, tmp_path):
    """HLS/concat playlists can make ffmpeg read other files or URLs; the allowlist blocks them."""
    playlist = tmp_path / "evil.m3u8"
    playlist.write_text(f"#EXTM3U\n#EXTINF:10,\n{samples / 'sample.wav'}\n#EXT-X-ENDLIST\n")
    with pytest.raises(audio.UnsupportedAudioError):
        audio.probe(playlist)


def test_validate_limits(samples):
    info = audio.probe(samples / "sample.mp3")
    audio.validate(info, max_duration_seconds=60, max_size_mb=10)  # fine
    with pytest.raises(audio.AudioTooLargeError, match="limit"):
        audio.validate(info, max_duration_seconds=5, max_size_mb=10)
    with pytest.raises(audio.AudioTooLargeError, match="MB"):
        audio.validate(info, max_duration_seconds=60, max_size_mb=0.01)
