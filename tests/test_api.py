import time

import pytest
from fastapi.testclient import TestClient

from transcriber.api import create_app
from transcriber.config import Settings
from transcriber.engines.mock import MockEngine


def make_client(tmp_path, **overrides):
    options = {"engine": "mock", "data_dir": tmp_path / "data", "workers": 2,
               "retry_base_delay": 0.01, **overrides}
    settings = Settings(**options)
    return TestClient(create_app(settings, engine=MockEngine()))


def upload(client, path, **data):
    headers = data.pop("headers", {})
    with open(path, "rb") as f:
        return client.post("/v1/transcriptions", files={"file": (path.name, f)}, data=data, headers=headers)


def wait_for(client, job_id, timeout=20):
    deadline = time.time() + timeout
    while time.time() < deadline:
        body = client.get(f"/v1/transcriptions/{job_id}").json()
        if body["status"] in ("completed", "failed"):
            return body
        time.sleep(0.05)
    raise AssertionError("job did not finish")


def test_upload_poll_and_download(tmp_path, samples):
    with make_client(tmp_path) as client:
        r = upload(client, samples / "sample.m4a")
        assert r.status_code == 202
        job = r.json()
        assert job["status"] == "queued" and r.headers["location"] == f"/v1/transcriptions/{job['id']}"

        done = wait_for(client, job["id"])
        assert done["status"] == "completed" and done["progress"] == 1.0
        assert done["result"]["segments"][0]["start"] == 0.0
        assert done["result"]["audio"]["codec"] == "aac"

        srt = client.get(f"/v1/transcriptions/{job['id']}/transcript", params={"format": "srt"})
        assert srt.status_code == 200 and srt.headers["content-type"].startswith("application/x-subrip")
        assert srt.text.startswith("1\n00:00:00,000 --> ")
        vtt = client.get(f"/v1/transcriptions/{job['id']}/transcript", params={"format": "vtt"})
        assert vtt.text.startswith("WEBVTT")


@pytest.mark.parametrize("name, code", [("not_audio.mp3", 415), ("video_no_audio.mp4", 415)])
def test_bad_files_are_rejected_at_upload(tmp_path, samples, name, code):
    with make_client(tmp_path) as client:
        r = upload(client, samples / name)
        assert r.status_code == code
        assert name in r.json()["detail"]


def test_input_validation(tmp_path, samples):
    with make_client(tmp_path) as client:
        assert upload(client, samples / "sample.mp3", language="english").status_code == 422
        assert client.get("/v1/transcriptions/nope").status_code == 404
        assert client.get("/v1/transcriptions/nope/transcript").status_code == 404


def test_too_long_audio_is_rejected(tmp_path, samples):
    with make_client(tmp_path, max_duration_seconds=5) as client:
        assert upload(client, samples / "sample.mp3").status_code == 413


def test_transcript_not_ready_yet(tmp_path, samples):
    with make_client(tmp_path, workers=0) as client:  # API only: nothing processes the job
        job = upload(client, samples / "sample.mp3").json()
        r = client.get(f"/v1/transcriptions/{job['id']}/transcript")
        assert r.status_code == 409 and "queued" in r.json()["detail"]


def test_idempotency_key_prevents_duplicate_jobs(tmp_path, samples):
    with make_client(tmp_path, workers=0) as client:
        first = upload(client, samples / "sample.mp3", headers={"Idempotency-Key": "abc"})
        again = upload(client, samples / "sample.mp3", headers={"Idempotency-Key": "abc"})
        assert first.status_code == 202 and again.status_code == 200
        assert first.json()["id"] == again.json()["id"]


def test_backpressure_when_queue_is_full(tmp_path, samples):
    with make_client(tmp_path, workers=0, queue_size=1) as client:
        assert upload(client, samples / "sample.mp3").status_code == 202
        busy = upload(client, samples / "sample.mp3")
        assert busy.status_code == 503 and busy.headers["retry-after"] == "30"


def test_concurrent_uploads_all_complete(tmp_path, samples):
    with make_client(tmp_path) as client:
        ids = [upload(client, samples / n).json()["id"]
               for n in ("sample.wav", "sample.mp3", "sample.flac", "sample.ogg", "sample.webm")]
        assert all(wait_for(client, i)["status"] == "completed" for i in ids)
        health = client.get("/healthz").json()
        assert health["status"] == "ok" and health["queued"] == 0
