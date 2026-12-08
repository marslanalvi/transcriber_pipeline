import shutil
import threading
import time

import pytest

from transcriber.config import Settings
from transcriber.engines.mock import MockEngine
from transcriber.jobs import COMPLETED, FAILED, PROCESSING, QUEUED, JobManager, Worker
from transcriber.pipeline import Pipeline


@pytest.fixture
def settings(tmp_path):
    return Settings(engine="mock", data_dir=tmp_path / "data", workers=0, max_attempts=3,
                    retry_base_delay=0.01, lease_seconds=60)


def submit(manager, samples, name="sample.mp3"):
    upload = manager.uploads_dir / name
    shutil.copy(samples / name, upload)
    return manager.submit(upload, name, language=None, redact_pii=False, duration=11.0)


def run_until_idle(worker, store, job_id, timeout=20):
    deadline = time.time() + timeout
    while time.time() < deadline:
        job = store.claim_next(worker.id)
        if job:
            worker.process(job)
        current = store.get(job_id)
        if current["status"] in (COMPLETED, FAILED):
            return current
        time.sleep(0.02)
    raise AssertionError("job did not finish")


def test_transient_failure_is_retried_with_backoff(settings, samples):
    manager = JobManager(settings)
    job = submit(manager, samples)
    engine = MockEngine(fail_on_calls={1})
    worker = Worker(Pipeline(engine, settings), settings, manager.store, manager.layout)

    final = run_until_idle(worker, manager.store, job["id"])
    assert final["status"] == COMPLETED and final["attempts"] == 2
    assert manager.load_result(final).segments


def test_gives_up_after_max_attempts(settings, samples):
    manager = JobManager(settings)
    job = submit(manager, samples)
    worker = Worker(Pipeline(MockEngine(fail_on_calls={1, 2, 3}), settings), settings,
                    manager.store, manager.layout)

    final = run_until_idle(worker, manager.store, job["id"])
    assert final["status"] == FAILED and final["attempts"] == 3
    assert "failed after 3 attempts" in final["error"]


def test_bad_input_fails_immediately_without_retry(settings, samples):
    manager = JobManager(settings)
    job = submit(manager, samples, name="not_audio.mp3")
    worker = Worker(Pipeline(MockEngine(), settings), settings, manager.store, manager.layout)

    final = run_until_idle(worker, manager.store, job["id"])
    assert final["status"] == FAILED and final["attempts"] == 1


def test_a_job_is_claimed_by_only_one_worker(settings, samples):
    manager = JobManager(settings)
    submit(manager, samples)
    claims = []
    barrier = threading.Barrier(8)

    def claim(n):
        barrier.wait()
        claims.append(manager.store.claim_next(f"w{n}"))

    threads = [threading.Thread(target=claim, args=(n,)) for n in range(8)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert len([c for c in claims if c]) == 1


def test_expired_lease_is_recovered_and_fencing_blocks_the_old_worker(settings, samples):
    manager = JobManager(settings)
    store = manager.store
    job = submit(manager, samples)
    assert store.claim_next("dead-worker")["status"] == PROCESSING

    store.update(job["id"], heartbeat_at=time.time() - 120)  # worker died two minutes ago
    assert store.reap_expired(lease_seconds=60, max_attempts=3) == (1, 0)
    assert store.get(job["id"])["status"] == QUEUED

    assert store.claim_next("new-worker")["worker_id"] == "new-worker"
    # The "dead" worker wakes up and tries to finish: its write is rejected.
    assert store.update(job["id"], owner="dead-worker", status=COMPLETED) is False
    assert store.get(job["id"])["status"] == PROCESSING


def test_poison_pill_job_fails_after_max_attempts(settings, samples):
    manager = JobManager(settings)
    job = submit(manager, samples)
    manager.store.update(job["id"], status=PROCESSING, attempts=3, heartbeat_at=time.time() - 120)
    assert manager.store.reap_expired(lease_seconds=60, max_attempts=3) == (0, 1)
    assert manager.store.get(job["id"])["status"] == FAILED
