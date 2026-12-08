"""Asynchronous jobs: a persistent queue, workers, retries and crash recovery.

Design: the database table *is* the queue.

* Submitting a job = inserting a row with status 'queued'. Nothing lives only in
  memory, so a crash or restart cannot lose a job.
* A worker *claims* the oldest runnable job with one atomic transaction
  (queued -> processing). Two workers, even in different processes, can never
  take the same job. In production this is Postgres `SELECT ... FOR UPDATE SKIP
  LOCKED`, or a message queue's visibility timeout.
* While processing, the worker sends a heartbeat every few seconds. That is its
  *lease* on the job. If the worker dies (OOM-kill, segfault, machine lost), the
  heartbeat stops, the lease expires, and any other worker puts the job back in
  the queue. Because the pipeline checkpoints every chunk, the retry resumes
  where the dead worker stopped.
* Errors: transient -> back to 'queued' with `not_before` = now + exponential
  backoff with jitter, up to MAX_ATTEMPTS. Permanent (bad input) -> 'failed' at once.
  A job that keeps killing its worker ("poison pill") also fails after MAX_ATTEMPTS.

    queued --claim--> processing --ok--> completed
      ^                   |
      +--transient error--+--permanent error / out of attempts--> failed
      +--lease expired----+

Two ways to run workers, same code:
* in-process threads inside the API (`transcriber serve`): simplest, one command;
* separate processes (`transcriber serve --workers 0` + `transcriber worker`):
  API and workers scale independently and a crashing model cannot take the API down.
"""

from __future__ import annotations

import logging
import os
import random
import shutil
import socket
import sqlite3
import threading
import time
import uuid
from pathlib import Path
from typing import Any

from .config import Settings
from .errors import PermanentError
from .models import TranscriptionResult
from .pipeline import Pipeline

log = logging.getLogger("transcriber.jobs")

QUEUED, PROCESSING, COMPLETED, FAILED = "queued", "processing", "completed", "failed"

_SCHEMA = """
CREATE TABLE IF NOT EXISTS jobs (
    id              TEXT PRIMARY KEY,
    status          TEXT NOT NULL,
    filename        TEXT NOT NULL,
    upload_path     TEXT NOT NULL,
    language        TEXT,
    redact_pii      INTEGER NOT NULL DEFAULT 0,
    idempotency_key TEXT UNIQUE,
    duration        REAL,
    attempts        INTEGER NOT NULL DEFAULT 0,
    progress        REAL NOT NULL DEFAULT 0,
    error           TEXT,
    result_path     TEXT,
    not_before      REAL NOT NULL DEFAULT 0,
    worker_id       TEXT,
    heartbeat_at    REAL,
    created_at      REAL NOT NULL,
    updated_at      REAL NOT NULL
);
CREATE INDEX IF NOT EXISTS jobs_runnable ON jobs (status, not_before, created_at);
"""


class QueueFullError(Exception):
    pass


class Layout:
    """Where things live under DATA_DIR. (Production: object storage + a database.)"""

    def __init__(self, data_dir: Path) -> None:
        self.root = Path(data_dir)
        self.db = self.root / "jobs.db"
        self.uploads = self.root / "uploads"   # original files, as received
        self.work = self.root / "work"         # normalised WAV + chunk checkpoints, per job
        self.results = self.root / "results"   # final transcripts (JSON)
        for d in (self.uploads, self.work, self.results):
            d.mkdir(parents=True, exist_ok=True)


class JobStore:
    """SQLite wrapper. WAL mode lets the API read while workers write."""

    def __init__(self, db_path: Path) -> None:
        db_path.parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(db_path, check_same_thread=False, isolation_level=None, timeout=30)
        self._conn.row_factory = sqlite3.Row
        self._conn.execute("PRAGMA journal_mode=WAL")
        self._conn.executescript(_SCHEMA)
        self._lock = threading.Lock()

    def create(self, **fields: Any) -> dict:
        now = time.time()
        row = {"id": uuid.uuid4().hex, "status": QUEUED, "created_at": now, "updated_at": now, **fields}
        cols, marks = ", ".join(row), ", ".join("?" for _ in row)
        with self._lock:
            self._conn.execute(f"INSERT INTO jobs ({cols}) VALUES ({marks})", tuple(row.values()))
        return self.get(row["id"])

    def get(self, job_id: str) -> dict | None:
        with self._lock:
            row = self._conn.execute("SELECT * FROM jobs WHERE id = ?", (job_id,)).fetchone()
        return dict(row) if row else None

    def get_by_idempotency_key(self, key: str) -> dict | None:
        with self._lock:
            row = self._conn.execute("SELECT * FROM jobs WHERE idempotency_key = ?", (key,)).fetchone()
        return dict(row) if row else None

    def count(self, status: str) -> int:
        with self._lock:
            return self._conn.execute("SELECT COUNT(*) FROM jobs WHERE status = ?", (status,)).fetchone()[0]

    def update(self, job_id: str, owner: str | None = None, **fields: Any) -> bool:
        """Update a job. With `owner`, only if that worker still holds the job.

        The owner check is a fencing token: a worker that lost its lease (it was
        presumed dead and the job re-assigned) cannot overwrite the new owner's state.
        """
        fields["updated_at"] = time.time()
        sets = ", ".join(f"{k} = ?" for k in fields)
        sql, params = f"UPDATE jobs SET {sets} WHERE id = ?", [*fields.values(), job_id]
        if owner is not None:
            sql += " AND worker_id = ? AND status = ?"
            params += [owner, PROCESSING]
        with self._lock:
            return self._conn.execute(sql, params).rowcount == 1

    def claim_next(self, worker_id: str) -> dict | None:
        """Atomically move the oldest runnable job from queued to processing."""
        now = time.time()
        with self._lock:
            self._conn.execute("BEGIN IMMEDIATE")  # write lock: safe across processes too
            try:
                row = self._conn.execute(
                    "SELECT id FROM jobs WHERE status = ? AND not_before <= ? ORDER BY created_at LIMIT 1",
                    (QUEUED, now),
                ).fetchone()
                if row is not None:
                    self._conn.execute(
                        "UPDATE jobs SET status = ?, attempts = attempts + 1, worker_id = ?, "
                        "heartbeat_at = ?, updated_at = ? WHERE id = ?",
                        (PROCESSING, worker_id, now, now, row["id"]),
                    )
                self._conn.execute("COMMIT")
            except Exception:
                self._conn.execute("ROLLBACK")
                raise
        return self.get(row["id"]) if row else None

    def heartbeat(self, job_id: str, worker_id: str) -> bool:
        with self._lock:
            cur = self._conn.execute(
                "UPDATE jobs SET heartbeat_at = ? WHERE id = ? AND worker_id = ? AND status = ?",
                (time.time(), job_id, worker_id, PROCESSING),
            )
        return cur.rowcount == 1

    def reap_expired(self, lease_seconds: float, max_attempts: int) -> tuple[int, int]:
        """Recover jobs whose worker stopped sending heartbeats. Returns (requeued, failed)."""
        cutoff, now = time.time() - lease_seconds, time.time()
        with self._lock:
            self._conn.execute("BEGIN IMMEDIATE")
            try:
                failed = self._conn.execute(
                    "UPDATE jobs SET status = ?, error = 'worker stopped responding on every attempt', "
                    "updated_at = ? WHERE status = ? AND heartbeat_at < ? AND attempts >= ?",
                    (FAILED, now, PROCESSING, cutoff, max_attempts),
                ).rowcount
                requeued = self._conn.execute(
                    "UPDATE jobs SET status = ?, error = 'worker stopped responding; retrying', "
                    "updated_at = ? WHERE status = ? AND heartbeat_at < ?",
                    (QUEUED, now, PROCESSING, cutoff),
                ).rowcount
                self._conn.execute("COMMIT")
            except Exception:
                self._conn.execute("ROLLBACK")
                raise
        return requeued, failed

    def close(self) -> None:
        self._conn.close()


class Worker:
    """Claims jobs and runs them through the pipeline. Run several, in threads or processes."""

    def __init__(self, pipeline: Pipeline, settings: Settings, store: JobStore, layout: Layout,
                 name: str | None = None) -> None:
        self.pipeline = pipeline
        self.settings = settings
        self.store = store
        self.layout = layout
        self.id = name or f"{socket.gethostname()}:{os.getpid()}:{uuid.uuid4().hex[:6]}"

    def run(self, stop: threading.Event, wake: threading.Event | None = None) -> None:
        last_reap = 0.0
        while not stop.is_set():
            if time.monotonic() - last_reap > min(5.0, self.settings.lease_seconds / 2):
                requeued, failed = self.store.reap_expired(self.settings.lease_seconds,
                                                           self.settings.max_attempts)
                if requeued or failed:
                    log.warning("recovered %d job(s) from dead workers, %d failed", requeued, failed)
                last_reap = time.monotonic()

            job = self.store.claim_next(self.id)
            if job is None:
                waiter = wake or stop
                waiter.wait(timeout=0.5)
                if wake is not None:
                    wake.clear()
                continue
            self.process(job)

    def process(self, job: dict) -> None:
        job_id = job["id"]
        workdir = self.layout.work / job_id
        log.info("job %s: attempt %d on %s", job_id, job["attempts"], self.id)

        done = threading.Event()
        beat = threading.Thread(target=self._heartbeat, args=(job_id, done), daemon=True)
        beat.start()
        try:
            result = self.pipeline.run(
                Path(job["upload_path"]),
                workdir=workdir,
                language=job["language"],
                redact_pii=bool(job["redact_pii"]),
                on_progress=lambda n, total: self.store.update(job_id, owner=self.id,
                                                               progress=round(n / total, 3)),
            )
        except PermanentError as exc:
            log.info("job %s: failed permanently: %s", job_id, exc)
            self.store.update(job_id, owner=self.id, status=FAILED, error=str(exc))
            shutil.rmtree(workdir, ignore_errors=True)
            return
        except Exception as exc:  # anything else is presumed transient
            self._retry_or_fail(job, exc)
            return
        finally:
            done.set()

        # Write the result first, then flip the status: a reader never sees
        # 'completed' without a result file behind it.
        result_path = self.layout.results / f"{job_id}.json"
        tmp = result_path.with_suffix(".tmp")
        tmp.write_text(result.model_dump_json())
        tmp.replace(result_path)
        if self.store.update(job_id, owner=self.id, status=COMPLETED, progress=1.0, error=None,
                             result_path=str(result_path)):
            shutil.rmtree(workdir, ignore_errors=True)  # checkpoints no longer needed
            log.info("job %s: completed", job_id)
        else:
            log.warning("job %s: lost the lease before finishing; another worker owns it", job_id)

    def _heartbeat(self, job_id: str, done: threading.Event) -> None:
        interval = self.settings.lease_seconds / 4
        while not done.wait(interval):
            self.store.heartbeat(job_id, self.id)

    def _retry_or_fail(self, job: dict, exc: Exception) -> None:
        attempt = job["attempts"]
        if attempt >= self.settings.max_attempts:
            log.error("job %s: giving up after %d attempts: %s", job["id"], attempt, exc)
            # Keep the working directory: checkpoints help debugging and a manual re-run.
            self.store.update(job["id"], owner=self.id, status=FAILED,
                              error=f"failed after {attempt} attempts: {exc}")
            return
        # Exponential backoff with jitter, so a burst of failures doesn't retry in lock-step.
        delay = self.settings.retry_base_delay * (2 ** (attempt - 1)) * random.uniform(0.8, 1.2)
        log.warning("job %s: attempt %d failed (%s); retrying in %.1fs", job["id"], attempt, exc, delay)
        self.store.update(job["id"], owner=self.id, status=QUEUED, not_before=time.time() + delay,
                          error=f"attempt {attempt} failed: {exc}; retrying")


class JobManager:
    """What the API talks to: submit jobs, read their state, optionally host worker threads."""

    def __init__(self, settings: Settings, pipeline: Pipeline | None = None) -> None:
        self.settings = settings
        self.pipeline = pipeline
        self.layout = Layout(settings.data_dir)
        self.store = JobStore(self.layout.db)
        self._wake = threading.Event()
        self._stop = threading.Event()
        self._threads: list[threading.Thread] = []

    @property
    def uploads_dir(self) -> Path:
        return self.layout.uploads

    def start(self) -> None:
        """Start in-process worker threads (skipped when WORKERS=0 or no pipeline)."""
        if self.pipeline is None:
            return
        for n in range(self.settings.workers):
            worker = Worker(self.pipeline, self.settings, self.store, self.layout,
                            name=f"{socket.gethostname()}:{os.getpid()}:t{n}")
            thread = threading.Thread(target=worker.run, args=(self._stop, self._wake),
                                      name=f"worker-{n}", daemon=True)
            thread.start()
            self._threads.append(thread)

    def stop(self, timeout: float = 10.0) -> None:
        self._stop.set()
        self._wake.set()
        for thread in self._threads:
            thread.join(timeout)
        self.store.close()

    def is_full(self) -> bool:
        return self.store.count(QUEUED) >= self.settings.queue_size

    def submit(self, upload_path: Path, filename: str, language: str | None,
               redact_pii: bool, duration: float, idempotency_key: str | None = None) -> dict:
        if self.is_full():
            raise QueueFullError("too many queued jobs")
        job = self.store.create(
            filename=filename, upload_path=str(upload_path), language=language,
            redact_pii=int(redact_pii), duration=duration, idempotency_key=idempotency_key,
        )
        self._wake.set()  # nudge an idle in-process worker instead of waiting for its next poll
        return job

    def load_result(self, job: dict) -> TranscriptionResult | None:
        if job["status"] != COMPLETED or not job["result_path"]:
            return None
        return TranscriptionResult.model_validate_json(Path(job["result_path"]).read_text())


def run_worker_process(settings: Settings, threads: int) -> None:
    """Entry point for `transcriber worker`: a standalone worker process."""
    import signal

    from .engines import create_engine

    engine = create_engine(settings)  # model loaded once, shared by this process's threads
    pipeline = Pipeline(engine, settings)
    layout = Layout(settings.data_dir)
    store = JobStore(layout.db)
    stop = threading.Event()

    # Graceful shutdown: stop claiming new jobs. A job cut off mid-way is
    # recovered by another worker when its lease expires, resuming from checkpoints.
    for sig in (signal.SIGINT, signal.SIGTERM):
        signal.signal(sig, lambda *_: stop.set())

    pool = [threading.Thread(target=Worker(pipeline, settings, store, layout).run, args=(stop,), daemon=True)
            for _ in range(threads)]
    for thread in pool:
        thread.start()
    log.info("worker process %d: %d thread(s), engine=%s", os.getpid(), threads, engine.name)
    while not stop.is_set():
        stop.wait(1.0)
    log.info("shutting down: no new jobs will be claimed")
    for thread in pool:
        thread.join(timeout=2)
    busy = sum(thread.is_alive() for thread in pool)
    if busy:
        # Don't close the database under a running job; just exit. Its heartbeat
        # stops with the process, so another worker resumes it once the lease expires.
        log.warning("%d job(s) interrupted; another worker will resume them after the lease "
                    "expires (%.0fs)", busy, settings.lease_seconds)
        return
    store.close()
