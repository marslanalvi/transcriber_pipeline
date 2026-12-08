"""REST API (FastAPI). Interactive docs at /docs once the server is running.

Transcription takes anywhere from seconds to tens of minutes, far longer than
an HTTP request should stay open. So the API is asynchronous:

    POST /v1/transcriptions                       upload -> 202 Accepted + job id
    GET  /v1/transcriptions/{id}                  status, progress, result when done
    GET  /v1/transcriptions/{id}/transcript?format=srt|vtt|txt|json
    GET  /healthz

Clients poll the status URL (or, in production, register a webhook).
"""

from __future__ import annotations

import re
import uuid
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Literal

from fastapi import FastAPI, File, Form, Header, HTTPException, Request, UploadFile
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import JSONResponse, Response
from pydantic import BaseModel

from . import __version__, audio
from .config import Settings
from .engines import create_engine
from .engines.base import Engine
from .formatters import FORMATS, render
from .jobs import JobManager, QueueFullError
from .models import TranscriptionResult
from .pipeline import Pipeline

_LANGUAGE = re.compile(r"^[a-z]{2,3}$")


class JobView(BaseModel):
    id: str
    status: str
    filename: str
    duration: float | None
    progress: float
    attempts: int
    error: str | None
    created_at: float
    updated_at: float
    links: dict[str, str]
    result: TranscriptionResult | None = None


def create_app(settings: Settings | None = None, engine: Engine | None = None) -> FastAPI:
    settings = settings or Settings()

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        audio.require_ffmpeg()
        pipeline = None
        if settings.workers > 0:
            # In-process workers: load the model once at startup, so we fail fast
            # if it is missing and never pay the load cost inside a request.
            # With WORKERS=0 the API stays light and `transcriber worker` does the work.
            pipeline = Pipeline(engine or create_engine(settings), settings)
        manager = JobManager(settings, pipeline)
        manager.start()
        app.state.manager = manager
        yield
        manager.stop()

    app = FastAPI(title="Transcription API", version=__version__, lifespan=lifespan)

    def view(job: dict, include_result: bool = False) -> JobView:
        manager: JobManager = app.state.manager
        base = f"/v1/transcriptions/{job['id']}"
        return JobView(
            **{k: job[k] for k in ("id", "status", "filename", "duration", "progress",
                                   "attempts", "error", "created_at", "updated_at")},
            links={"self": base, "transcript": f"{base}/transcript"},
            result=manager.load_result(job) if include_result else None,
        )

    @app.post("/v1/transcriptions", status_code=202, response_model=JobView,
              response_model_exclude_none=True)
    async def create_transcription(
        request: Request,
        file: UploadFile = File(..., description="Audio or video file"),
        language: str | None = Form(None, description="ISO 639-1 code; omit to auto-detect"),
        redact_pii: bool = Form(False),
        idempotency_key: str | None = Header(None, alias="Idempotency-Key"),
    ):
        manager: JobManager = request.app.state.manager

        # A client retrying after a timeout must not create a duplicate job.
        if idempotency_key and (existing := manager.store.get_by_idempotency_key(idempotency_key)):
            return JSONResponse(view(existing).model_dump(exclude_none=True), status_code=200)

        if language and not _LANGUAGE.match(language):
            raise HTTPException(422, "language must be an ISO 639 code such as 'en'")

        # Cheap checks first: reject before receiving/storing anything big.
        max_bytes = int(settings.max_upload_mb * 1024 * 1024)
        if int(request.headers.get("content-length") or 0) > max_bytes + 1024 * 1024:
            raise HTTPException(413, f"upload exceeds {settings.max_upload_mb:.0f} MB")
        if manager.is_full():
            raise HTTPException(503, "server busy, try again later", headers={"Retry-After": "30"})

        # Store the upload under a server-generated name (never trust client file names).
        suffix = Path(file.filename or "").suffix.lower()[:10]
        stored = manager.uploads_dir / f"{uuid.uuid4().hex}{suffix}"
        await run_in_threadpool(_save_upload, file, stored, max_bytes)

        # Validate the *content* now, so the client gets a clear 4xx immediately
        # rather than a job that fails a minute later.
        try:
            info = await run_in_threadpool(audio.probe, stored)
            audio.validate(info, settings.max_duration_seconds, settings.max_upload_mb)
        except audio.AudioTooLargeError as exc:
            stored.unlink(missing_ok=True)
            raise HTTPException(413, str(exc).replace(stored.name, file.filename or "upload")) from None
        except audio.AudioError as exc:
            stored.unlink(missing_ok=True)
            raise HTTPException(415, str(exc).replace(stored.name, file.filename or "upload")) from None

        try:
            job = manager.submit(stored, file.filename or stored.name, language, redact_pii,
                                 info.duration, idempotency_key)
        except QueueFullError:
            stored.unlink(missing_ok=True)
            raise HTTPException(503, "server busy, try again later",
                                headers={"Retry-After": "30"}) from None

        return JSONResponse(view(job).model_dump(exclude_none=True), status_code=202,
                            headers={"Location": f"/v1/transcriptions/{job['id']}"})

    @app.get("/v1/transcriptions/{job_id}", response_model=JobView, response_model_exclude_none=True)
    async def get_transcription(job_id: str):
        job = app.state.manager.store.get(job_id)
        if job is None:
            raise HTTPException(404, "job not found")
        return view(job, include_result=True)

    @app.get("/v1/transcriptions/{job_id}/transcript")
    async def get_transcript(job_id: str, format: Literal["json", "srt", "vtt", "txt"] = "json"):
        manager: JobManager = app.state.manager
        job = manager.store.get(job_id)
        if job is None:
            raise HTTPException(404, "job not found")
        result = manager.load_result(job)
        if result is None:
            raise HTTPException(409, f"transcript not ready (status: {job['status']})")
        _, media_type = FORMATS[format]
        stem = Path(job["filename"]).stem or "transcript"
        return Response(
            render(result, format), media_type=media_type,
            headers={"Content-Disposition": f'inline; filename="{stem}.{format}"'},
        )

    @app.get("/healthz")
    async def health():
        manager: JobManager = app.state.manager
        return {
            "status": "ok",
            "engine": manager.pipeline.engine.name if manager.pipeline else settings.engine,
            "in_process_workers": settings.workers,
            "queued": manager.store.count("queued"),
            "processing": manager.store.count("processing"),
        }

    return app


def _save_upload(file: UploadFile, dest: Path, max_bytes: int) -> None:
    """Stream the upload to disk in 1 MB blocks, enforcing the size limit as we go."""
    written = 0
    with dest.open("wb") as out:
        while block := file.file.read(1024 * 1024):
            written += len(block)
            if written > max_bytes:
                out.close()
                dest.unlink(missing_ok=True)
                raise HTTPException(413, f"upload exceeds {max_bytes // (1024 * 1024)} MB")
            out.write(block)
    if written == 0:
        dest.unlink(missing_ok=True)
        raise HTTPException(400, "empty upload")
