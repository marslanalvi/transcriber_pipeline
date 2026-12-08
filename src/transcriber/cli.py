"""Command-line interface.

    transcriber transcribe samples/sample.mp3                  # JSON to stdout
    transcriber transcribe talk.m4a -f srt -o talk.srt         # subtitles to a file
    transcriber transcribe call.wav --engine sphinx -f txt     # offline engine
    transcriber serve --port 8000                              # REST API (+ worker threads)
    transcriber serve --workers 0 & transcriber worker         # API and workers as separate processes
"""

from __future__ import annotations

import argparse
import logging
import os
import sys
from pathlib import Path

from .config import Settings
from .engines import ENGINES, create_engine
from .errors import EngineUnavailableError, PermanentError
from .formatters import FORMATS, render
from .pipeline import Pipeline


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="transcriber", description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)

    t = sub.add_parser("transcribe", help="Transcribe one audio file")
    t.add_argument("file", type=Path, help="Audio (or video) file: wav, mp3, m4a, flac, ogg, webm ...")
    t.add_argument("-f", "--format", choices=list(FORMATS), default="json")
    t.add_argument("-o", "--output", type=Path, help="Write here instead of stdout")
    t.add_argument("--engine", choices=ENGINES, help="Overrides TRANSCRIBER_ENGINE (default: whisper)")
    t.add_argument("--model", help="Whisper model size, e.g. tiny, base, small, medium, large-v3")
    t.add_argument("--language", help="ISO code such as 'en'. Omit to auto-detect")
    t.add_argument("--chunk-seconds", type=float, help="Target chunk length for long audio")
    t.add_argument("--redact-pii", action="store_true", help="Mask emails, phone and card numbers")

    s = sub.add_parser("serve", help="Run the REST API")
    s.add_argument("--host", default="127.0.0.1")
    s.add_argument("--port", type=int, default=8000)
    s.add_argument("--workers", type=int,
                   help="Worker threads inside the API process (0 = API only). Overrides WORKERS")
    s.add_argument("--engine", choices=ENGINES, help="Overrides TRANSCRIBER_ENGINE")

    w = sub.add_parser("worker", help="Run a standalone worker process that pulls jobs from the queue")
    w.add_argument("--threads", type=int, default=1, help="Concurrent jobs in this process")
    w.add_argument("--engine", choices=ENGINES, help="Overrides TRANSCRIBER_ENGINE")

    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    if getattr(args, "engine", None):
        os.environ["TRANSCRIBER_ENGINE"] = args.engine
    if args.command == "serve":
        import uvicorn
        if args.workers is not None:
            os.environ["WORKERS"] = str(args.workers)
        uvicorn.run("transcriber.api:create_app", factory=True, host=args.host, port=args.port)
        return 0
    if args.command == "worker":
        from .jobs import run_worker_process
        run_worker_process(Settings(), threads=args.threads)
        return 0
    return _transcribe(args)


def _transcribe(args: argparse.Namespace) -> int:
    settings = Settings()
    if args.engine:
        settings.engine = args.engine
    if args.model:
        settings.whisper_model = args.model
    if args.chunk_seconds:
        settings.chunk_seconds = args.chunk_seconds

    def progress(done: int, total: int) -> None:
        print(f"\rtranscribing: chunk {done}/{total}", end="" if done < total else "\n",
              file=sys.stderr, flush=True)

    try:
        engine = create_engine(settings)
        result = Pipeline(engine, settings).run(
            args.file, language=args.language, redact_pii=args.redact_pii, on_progress=progress
        )
    except PermanentError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    except EngineUnavailableError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 3

    output = render(result, args.format)
    if args.output:
        args.output.write_text(output)
        print(f"wrote {args.output} ({result.duration:.1f}s audio, {len(result.segments)} segments, "
              f"{result.processing_seconds:.1f}s processing)", file=sys.stderr)
    else:
        print(output)
    return 0


if __name__ == "__main__":
    sys.exit(main())
