# Transcription Pipeline

A service that turns an audio file into a timestamped transcript, ready for downstream use.

- **Input:** any common audio (or video) format: WAV, MP3, M4A/AAC, FLAC, OGG, WebM/Opus, 8 kHz telephony WAV, and so on.
- **Output:** the full text, plus segments with start/end timestamps, word-level timestamps, confidence scores and quality flags, as JSON, SRT, WebVTT or plain text.
- **Two ways to use it:** a CLI for one-off files, and an asynchronous REST API with a persistent job queue, retries and crash recovery.
- **Speech-to-text:** [faster-whisper](https://github.com/SYSTRAN/faster-whisper) (Whisper on CTranslate2) by default, behind a small engine interface. PocketSphinx is included as a fully offline engine, and a mock engine is used for tests.

The focus is on the engineering around the model: input handling, long audio, failure handling and how it scales. The model itself is an off-the-shelf component that can be swapped.

---

## Contents

1. [Quick start](#quick-start)
2. [How it works](#how-it-works)
3. [Part 1: The transcription pipeline](#part-1-the-transcription-pipeline)
   - [Accepting an audio file](#1-accepting-an-audio-file)
   - [Transcribing speech to text](#2-transcribing-speech-to-text)
   - [Timestamps per segment](#3-timestamps-per-segment)
   - [How are different audio formats handled?](#4-how-are-different-audio-formats-handled)
   - [How are long audio files handled?](#5-how-are-long-audio-files-handled)
   - [Post-processing for downstream use](#6-post-processing-for-downstream-use)
4. [Part 2: System design](#part-2-system-design)
   - [How would you handle concurrent uploads?](#how-would-you-handle-concurrent-uploads)
   - [How would you store audio and transcripts?](#how-would-you-store-audio-and-transcripts)
   - [How do you retry or recover failed transcriptions?](#how-do-you-retry-or-recover-failed-transcriptions)
   - [How would you expose this as an API?](#how-would-you-expose-this-as-an-api)
   - [Production architecture](#production-architecture)
5. [Key decisions and trade-offs](#key-decisions-and-trade-offs)
6. [Testing](#testing)
7. [Limitations and next steps](#limitations-and-next-steps)
8. [Project layout](#project-layout)

---

## Quick start

**Requirements:** Python 3.10+ and `ffmpeg`/`ffprobe` on the PATH (`brew install ffmpeg`, `apt install ffmpeg`, or `choco install ffmpeg`).

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[all]"            # whisper + pocketsphinx engines + test tools

./scripts/make_samples.sh          # generates mock audio into ./samples (needs ffmpeg only)
```

### CLI

```bash
# JSON with segments and word timestamps (Whisper; downloads the model on first run)
transcriber transcribe samples/sample.mp3

# Subtitles, plain text, a bigger model, forced language, PII redaction
transcriber transcribe samples/meeting_long.mp3 -f srt -o meeting.srt
transcriber transcribe samples/sample.m4a -f txt --model small --language en
transcriber transcribe samples/sample_telephony.wav --redact-pii

# Fully offline engine (model ships inside the pip package)
transcriber transcribe samples/sample.webm --engine sphinx -f vtt
```

Exit codes: `0` success, `2` bad input (unsupported or corrupt file, unsupported language), `3` engine not available.

### REST API

```bash
transcriber serve --port 8000                  # API + 2 in-process worker threads
# or, API and workers as separate processes (how it would run in production):
transcriber serve --port 8000 --workers 0 &
transcriber worker --threads 1                 # start as many of these as you like

curl -F file=@samples/meeting_long.mp3 http://localhost:8000/v1/transcriptions
# -> 202 {"id": "f96d...", "status": "queued", "links": {...}}

curl http://localhost:8000/v1/transcriptions/f96d...                        # status, progress, result
curl "http://localhost:8000/v1/transcriptions/f96d.../transcript?format=srt" # download as SRT
```

Interactive API docs (OpenAPI) are at `http://localhost:8000/docs`.

### Docker

```bash
docker compose up --build --scale worker=3     # 1 API container + 3 worker containers
```

### Configuration

Everything is set through environment variables with sensible defaults (`src/transcriber/config.py`):

| Variable | Default | Meaning |
|---|---|---|
| `TRANSCRIBER_ENGINE` | `whisper` | `whisper`, `sphinx` or `mock` |
| `WHISPER_MODEL` | `base` | `tiny` … `large-v3`, or a local model path |
| `WHISPER_DEVICE` / `WHISPER_COMPUTE_TYPE` | `auto` / `int8` | `cuda` + `float16` on a GPU |
| `CHUNK_SECONDS` | engine default (Whisper 600, Sphinx 120) | target chunk length for long audio |
| `MAX_UPLOAD_MB` / `MAX_DURATION_SECONDS` | `500` / `14400` | input limits |
| `WORKERS` | `2` | worker threads inside the API process (`0` = API only) |
| `QUEUE_SIZE` | `100` | queued jobs before the API answers `503` |
| `MAX_ATTEMPTS` / `RETRY_BASE_DELAY` | `3` / `2.0` | retry policy |
| `LEASE_SECONDS` | `120` | a worker with no heartbeat for this long is presumed dead |
| `DATA_DIR` | `./data` | uploads, scratch space, results, job database |

---

## How it works

```
               ┌───────────────────────────── pipeline.py ─────────────────────────────┐
 audio file    │                                                                        │   TranscriptionResult
 (any format) ─┼─▶ probe & ─▶ normalise ─▶ plan   ─▶ transcribe  ─▶ stitch ─▶ post-   ──┼─▶ JSON / SRT / VTT / TXT
               │   validate   to 16 kHz    chunks    each chunk     chunks    process   │
               │   (ffprobe)  mono WAV     at pauses (engine)       (timestamps        │
               │              (ffmpeg)               ✓ checkpoint    → file time)       │
               └────────────────────────────────────────────────────────────────────────┘
                                                        │
                                   Engine interface ────┼── faster-whisper (default)
                                                        ├── PocketSphinx (offline)
                                                        └── Mock (tests)
```

Each stage is a small module with one job. The **engine** only ever sees one short, clean WAV file and returns segments relative to that file. Format handling, chunking, stitching, post-processing, retries and storage are all outside the engine. That is what makes the model easy to swap.

---

## Part 1: The transcription pipeline

### 1. Accepting an audio file

There are two entry points over the same `Pipeline` class:

- **CLI**: `transcriber transcribe <file>` runs synchronously and prints or writes the result.
- **API**: `POST /v1/transcriptions` (multipart upload) stores the file under a server-generated name, validates it, and returns `202 Accepted` with a job id. Transcription happens in a worker.

**Validation happens before any heavy work.** `audio.probe()` runs `ffprobe` on the *content* and rejects a file in milliseconds, with a clear message, if:

- it is not a readable media file, or is empty;
- it has no audio track (for example a silent screen recording);
- it exceeds the size or duration limits.

In the API this is a `415` or `413` straight away, rather than a job that fails a minute later.

### 2. Transcribing speech to text

**Default engine: faster-whisper.** Whisper is the most widely used open-source speech-to-text model family. It offers:

- about 99 languages, with automatic language detection;
- punctuation and capitalisation;
- word-level timestamps;
- robustness to accents and background noise.

I use the **faster-whisper** implementation rather than OpenAI's reference package. It runs the same weights on CTranslate2: up to 4× faster by its own benchmarks, with less memory, int8 quantisation on CPU and no PyTorch dependency. One loaded model can also serve several threads at once, because CTranslate2 releases Python's GIL while it computes.

Alternatives I considered: NVIDIA's Parakeet/Canary models are very accurate for English but pull in the much heavier NeMo stack; Vosk and PocketSphinx are light but far less accurate; cloud APIs (Deepgram, AssemblyAI, AWS Transcribe) are excellent but send audio to a third party. The engine interface below keeps all of these one class away.

The settings I use, and why:

| Setting | Why |
|---|---|
| `vad_filter=True` | Silero voice activity detection skips silence. It's faster, and silence is where Whisper "hallucinates" text. |
| `word_timestamps=True` | Needed to stitch chunks precisely, and useful downstream (search hits, captions, editing). |
| `condition_on_previous_text=False` | Stops one misheard segment from snowballing into a repetition loop. |
| `beam_size=5` | The standard accuracy/speed balance. |
| Drop segments with `no_speech_prob > 0.6` and `avg_logprob < -1` | Whisper's own "this was probably silence" signal. This is where phantom phrases like *"Thanks for watching!"* come from. |

The default model is `base` with int8 on CPU, which works on a laptop. For production quality on a GPU I would use `large-v3` (or `distil-large-v3` for speed) with `float16`. That's a configuration change, not a code change.

**Engine interface** (`engines/base.py`):

```python
class Engine(ABC):
    preferred_chunk_seconds: float
    def transcribe(self, wav_path: Path, language: str | None) -> EngineOutput: ...
```

Two more implementations prove the abstraction and make the project testable anywhere:

- **PocketSphinx**: much less accurate (no punctuation, English only), but its model ships *inside the pip wheel*. It works on air-gapped machines and in CI, and the whole pipeline can be demonstrated without downloading model weights.
- **Mock**: deterministic output ("one word per second") plus switchable failures, for testing chunk stitching, retries and recovery precisely.

Adding a cloud provider (Deepgram, AssemblyAI, AWS Transcribe) or a new model would be one more class.

### 3. Timestamps per segment

Every result contains segments with absolute start/end times (seconds from the start of the file), word-level timestamps, a confidence score and quality flags. Here is real output for the 3½-minute sample, run with the offline PocketSphinx engine and trimmed:

```json
{
  "text": "the mining everyone today we are going to review the quarterly results ...",
  "language": "en",
  "duration": 208.371,
  "segments": [
    {
      "id": 0, "start": 0.17, "end": 4.29,
      "text": "the mining everyone today we are going to review the quarterly results",
      "confidence": 0.718,
      "words": [{"start": 0.17, "end": 0.33, "text": "the", "confidence": 0.41}, "..."],
      "flags": []
    },
    {
      "id": 1, "start": 5.15, "end": 8.78,
      "text": "revenue grew by doctor when compared to the revealed quarter",
      "confidence": 0.274,
      "words": ["..."],
      "flags": ["low_confidence"]
    }
  ],
  "audio": {"filename": "meeting_long.mp3", "container": "mp3", "codec": "mp3", "duration": 208.476,
            "sample_rate": 16000, "channels": 1, "size_bytes": 2502189},
  "engine": "pocketsphinx", "model": "en-us (bundled)",
  "chunks": 2, "word_count": 441, "processing_seconds": 47.341, "redacted": false
}
```

The second segment shows the quality flag doing its job. The speech was *"revenue grew by twelve percent compared to the previous quarter"*. The engine misheard it, gave it low confidence, and the pipeline flagged it, so a consumer can send it for review instead of trusting it blindly. (Whisper gets sentences like this right. PocketSphinx is the low-accuracy fallback.)

The same result renders as SRT or WebVTT (subtitles), or as plain text with paragraph breaks at long pauses (`formatters.py`):

```
1
00:00:00,170 --> 00:00:04,290
the mining everyone today we are going to review the quarterly results
```

### 4. How are different audio formats handled?

**Decision: never trust the file extension, and convert everything into one canonical format at the edge.**

1. **Detect** the real container and codec with `ffprobe` (`audio.probe`). A `.mp3` that is actually text is rejected. A `.mp4` video with an audio track is accepted, and its video is ignored.
2. **Allowlist containers** (WAV, MP3, FLAC, OGG, AAC, AIFF, CAF, AMR, ASF/WMA, Matroska/WebM, MP4/M4A/3GP). ffmpeg can open far more than that, including *playlist* formats like HLS and concat. Those can make ffmpeg read other local files or fetch URLs, which is a real security problem with untrusted uploads. Input is also restricted to `-protocol_whitelist file`.
3. **Normalise** with `ffmpeg` to **16 kHz, mono, 16-bit PCM WAV** (`audio.normalize`):
   - **16 kHz** is what speech models are trained on. Whisper resamples to 16 kHz internally anyway, and higher rates add nothing for speech.
   - **Mono:** multi-channel audio is down-mixed.
   - **Uncompressed PCM** can be seeked to the exact sample, which makes chunking trivial and exact.
   - ffmpeg streams the conversion, so memory stays flat for any file length. Output is written to a temp name and renamed, so a crash never leaves a half-written file.

After this step, **every later stage handles exactly one format**. Supporting a new input format means "whatever ffmpeg can decode", with zero pipeline changes. The tests run the same speech through WAV (44.1 kHz stereo), MP3, FLAC, OGG/Vorbis, M4A/AAC, WebM/Opus and 8 kHz μ-law telephony WAV. They check that each one normalises to 16 kHz mono PCM of the same duration, and that a real engine recognises the same phrases from each.

The cost is disk space: normalised audio takes about 115 MB per hour. It is scratch space, deleted when the job completes.

### 5. How are long audio files handled?

Whisper already processes audio in 30-second windows. Even so, the pipeline **splits long files into chunks** (default about 10 minutes for Whisper, 2 for PocketSphinx). Three reasons:

- **Bounded memory:** an engine only ever loads one chunk, never a 3-hour file decoded into RAM.
- **Checkpointing:** every finished chunk is saved to disk. A crash at minute 170 of a 3-hour file resumes at minute 170, not 0. This is the foundation of the retry story in Part 2.
- **Progress and parallelism:** chunks report progress (`"progress": 0.667`), and independent chunks are the unit you would fan out across workers.

**Where to cut is the hard part.** Cutting mid-word damages a word on both sides. So `chunking.py`:

1. Finds pauses using ffmpeg's `silencedetect` filter. It streams the file, so detection costs no memory.
2. Aims for the target length and cuts in the middle of the *longest* pause in the last 20% before the target. The longest pause is the most likely sentence boundary.
3. If there is no pause (music, a non-stop speaker), it makes a hard cut but gives neighbouring chunks **2 s of overlap**, so words at the edge are heard in full by at least one chunk.
4. Lets the final chunk run up to 20% long, rather than leaving a tiny tail chunk.

**Stitching** has to avoid both duplicates and gaps in the overlap zone. Each chunk owns a time range `[keep_from, keep_until)`, and a **word** belongs to the chunk that owns its midpoint. A segment crossing a hard cut is trimmed to its owned words. Then timestamps are shifted from chunk time to file time. The rule is deterministic and unit-tested: a sentence spanning a hard cut comes out with every word exactly once.

**Language:** if no language is given, it is detected on the first chunk and then **pinned** for the rest of the file. This stops chunks flip-flopping between languages and saves re-detection. The trade-off is that a file which switches language half-way is transcribed in the first language.

On the 3½-minute sample, every cut landed in a pause (at 98.5 s with 2-minute chunks; at 57.0, 113.7 and 166.6 s with 1-minute chunks), and both configurations produced the same 40 segments.

### 6. Post-processing for downstream use

Raw engine output is not what a search index, an analytics job or a subtitle editor wants. `postprocess.py` does the following:

| Step | Why |
|---|---|
| Whitespace and punctuation-spacing cleanup; drop empty segments | Clean input for downstream NLP. |
| Collapse **repetition loops** (3+ identical consecutive segments become 1, flagged `repetition_collapsed`) | Over music or noise Whisper can repeat a phrase dozens of times. Two in a row is kept, because people really say "Yes. Yes." |
| Flag `low_confidence` (threshold configurable) instead of deleting | The consumer decides: hide it, highlight it, or send it to a human review queue. Deleting would silently lose content. |
| Optional **PII redaction** (`--redact-pii`): emails, card numbers and phone numbers become `[EMAIL]`, `[CARD_NUMBER]` and `[PHONE]`; word-level detail is dropped for redacted segments | Transcripts are often stored and shared more widely than the audio. Word-level text would leak what was just removed. |
| Re-number segments; build the full text, word count and metadata (engine, model, chunks, processing time) | Recording the engine and model with every transcript makes results reproducible and supports a later re-run with a better model. |
| Output as JSON, SRT, VTT or TXT | JSON for programs, SRT/VTT for players and `<track>`, TXT (paragraphs at pauses of 2 s or more) for people and LLMs. |

---

## Part 2: System design

The repository implements a single-node version of this design: SQLite as the queue, local disk as storage, and worker threads or processes. The sections below say how each part would work at production scale and what the code already shows.

### How would you handle concurrent uploads?

**Decouple accepting work from doing work.** Uploading is I/O-bound and fast. Transcription is CPU/GPU-bound and slow (seconds to many minutes). If they share a process, a burst of uploads either times out or starves the model. So:

1. **The API tier is stateless and does no transcription.** It validates, stores the file, records a job and returns `202` in milliseconds. It scales horizontally behind a load balancer.
2. **The worker tier pulls from a queue**, one model loaded per process, and autoscales on **queue depth**, not CPU. GPU workers are expensive, and queue depth is the real signal of demand.
3. **Large uploads bypass the API.** In production the client asks for a **pre-signed URL** and uploads directly to object storage (S3 multipart or resumable uploads), so API servers never hold hundreds of megabytes in memory. A storage event or a "complete" call then creates the job.
4. **Backpressure, not collapse.** The queue is bounded. When it is full the API answers `503` with `Retry-After` instead of accepting work it cannot finish in a reasonable time. Per-tenant rate limits and quotas stop one customer filling the queue for everyone.
5. **Fair scheduling.** A 3-hour file should not sit in front of a 20-second voice note. Use separate queues by duration (a fast lane), or priority by tenant tier.
6. **No duplicates from retries.** Clients send an `Idempotency-Key`. A retried upload returns the existing job instead of creating a second one.

**Already in the code:** a stateless FastAPI upload path; uploads copied to storage in 1 MB blocks with the size limit enforced, never held in memory whole; atomic job claiming, so N workers in any number of processes never take the same job (tested with 8 threads racing for 1 job); a bounded queue that returns `503` with `Retry-After`; `Idempotency-Key`; and `transcriber worker` to scale workers independently of the API.

> **A finding from testing:** I first ran workers as threads inside the API process. While PocketSphinx was decoding, API requests stalled for up to 10 seconds, because that library holds Python's GIL. Feeding it audio in 1-second blocks cut the stall to about 2 s. The real fix is architectural: run workers as separate processes, which is also what production needs for crash isolation. With `--workers 0` plus `transcriber worker`, API latency stayed at about 2 ms during heavy transcription. faster-whisper does its heavy compute in CTranslate2's C++ code, which releases the GIL, so in-process threads work for it. Separate processes remain the production layout.

### How would you store audio and transcripts?

Different data, different stores:

| Data | Store | Notes |
|---|---|---|
| **Original audio** | Object storage (S3/GCS/Azure Blob), key `tenant/{tenant_id}/audio/{job_id}` | Large, immutable blobs. Cheap, durable, encrypted at rest. A lifecycle policy moves it to infrequent-access after N days and deletes it at the end of the retention period. Never stored in the database. |
| **Scratch** (normalised WAV, chunk checkpoints) | Object storage or local disk, per job | Temporary. Deleted on success, kept briefly on failure for debugging. A 7-day lifecycle rule catches leftovers. |
| **Job metadata and status** | Relational DB (Postgres) | id, tenant, status, attempts, lease/heartbeat, error, timestamps, audio key, duration, language, engine + model version. Small, transactional, queryable ("all failed jobs today"). |
| **Transcript** (canonical JSON) | Object storage, with a pointer in the job row | Can be megabytes for long audio with word timestamps. Written once. |
| **Searchable text** | Search index (OpenSearch/Elasticsearch) or Postgres full-text, *optional* | Segments indexed with their timestamps, so a search hit links straight to that moment in the audio. |
| **SRT / VTT / TXT** | Not stored | Rendered on demand from the JSON. Cheap, and never out of sync. |

Two principles:

- **Store the engine and model version with every transcript.** When a better model ships, you know exactly which transcripts to re-process, and old results stay reproducible.
- **Treat audio as sensitive personal data.** That means encryption at rest and in transit, access only through short-lived signed URLs, tenant isolation in keys and queries, a deletion API (GDPR/CCPA "right to be forgotten" covers audio, transcripts *and* search index entries), and optional redaction.

**Already in the code:** `DATA_DIR` mirrors this layout. `uploads/` holds originals, `work/{job}/` holds scratch (removed on success), `results/{job}.json` holds transcripts, and `jobs.db` holds metadata. Every result records engine and model, and every write is write-then-rename (atomic).

### How do you retry or recover failed transcriptions?

**First, classify the failure.** Retrying is only useful when the failure is transient.

| Failure | Examples | Action |
|---|---|---|
| **Permanent** (`PermanentError`) | Corrupt or unsupported file, no audio track, too long, unsupported language | Fail immediately with a clear error. Never retry. Most are caught at upload time (`415`/`413`). |
| **Transient** (anything else) | Out of memory, GPU error, storage timeout, model download hiccup | Retry with **exponential backoff and jitter** (2 s, then 4 s, then 8 s …, each ±20%), up to `MAX_ATTEMPTS`. Jitter stops a burst of failures from retrying in lock-step. |
| **Worker died** | OOM-killed, segfault in native code, machine lost, deploy | Detected by an expired **lease** (below), then re-queued automatically. |
| **Poison pill** | A file that crashes every worker that touches it | After `MAX_ATTEMPTS` it is marked failed instead of looping forever. In production it goes to a dead-letter queue with an alert. |

**The mechanisms** (all in `jobs.py` and `pipeline.py`, all tested):

1. **The queue is persistent.** A job is a database row from the moment it is accepted, so nothing exists only in memory and a restart cannot lose work.
2. **Leases with heartbeats.** Claiming a job is one atomic transaction. The worker then heartbeats every `LEASE_SECONDS / 4`. If the heartbeat stops for `LEASE_SECONDS`, any worker returns the job to the queue. This is the same idea as an SQS visibility timeout, or Postgres `FOR UPDATE SKIP LOCKED` with a lease column.
3. **Checkpoints per chunk.** A retry resumes from the last finished chunk instead of starting over, so a failure late in a long file costs one chunk, not the whole file.
4. **Idempotent, atomic writes.** Checkpoints and results are written to a temp file and renamed, and a job is marked `completed` only after its result file exists. Processing is *at-least-once*, so every step must be safe to repeat.
5. **Fencing.** Every status update from a worker carries its worker id and only applies if that worker still holds the lease. A "dead" worker that was only paused (a long GC pause or network partition) and wakes up later cannot overwrite the job's new owner.

I demonstrated this live. I started the API and a separate worker on the 3½-minute file with 40-second chunks, then `kill -9`'d the worker after its first chunk. Eight seconds later (the lease, shortened for the demo) a second worker logged `recovered 1 job(s) from dead workers`, skipped the checkpointed chunk, finished the rest, and the job completed with `attempts: 2`.

**Production additions:** a dead-letter view and an admin "re-drive" endpoint; metrics and alerts on failure rate by error class, queue age, real-time factor (processing time ÷ audio duration) and dead-letter growth. Optionally, after a repeated out-of-memory failure, retry with a smaller model or on a bigger machine.

### How would you expose this as an API?

**As an asynchronous job resource**, because transcription can take far longer than an HTTP request should stay open, and load balancers and clients time out.

| Method & path | Purpose | Responses |
|---|---|---|
| `POST /v1/transcriptions` | Multipart upload (`file`, optional `language`, `redact_pii`) and optional `Idempotency-Key` header | `202` + `Location` header + job; `200` (idempotent replay); `413` too large or long; `415` not audio; `422` bad parameters; `503` + `Retry-After` when the queue is full |
| `GET /v1/transcriptions/{id}` | Status (`queued`, `processing`, `completed`, `failed`), progress 0–1, attempts, error, and the full result when complete | `200`, `404` |
| `GET /v1/transcriptions/{id}/transcript?format=json\|srt\|vtt\|txt` | Download in a chosen format, with the correct media type | `200`, `404`, `409` if not ready yet |
| `GET /healthz` | Liveness, queue depth | `200` |

Design choices: the URLs are versioned (`/v1`); a `Location` header points to the job; status codes say exactly what went wrong; and FastAPI generates OpenAPI docs at `/docs` from the same Pydantic models the pipeline uses, so docs and behaviour can't drift.

**For production I would add:**

- **Auth and multi-tenancy:** API keys or OAuth2 client credentials, tenant id on every row and storage key, plus per-tenant rate limits and quotas.
- **Pre-signed upload flow:** `POST /v1/uploads` returns a URL, the client `PUT`s directly to storage, then `POST /v1/transcriptions {"upload_id": ...}`. Also accept `{"audio_url": ...}` for files already online, with SSRF protections.
- **Webhooks:** an optional `callback_url`, called on completion or failure, signed with HMAC and retried with backoff, so clients don't have to poll.
- **Listing and deletion:** `GET /v1/transcriptions?status=&cursor=` with cursor pagination, and `DELETE /v1/transcriptions/{id}` to delete the audio, transcript and index entries.
- **Errors** in one consistent shape (RFC 9457 "problem details").
- **A synchronous fast path** for very short clips (say under 30 s), which returns the result in the response for interactive use.
- **Real-time streaming** (a WebSocket with partial results) is a different product with different trade-offs (latency over accuracy, a streaming model). I would build it as a separate endpoint, not bolt it onto this one.

### Production architecture

```
                         1. POST /v1/uploads → pre-signed URL
   ┌────────┐ ─────────────────────────────────────────────▶ ┌──────────────────┐
   │ Client │ 2. PUT audio directly                          │  API (stateless) │  N replicas behind a
   │        │ ──────────────────────┐                        │  auth, limits,   │  load balancer
   └────────┘ ◀── 6. webhook ──┐     │ 3. POST /transcriptions│  validation      │
        ▲                      │     ▼ ─────────────────────▶ └────────┬─────────┘
        │ 5. GET status /      │  ┌─────────────────────┐              │ insert job + enqueue
        │    transcript        │  │   Object storage    │              ▼
        └──────────────────────┼──│ audio · scratch ·   │     ┌─────────────────┐     ┌──────────────┐
                               │  │ transcripts (JSON)  │     │ Postgres (jobs, │◀───▶│ Queue (SQS / │
                               │  └──────────▲──────────┘     │ leases, status) │     │ SKIP LOCKED) │
                               │             │                └────────▲────────┘     └──────┬───────┘
                               │             │ 4. read audio, write    │ heartbeat,          │ claim
                               │             │    checkpoints + result │ status              ▼
                               │  ┌──────────┴─────────────────────────┴───────────────────────────┐
                               └──│ Workers: ffmpeg + model (GPU/CPU), autoscaled on queue depth   │
                                  │ fast lane for short files · bulk lane for long files           │
                                  └────────────────────────────────────────────────────────────────┘
                                   Observability: metrics (queue age, RTF, failure classes), traces, DLQ alerts
```

---

## Key decisions and trade-offs

| Decision | Why | Trade-off |
|---|---|---|
| **faster-whisper** as the default engine | Strong open-source accuracy, multilingual, punctuation, word timestamps; up to 4× faster and lighter than reference Whisper; int8 on CPU | Weights are downloaded on first run; large models are slow on CPU; can invent text on silence (mitigated with VAD and filters) |
| **Engine interface** plus PocketSphinx and mock engines | Swap models or cloud APIs without touching the pipeline; tests and demos need no model download | A lowest-common-denominator interface (segments + words); engine-specific extras need explicit plumbing |
| **Normalise everything to 16 kHz mono PCM WAV** at the edge | One code path after ingest; exact seeking; the model's native format | About 115 MB of scratch disk per hour of audio; a conversion step (fast, streamed) |
| **Validate content with ffprobe** and an **allowlist of containers** | Extensions lie; fail fast with clear errors; blocks playlist-style formats that make ffmpeg read other files or URLs | Rare exotic formats are rejected until added to the list |
| **Chunk at pauses**, overlap only on hard cuts, **word-level ownership** when stitching | No cut words, no duplicates; bounded memory; checkpoints; future parallelism | Language pinned per file; Whisper loses its text context at chunk boundaries (minor with 10-minute chunks) |
| **Checkpoint every chunk** | Retries resume instead of restarting; makes at-least-once processing cheap | Scratch storage per active job |
| **Asynchronous API** (202 + polling) | Long jobs never hit HTTP timeouts; ingest and compute scale separately | Clients poll, or need webhooks (production) |
| **The database table is the queue**, with leases and fencing | No lost jobs and one dependency; crash recovery is automatic; the same pattern scales to Postgres `SKIP LOCKED` | SQLite is single-host; production uses Postgres or a managed queue |
| **Flag, don't delete**, low-confidence segments | Downstream decides, and no content silently disappears | Consumers must read the flags |

---

## Testing

```bash
pytest            # 55 tests, ~30 s, fully offline
```

| File | What it proves |
|---|---|
| `test_audio.py` | 7 input formats normalise to 16 kHz mono PCM with the original duration; probe reports the real codec; corrupt files, video without audio, empty files and HLS playlists are rejected; limits enforced |
| `test_chunking.py` | Cuts land in pauses (longest one preferred); hard cuts overlap; a sentence across a hard cut comes out with each word exactly once; silence detection; sample-accurate extraction |
| `test_pipeline.py` | A 3½-minute file is split and stitched with monotonic, duplicate-free timestamps; a run that fails at chunk 3 **resumes** and transcribes only the remaining chunks, giving output identical to a clean run; **real transcription** (PocketSphinx) is the same across 6 formats |
| `test_jobs.py` | Transient failure retried with backoff; gives up after `MAX_ATTEMPTS`; bad input fails without retry; 8 racing workers, exactly 1 claim; expired lease recovered; fencing blocks the stale worker; poison pills fail |
| `test_api.py` | Upload → poll → download in SRT/VTT; 415/413/422/404/409; idempotency; 503 backpressure; 5 concurrent uploads all complete |
| `test_whisper_adapter.py` | The Whisper adapter maps faster-whisper's *real* `Segment`/`Word`/`TranscriptionInfo` types correctly and drops probable hallucinations, without downloading weights |
| `test_postprocess.py` | Cleanup, repetition collapse, low-confidence flags, PII redaction, SRT/VTT/TXT formatting |

The suite deliberately needs no model download, so it runs in CI and offline. Sample audio is synthesised by `scripts/make_samples.sh` (ffmpeg's built-in text-to-speech), so the repository carries no binary test data.

Measured: PocketSphinx transcribes about 4.4× faster than real time on 2 vCPUs (208 s of audio in about 47 s).

---

## Limitations and next steps

- **Speaker diarization** ("who said what") with pyannote.audio, merged with segments by timestamp.
- **Throughput:** batch chunks on the GPU (faster-whisper's `BatchedInferencePipeline`). **Latency** for very long files: transcribe one file's chunks in parallel across workers (a map-reduce over chunks; the plan and checkpoints already support it).
- **Accuracy evaluation:** word error rate on a labelled set (for example LibriSpeech, plus our own domain audio) to choose the model size, and track it on every model change.
- **Custom vocabulary:** Whisper `initial_prompt` / `hotwords` for product names and jargon.
- **PII in spoken form** ("five five five, one two…") and names or addresses need an NER model, not regexes.
- **Production plumbing:** auth, webhooks, Postgres and object storage adapters behind the same interfaces, metrics and tracing, real-time streaming as a separate service.

---

## Project layout

```
src/transcriber/
├── audio.py          probe / validate / normalise any format (ffprobe + ffmpeg)
├── chunking.py       pause detection, chunk planning, extraction, stitching
├── pipeline.py       orchestration, checkpoints, resume, language pinning
├── postprocess.py    cleanup, repetition collapse, confidence flags, PII redaction
├── formatters.py     JSON / SRT / VTT / TXT
├── engines/
│   ├── base.py       the Engine interface
│   ├── whisper.py    faster-whisper (default)
│   ├── sphinx.py     PocketSphinx (offline)
│   └── mock.py       deterministic test engine
├── jobs.py           persistent queue, workers, leases, retries, recovery
├── api.py            FastAPI service
├── cli.py            `transcriber transcribe | serve | worker`
├── models.py         Pydantic data models (also the API schema)
├── errors.py         permanent vs transient error taxonomy
└── config.py         environment-based settings
scripts/make_samples.sh   synthesises mock audio in many formats
tests/                    55 tests
Dockerfile, docker-compose.yml
```
