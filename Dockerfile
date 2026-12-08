FROM python:3.12-slim

# ffmpeg does all audio decoding / format conversion.
RUN apt-get update \
 && apt-get install -y --no-install-recommends ffmpeg \
 && rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY pyproject.toml README.md ./
COPY src ./src
RUN pip install --no-cache-dir ".[whisper,sphinx]"

# Run as an unprivileged user: we parse untrusted media files.
RUN useradd --create-home app && mkdir -p /data && chown app /data
USER app
ENV DATA_DIR=/data \
    HF_HOME=/home/app/.cache/huggingface

EXPOSE 8000
CMD ["transcriber", "serve", "--host", "0.0.0.0", "--port", "8000"]
