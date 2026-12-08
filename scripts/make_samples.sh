#!/usr/bin/env bash
# Generate sample audio (mock data) with ffmpeg's built-in flite text-to-speech.
# Produces the same speech in several formats, plus a ~4-minute file to exercise chunking.
#
#   ./scripts/make_samples.sh            # writes into ./samples
set -euo pipefail

OUT="${1:-samples}"
mkdir -p "$OUT"
ff() { ffmpeg -nostdin -hide_banner -loglevel error -y "$@"; }

TEXT="Hello and welcome. This is a short test of the transcription pipeline. \
The service accepts an audio file, converts it to a standard format, and returns the text with timestamps."

# 1. The same speech in different formats, sample rates and channel layouts.
ff -f lavfi -i "flite=text='${TEXT}':voice=slt" -ar 44100 -ac 2 "$OUT/sample.wav"     # 44.1 kHz stereo WAV
ff -i "$OUT/sample.wav" -c:a libmp3lame -b:a 128k "$OUT/sample.mp3"                     # MP3
ff -i "$OUT/sample.wav" -c:a flac "$OUT/sample.flac"                                    # FLAC (lossless)
ff -i "$OUT/sample.wav" -c:a libvorbis -q:a 4 "$OUT/sample.ogg"                          # Ogg Vorbis
ff -i "$OUT/sample.wav" -c:a aac -b:a 96k "$OUT/sample.m4a"                              # AAC in MP4 (phones)
ff -i "$OUT/sample.wav" -c:a libopus -b:a 32k "$OUT/sample.webm"                         # Opus in WebM (browsers)
ff -i "$OUT/sample.wav" -ar 8000 -ac 1 -c:a pcm_mulaw "$OUT/sample_telephony.wav"        # 8 kHz mu-law (call centres)

# 2. A longer recording: several speakers' worth of sentences separated by pauses.
SENTENCES=(
  "Good morning everyone. Today we are going to review the quarterly results."
  "Revenue grew by twelve percent compared to the previous quarter."
  "The engineering team shipped the new search feature on time."
  "Customer support response times improved across all regions."
  "Next quarter we plan to expand into two new markets."
  "Please send any questions to the operations team before Friday."
  "We also need volunteers to help organise the annual conference in March."
  "The budget for the marketing campaign was approved last week."
  "Our mobile application now has more than one million active users."
  "Thank you all for your hard work. Let us take a short break."
)
VOICES=(slt kal rms awb)
GAPS=(0.6 1.2 1.8 0.9)   # vary the pause length between sentences
LIST="$OUT/.parts.txt"; : > "$LIST"
i=0
for round in 1 2 3 4; do
  for s in "${SENTENCES[@]}"; do
    v="${VOICES[$((i % ${#VOICES[@]}))]}"
    ff -f lavfi -i "flite=text='${s}':voice=${v}" -ar 16000 -ac 1 "$OUT/.part_${i}.wav"
    ff -f lavfi -i "anullsrc=r=16000:cl=mono" -t "${GAPS[$((i % ${#GAPS[@]}))]}" "$OUT/.gap_${i}.wav"
    echo "file '.part_${i}.wav'" >> "$LIST"
    echo "file '.gap_${i}.wav'" >> "$LIST"
    i=$((i + 1))
  done
done
ff -f concat -safe 0 -i "$LIST" -c:a libmp3lame -b:a 96k "$OUT/meeting_long.mp3"
rm -f "$OUT"/.part_*.wav "$OUT"/.gap_*.wav "$LIST"

# 3. Bad inputs, to show validation.
echo "this is not audio" > "$OUT/not_audio.mp3"
ff -f lavfi -i "testsrc=size=160x120:rate=10" -t 2 -an "$OUT/video_no_audio.mp4"

ls -lh "$OUT"
